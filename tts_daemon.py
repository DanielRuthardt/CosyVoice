#!/usr/bin/env python3
"""tts_daemon.py - keep CosyVoice loaded in memory and serve synthesis over HTTP.

Managed via ./tts_daemon.sh (start|stop|status|restart|logs).
Listens on 127.0.0.1 only; port from $TTS_PORT (default 50777), model from
$TTS_MODEL (default pretrained_models/Fun-CosyVoice3-0.5B). Requests without a
voice get one by language: German text $TTS_VOICE_DE (default austrian_male),
anything else $TTS_VOICE (default british_male) - names in voices/.

$TTS_BACKEND picks where the model runs: cuda (NVIDIA; also PyTorch's ROCm builds), vulkan (any
GPU via ONNX Runtime, see tts_vulkan.py), cpu, or auto (default: CUDA if PyTorch sees a GPU, else
Vulkan if its export is ready, else the CPU).

Streaming needs a GPU that generates audio faster than it plays: the warm-up synthesis
measures that, and only then does /health offer streaming (clients use /tts otherwise).
$TTS_STREAM=on|off overrides the measurement on a GPU (default auto); a CPU never streams.

    GET  /health      status, device, sample rate, streaming support, measured speed (rtf), busy
    POST /tts         {"text", "speed"?, "prompt_path"?, "prompt_text"?, "request_id"?}
                      -> complete WAV (16-bit PCM)
    POST /tts/stream  same request -> raw 16-bit little-endian mono PCM (rate in X-Sample-Rate),
                      sent while it is generated, so playback can start after the first chunk
    POST /cancel      {"request_id"} -> stops that request (also if it has not arrived yet)

A request also stops when its client goes away. Stopping is immediate while the model still
generates speech tokens; otherwise the audio of the current sentence is finished first.

Voices (prompt audio + transcript) are prepared once and cached - the default one at startup -
instead of re-analysing the prompt audio for every sentence. Text is prepared per language
(tts_text.py) for the numbers the model misreads, e.g. "15 s" -> "15 Sekunden" / "15 seconds".

speak.py and tts_mcp.py detect a healthy daemon automatically and use it as a
fast path (no model load per invocation). speak.py falls back to local loading
when the daemon is not running.
"""
import collections
import io
import itertools
import logging
import os
import queue
import sys
import threading
import time
import traceback
import wave

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

# run as a script with another interpreter: re-exec under the project venv ($TTS_VENV: a venv that
# local_setup.sh built elsewhere, with VENV=...; relative to the repo). Not on import (unit tests).
_VENV = os.path.join(REPO_DIR, os.environ.get('TTS_VENV') or '.venv')
_VENV_PY = os.path.join(_VENV, 'bin', 'python')
if __name__ == '__main__' and os.path.exists(_VENV_PY) and os.path.realpath(sys.prefix) != os.path.realpath(_VENV):
    os.execv(_VENV_PY, [_VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])

os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)

BACKEND = os.environ.get('TTS_BACKEND', 'auto')  # auto | cuda | vulkan | cpu, see tts_vulkan.load_model
if BACKEND not in ('auto', 'cuda', 'vulkan', 'cpu'):
    sys.exit(f'tts_daemon: TTS_BACKEND must be auto, cuda, vulkan or cpu, not {BACKEND!r}')
if BACKEND in ('vulkan', 'cpu'):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # keep PyTorch (and so CosyVoice) on the CPU

import anyio
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

import tts_client  # stdlib only; knows the voices/ directory
import tts_text  # stdlib only; numbers per language
import tts_vulkan  # backends: CUDA, Vulkan (any GPU, via ONNX Runtime), CPU

HOST = '127.0.0.1'
PORT = int(os.environ.get('TTS_PORT', '50777'))
MODEL_DIR = os.environ.get('TTS_MODEL', 'pretrained_models/Fun-CosyVoice3-0.5B')
# voices for requests without a prompt, chosen by language (tts_client.voice_for_text; voices/README.md)
VOICES = {'default': tts_client.DEFAULT_VOICE, 'de': tts_client.GERMAN_VOICE or None}
for _name in filter(None, VOICES.values()):
    tts_client.voice(_name)  # fail at startup, not on the first request, if a voice is missing
MAX_VOICES = 16  # prepared voices kept in memory (least recently used ones are dropped)
STREAM_MODE = os.environ.get('TTS_STREAM', 'auto')
if STREAM_MODE not in ('auto', 'on', 'off'):
    sys.exit(f'tts_daemon: TTS_STREAM must be auto, on or off, not {STREAM_MODE!r}')
MAX_STREAM_RTF = 0.8  # synthesis seconds per audio second; above it, playback would catch up and stutter
WARMUP_TEXT = 'This sentence warms up the model before the first request.'

app = FastAPI(title='CosyVoice TTS daemon')
state = {'model': None, 'lock': threading.Lock(), 'load_seconds': None, 'rtf': None, 'streaming': False,
         'backend': None, 'device': None}
voices = collections.OrderedDict()  # (path, mtime, size, transcript) -> zero-shot speaker id
voice_ids = itertools.count()
running = {}  # request_id -> stop event, for requests in progress (event loop thread only)
cancelled_early = collections.deque(maxlen=64)  # /cancel for ids not seen (yet): may still arrive


class TTSRequest(BaseModel):
    text: str
    speed: float = 1.0
    # optional server-local paths (client and daemon run on the same machine)
    prompt_path: str | None = None
    prompt_text: str | None = None
    request_id: str | None = None  # lets POST /cancel stop this request


class CancelRequest(BaseModel):
    request_id: str


def voice_for(model, prompt_path, prompt_text):
    """Zero-shot speaker id for a voice, prepared on first use. Caller holds state['lock']."""
    path = os.path.abspath(prompt_path)
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size, prompt_text)
    if key in voices:
        voices.move_to_end(key)
        return voices[key]
    spk_id = f'voice{next(voice_ids)}'
    # same transcript normalisation inference_zero_shot applies before using a prompt
    model.add_zero_shot_spk(model.frontend.text_normalize(prompt_text, split=False), path, spk_id)
    voices[key] = spk_id
    if len(voices) > MAX_VOICES:
        _, dropped = voices.popitem(last=False)
        model.frontend.spk2info.pop(dropped, None)
    return spk_id


def stream_rtf(times, samples, rate):
    """Synthesis seconds per audio second after the first chunk (which also pays the one-time
    CUDA warm-up), from chunk arrival times and lengths; None with fewer than two chunks."""
    if len(times) < 2 or sum(samples[1:]) == 0:
        return None
    return (times[-1] - times[0]) / (sum(samples[1:]) / rate)


def streaming_on(rtf, gpu):
    """Offer /tts/stream? Only on a GPU (CUDA or Vulkan), and in auto mode only if it generates fast enough."""
    if not gpu or STREAM_MODE == 'off':
        return False
    return STREAM_MODE == 'on' or (rtf is not None and rtf <= MAX_STREAM_RTF)


@app.on_event('startup')
def load_model():
    t0 = time.time()
    print(f'Loading {MODEL_DIR} (TTS_BACKEND={BACKEND})...', flush=True)
    model, state['backend'], state['device'] = tts_vulkan.load_model(MODEL_DIR, BACKEND)
    print(f'Backend: {state["backend"]} on {state["device"]}', flush=True)
    # prepare the routed voices up front, so the first request in each language does not pay for it
    spk_id = voice_for(model, *tts_client.voice(VOICES['default']))
    if VOICES['de']:
        voice_for(model, *tts_client.voice(VOICES['de']))
    # one streamed synthesis, so the first real request does not pay the one-time CUDA warm-up (~2 s);
    # its chunk times also show whether this device keeps ahead of playback, which streaming needs
    tw = time.time()
    times, samples = [], []
    for chunk in model.inference_zero_shot(WARMUP_TEXT, '', '', zero_shot_spk_id=spk_id, stream=True):
        times.append(time.time())
        samples.append(chunk['tts_speech'].shape[1])
    state['rtf'] = stream_rtf(times, samples, model.sample_rate)
    state['streaming'] = streaming_on(state['rtf'], state['backend'] in ('cuda', 'vulkan'))
    speed = f'RTF {state["rtf"]:.2f} after the first chunk' if state['rtf'] is not None else 'speed unknown'
    print(f'Warm-up synthesis took {time.time() - tw:.1f}s ({len(times)} chunks, {speed}): streaming '
          f'{"on" if state["streaming"] else "off"} (TTS_STREAM={STREAM_MODE}).', flush=True)
    state['model'] = model
    state['load_seconds'] = time.time() - t0
    print(f'Model ready in {state["load_seconds"]:.0f}s. '
          f'Listening on http://{HOST}:{PORT}', flush=True)


@app.get('/health')
def health():
    model = state['model']
    return {'status': 'ok' if model is not None else 'loading',
            'backend': state['backend'],  # cuda, vulkan or cpu
            'device': state['device'],
            'cuda': state['backend'] == 'cuda',
            'streaming': state['streaming'],
            'rtf': round(state['rtf'], 2) if state['rtf'] is not None else None,
            'busy': state['lock'].locked(),  # synthesizing right now
            'sample_rate': model.sample_rate if model is not None else None,
            'voices': VOICES,
            'load_seconds': round(state['load_seconds'], 1) if state['load_seconds'] else None}


def checked(req):
    """Validate a request before any work starts; returns (model, prepared text, prompt path, transcript)."""
    model = state['model']
    if model is None:
        raise HTTPException(503, 'model still loading')
    text = req.text.strip()
    if not text:
        raise HTTPException(400, 'empty text')
    if req.prompt_path:
        if not req.prompt_text:
            raise HTTPException(400, 'prompt_text (the transcript of prompt_path) is required with prompt_path')
        prompt, prompt_text = os.path.abspath(req.prompt_path), req.prompt_text
    else:
        prompt, prompt_text = tts_client.voice_for_text(text)
    if not os.path.exists(prompt):
        raise HTTPException(400, f'prompt audio not found: {prompt}')
    return model, tts_text.prepare(text), prompt, prompt_text


def pcm16(speech, rate):
    """Model output (1, n) float tensor -> raw 16-bit little-endian PCM (what both endpoints send)."""
    buf = io.BytesIO()
    sf.write(buf, speech.numpy().reshape(-1), rate, format='RAW', subtype='PCM_16', endian='LITTLE')
    return buf.getvalue()


def synthesis_worker(model, text, prompt, prompt_text, speed, live, out, stop):
    """Synthesize into `out` (PCM chunks, then None): token-level chunks for live playback,
    else one per sentence. Owns the model lock for the whole run, so a client that goes away
    cannot leave it held: on `stop` the LLM ends early, tts() finishes normally (freeing its
    per-request state) and the remaining sentences are skipped."""
    try:
        with state['lock']:  # model inference is single-threaded; requests queue up
            spk_id = voice_for(model, prompt, prompt_text)
            stream = live and speed == 1.0  # CosyVoice changes speed only in non-streaming mode
            for segment in model.frontend.text_normalize(text, split=True):
                if stop.is_set():
                    break
                logging.info('synthesis text %s', segment)
                model_input = model.frontend.frontend_zero_shot(segment, '', '', model.sample_rate, spk_id)
                # stop= ends the LLM early; tts() still finishes normally and frees its per-request state
                for chunk in model.model.tts(**model_input, stream=stream, speed=speed, stop=stop):
                    if not stop.is_set():
                        out.put(pcm16(chunk['tts_speech'], model.sample_rate))
    except Exception as e:
        traceback.print_exc()
        out.put(e)
    finally:
        out.put(None)


def start_synthesis(req, live):
    """Validate req and start its worker; returns (model, PCM queue, stop event). POST /cancel
    with req.request_id sets the stop event - also when the cancel came first."""
    model, text, prompt, prompt_text = checked(req)
    out, stop = queue.Queue(), threading.Event()
    if req.request_id:
        if req.request_id in cancelled_early:
            stop.set()
        running[req.request_id] = stop
    threading.Thread(target=synthesis_worker, args=(model, text, prompt, prompt_text, req.speed, live, out, stop),
                     daemon=True).start()
    return model, out, stop


def finished(req):
    if req.request_id:
        running.pop(req.request_id, None)


async def stop_when_client_leaves(request, stop):
    """Set `stop` once the client is gone: a killed client cannot cancel, its connection just closes."""
    while not await request.is_disconnected():
        await anyio.sleep(0.5)
    stop.set()


@app.post('/cancel')
async def cancel(req: CancelRequest):
    stop = running.get(req.request_id)
    if stop is None:
        cancelled_early.append(req.request_id)  # not here yet (or already done): stop it on arrival
    else:
        stop.set()
    return {'cancelled': stop is not None}


@app.post('/tts')
async def tts(req: TTSRequest, request: Request):
    model, out, stop = start_synthesis(req, live=False)
    chunks = []
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(stop_when_client_leaves, request, stop)
            while (item := await anyio.to_thread.run_sync(out.get, abandon_on_cancel=True)) is not None:
                chunks.append(item)
            tg.cancel_scope.cancel()
    finally:
        finished(req)
    errors = [c for c in chunks if isinstance(c, Exception)]
    if errors:
        raise HTTPException(500, f'synthesis failed: {errors[0]}')
    if stop.is_set():
        raise HTTPException(499, 'request cancelled')
    if not chunks:
        raise HTTPException(500, 'model produced no audio')
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:  # mono 16-bit PCM, the sentences in order
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(model.sample_rate)
        w.writeframes(b''.join(chunks))
    return Response(content=buf.getvalue(), media_type='audio/wav')


@app.post('/tts/stream')
async def tts_stream(req: TTSRequest, request: Request):
    model, out, stop = start_synthesis(req, live=True)
    async with anyio.create_task_group() as tg:  # the response below notices leaving clients, but only
        tg.start_soon(stop_when_client_leaves, request, stop)  # once it runs: after the first audio
        first = await anyio.to_thread.run_sync(out.get, abandon_on_cancel=True)  # errors -> HTTP errors
        tg.cancel_scope.cancel()
    if first is None or isinstance(first, Exception):
        cancelled = stop.is_set()
        stop.set()
        finished(req)
        if isinstance(first, Exception):
            raise HTTPException(500, f'synthesis failed: {first}')
        raise HTTPException(499, 'request cancelled') if cancelled else HTTPException(500, 'model produced no audio')

    async def body():
        item = first
        try:
            while item is not None:
                if isinstance(item, Exception):
                    raise item  # cuts the response off: the client sees an incomplete stream
                yield item
                item = await anyio.to_thread.run_sync(out.get, abandon_on_cancel=True)
        finally:
            stop.set()  # done, or the client went away
            finished(req)

    return StreamingResponse(body(), media_type='application/octet-stream',
                             headers={'X-Sample-Rate': str(model.sample_rate),
                                      'X-Sample-Format': 's16le', 'X-Channels': '1'})


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level='warning')
