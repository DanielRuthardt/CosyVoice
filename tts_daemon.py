#!/usr/bin/env python3
"""tts_daemon.py - keep CosyVoice loaded in memory and serve synthesis over HTTP.

Managed via ./tts_daemon.sh (start|stop|status|restart|logs).
Listens on 127.0.0.1 only; port from $TTS_PORT (default 50777), model from
$TTS_MODEL (default pretrained_models/Fun-CosyVoice3-0.5B).

Voices (prompt audio + transcript) are prepared once and cached - the default one at startup -
instead of re-analysing the prompt audio for every sentence.

speak.py and tts_mcp.py detect a healthy daemon automatically and use it as a
fast path (no model load per invocation). speak.py falls back to local loading
when the daemon is not running.
"""
import collections
import io
import itertools
import os
import sys
import threading
import time

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

# re-exec under the project venv if invoked with a different interpreter
_VENV_PY = os.path.join(REPO_DIR, '.venv', 'bin', 'python')
if os.path.exists(_VENV_PY) and os.path.realpath(sys.executable) != os.path.realpath(_VENV_PY):
    os.execv(_VENV_PY, [_VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])

os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)

import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

HOST = '127.0.0.1'
PORT = int(os.environ.get('TTS_PORT', '50777'))
MODEL_DIR = os.environ.get('TTS_MODEL', 'pretrained_models/Fun-CosyVoice3-0.5B')
DEFAULT_PROMPT = 'asset/zero_shot_prompt.wav'
# transcript of DEFAULT_PROMPT (Chinese female voice); CV3 speaks other languages with it too
DEFAULT_PROMPT_TEXT = 'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。'
MAX_VOICES = 16  # prepared voices kept in memory (least recently used ones are dropped)

app = FastAPI(title='CosyVoice TTS daemon')
state = {'model': None, 'lock': threading.Lock(), 'load_seconds': None}
voices = collections.OrderedDict()  # (path, mtime, size, transcript) -> zero-shot speaker id
voice_ids = itertools.count()


class TTSRequest(BaseModel):
    text: str
    speed: float = 1.0
    # optional server-local paths (client and daemon run on the same machine)
    prompt_path: str | None = None
    prompt_text: str | None = None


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


@app.on_event('startup')
def load_model():
    t0 = time.time()
    from cosyvoice.cli.cosyvoice import AutoModel
    fp16 = torch.cuda.is_available()
    print(f'Loading {MODEL_DIR} (fp16={fp16})...', flush=True)
    model = AutoModel(model_dir=MODEL_DIR, fp16=fp16)
    spk_id = voice_for(model, DEFAULT_PROMPT, DEFAULT_PROMPT_TEXT)  # so the first request does not pay for it
    # one streamed synthesis, so the first real request does not pay the one-time CUDA warm-up (~2 s)
    tw = time.time()
    for _ in model.inference_zero_shot('This sentence warms up the model before the first request.', '', '',
                                       zero_shot_spk_id=spk_id, stream=True):
        pass
    print(f'Warm-up synthesis took {time.time() - tw:.1f}s.', flush=True)
    state['model'] = model
    state['load_seconds'] = time.time() - t0
    print(f'Model ready in {state["load_seconds"]:.0f}s. '
          f'Listening on http://{HOST}:{PORT}', flush=True)


@app.get('/health')
def health():
    return {'status': 'ok' if state['model'] is not None else 'loading',
            'cuda': torch.cuda.is_available(),
            'load_seconds': round(state['load_seconds'], 1) if state['load_seconds'] else None}


@app.post('/tts')
def tts(req: TTSRequest):
    model = state['model']
    if model is None:
        raise HTTPException(503, 'model still loading')
    text = req.text.strip()
    if not text:
        raise HTTPException(400, 'empty text')
    prompt = os.path.abspath(req.prompt_path) if req.prompt_path else DEFAULT_PROMPT
    prompt_text = req.prompt_text or DEFAULT_PROMPT_TEXT
    if not os.path.exists(prompt):
        raise HTTPException(400, f'prompt audio not found: {prompt}')

    with state['lock']:  # model inference is single-threaded; requests queue up
        spk_id = voice_for(model, prompt, prompt_text)
        chunks = list(model.inference_zero_shot(text, '', '', zero_shot_spk_id=spk_id,
                                                stream=False, speed=req.speed))
    if not chunks:
        raise HTTPException(500, 'model produced no audio')

    # concatenate all sentence chunks into one waveform
    speech = torch.cat([b['tts_speech'] for b in chunks], dim=1)
    buf = io.BytesIO()
    sf.write(buf, speech.numpy().T.squeeze(), model.sample_rate,
             format='WAV', subtype='PCM_16')
    return Response(content=buf.getvalue(), media_type='audio/wav')


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level='warning')
