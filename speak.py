#!/usr/bin/env python3
"""speak.py - tiny text-to-speech helper for CosyVoice on a 4GB GPU.

Usage:
    ./speak.py "Some text to speak"     # one-shot: synthesize, save WAV, play it
    ./speak.py                          # interactive mode: type lines, hear them
    echo "text" | ./speak.py -          # read text from stdin (one-shot)

If the TTS daemon is running (./tts_daemon.sh start), synthesis goes through
it - no ~1 minute model load per invocation. Otherwise the model is loaded
locally in this process (slower first call, works standalone).

WAV files are only written by one-shot runs that synthesize locally: the
interactive REPL and daemon synthesis play audio without saving it (a
temporary file is used for playback and removed afterwards).

Options:
    --prompt PATH       reference audio for voice cloning (default: asset/zero_shot_prompt.wav)
    --prompt-text TXT   transcript of the reference audio (must match --prompt)
    --speed FLOAT       speaking speed, default 1.0
    --out DIR           directory for saved WAVs (one-shot local runs; default: output/)
    --no-play           skip playback (local one-shot still saves a WAV)
    --model DIR         model directory (default: pretrained_models/Fun-CosyVoice3-0.5B)
    --device {auto,cpu,cuda}
                        auto: use daemon if running, else GPU when available (default)
                        cpu/cuda: always load the model locally on that device
                        (bypasses the daemon, whose device is fixed at its startup)
    --gpu N             local CUDA device index for local loading (default: first GPU)
    --no-daemon         never use the daemon, always load the model locally

Interactive mode commands: :q to quit. Everything else is treated as text to speak.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

# re-exec under the project venv if invoked with a different interpreter
_VENV_PY = os.path.join(REPO_DIR, '.venv', 'bin', 'python')
if os.path.exists(_VENV_PY) and os.path.realpath(sys.executable) != os.path.realpath(_VENV_PY):
    os.execv(_VENV_PY, [_VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])

os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)

DEFAULT_MODEL = 'pretrained_models/Fun-CosyVoice3-0.5B'
DEFAULT_PROMPT = 'asset/zero_shot_prompt.wav'
# transcript of DEFAULT_PROMPT (Chinese female voice); CV3 speaks other languages with it too
DEFAULT_PROMPT_TEXT = 'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。'
DAEMON_PORT = os.environ.get('TTS_PORT', '50777')


def find_player():
    for player in ('pw-play', 'aplay'):
        path = shutil.which(player)
        if path:
            return [path] + (['-q'] if player == 'aplay' else [])
    return None


def play(wav_path, no_play):
    if no_play:
        return
    cmd = find_player()
    if cmd is None:
        print('WARNING: no audio player found (tried pw-play, aplay). WAV saved instead.', file=sys.stderr)
        return
    try:
        subprocess.run(cmd + [wav_path], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        print('(playback interrupted)', file=sys.stderr)


def out_path(args):
    os.makedirs(args.out, exist_ok=True)
    return os.path.join(
        args.out, 'speak_{}.wav'.format(datetime.now().strftime('%Y%m%d_%H%M%S_%f')))


def temp_wav_path():
    """Temporary WAV for playback only - interactive/daemon runs are not saved."""
    fd, path = tempfile.mkstemp(suffix='.wav', prefix='speak_')
    os.close(fd)
    return path


def print_generation(t0, saved_path=None):
    dt = time.time() - t0
    if saved_path:
        print(f'  -> {saved_path} ({dt:.1f}s to generate)', flush=True)
    else:
        print(f'  (generated in {dt:.1f}s; not saved)', flush=True)


# ---------- daemon fast path ----------

def daemon_url():
    """Return the daemon base URL if it is healthy, else None."""
    url = f'http://127.0.0.1:{DAEMON_PORT}'
    try:
        with urllib.request.urlopen(f'{url}/health', timeout=2) as resp:
            info = json.load(resp)
        return url if info.get('status') == 'ok' else None
    except Exception:
        return None


def daemon_speak(url, text, args, save):
    payload = {'text': text, 'speed': args.speed}
    if os.path.abspath(args.prompt) != os.path.abspath(DEFAULT_PROMPT):
        payload['prompt_path'] = os.path.abspath(args.prompt)
        payload['prompt_text'] = args.prompt_text
    req = urllib.request.Request(
        f'{url}/tts', data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        wav_bytes = resp.read()
    path = out_path(args) if save else temp_wav_path()
    with open(path, 'wb') as f:
        f.write(wav_bytes)
    print_generation(t0, path if save else None)
    return path


# ---------- local (in-process) path ----------

def load_model(args):
    import torch
    use_cuda = torch.cuda.is_available()
    if not use_cuda and args.device == 'auto':
        print('WARNING: CUDA not available, falling back to CPU (very slow).', file=sys.stderr)
    print(f'Loading {args.model} on {"GPU" if use_cuda else "CPU"} '
          f'(first load takes ~1 minute)...', flush=True)
    t0 = time.time()
    from cosyvoice.cli.cosyvoice import AutoModel
    model = AutoModel(model_dir=args.model, fp16=torch.cuda.is_available())
    print(f'Model ready in {time.time() - t0:.0f}s.', flush=True)
    return model


def local_speak(model, text, args, save):
    import soundfile
    import torch
    t0 = time.time()
    speech = None
    for batch in model.inference_zero_shot(text, args.prompt_text, args.prompt,
                                           stream=False, speed=args.speed):
        # multi-sentence input yields one chunk per sentence - concatenate them all
        speech = batch['tts_speech'] if speech is None else torch.cat([speech, batch['tts_speech']], dim=1)
    if speech is None:
        raise RuntimeError('model produced no audio')
    path = out_path(args) if save else temp_wav_path()
    # soundfile instead of torchaudio.save (torchaudio>=2.9 needs TorchCodec/FFmpeg for I/O);
    # same format the daemon serves: 16-bit PCM WAV
    soundfile.write(path, speech.numpy().T.squeeze(), model.sample_rate, format='WAV', subtype='PCM_16')
    print_generation(t0, path if save else None)
    return path


# ---------- main ----------

def speak_once(text, args, url, model, save):
    print(f'Speaking: {text[:80]}{"..." if len(text) > 80 else ""}', flush=True)
    wav = daemon_speak(url, text, args, save) if url else local_speak(model, text, args, save)
    try:
        play(wav, args.no_play)
    finally:
        if not save:
            os.remove(wav)  # temporary file existed only for playback


def main():
    parser = argparse.ArgumentParser(description='CosyVoice TTS helper')
    parser.add_argument('text', nargs='*', help='text to speak (omit for interactive mode)')
    parser.add_argument('--prompt', default=DEFAULT_PROMPT)
    parser.add_argument('--prompt-text', default=DEFAULT_PROMPT_TEXT)
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--out', default='output',
                        help='directory for saved WAVs (one-shot local runs only)')
    parser.add_argument('--no-play', action='store_true',
                        help='skip playback; daemon/interactive runs refuse this '
                             '(nothing would be kept), one-shot local still saves a WAV')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto',
                        help='auto: daemon if running else GPU-when-available; cpu/cuda force local loading')
    parser.add_argument('--gpu', type=int, default=None, help='local CUDA device index for local loading')
    parser.add_argument('--no-daemon', action='store_true', help='ignore the TTS daemon, load model locally')
    args = parser.parse_args()

    if not os.path.exists(args.prompt):
        sys.exit(f'prompt audio not found: {args.prompt}')

    stdin_mode = len(sys.argv) > 1 and sys.argv[1] == '-'
    interactive = not args.text and not stdin_mode

    # device selection must happen before torch gets imported anywhere
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    url = None
    if not args.no_daemon and args.device == 'auto':
        url = daemon_url()

    # audio that would be neither played nor saved is pure waste - refuse early
    if args.no_play and (url or interactive):
        sys.exit('--no-play discards all audio in this mode (daemon and interactive '
                 'runs do not save WAVs); remove --no-play, or use a one-shot local '
                 'run with --no-daemon to get a saved file.')

    model = None
    if url:
        print(f'Using TTS daemon at http://127.0.0.1:{DAEMON_PORT} (fast path).', flush=True)
    else:
        if args.device != 'auto':
            print(f'Device forced to {args.device.upper()} - loading model locally.', flush=True)
        elif not args.no_daemon:
            print('TTS daemon not running - loading model locally '
                  '(tip: ./tts_daemon.sh start for instant synthesis).', flush=True)
        model = load_model(args)

    # one-shot mode: explicit text, or "-" to read stdin
    if args.text or stdin_mode:
        text = sys.stdin.read().strip() if stdin_mode else ' '.join(args.text).strip()
        if not text:
            sys.exit('no input text')
        speak_once(text, args, url, model, save=url is None)
        return

    # interactive mode
    print('\nInteractive mode - type a line and press Enter to hear it. (:q to quit)\n', flush=True)
    while True:
        try:
            line = input('speak> ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (':q', ':quit', ':exit'):
            break
        try:
            speak_once(line, args, url, model, save=False)  # REPL never saves files
        except KeyboardInterrupt:
            print('(interrupted)', file=sys.stderr)
        except Exception as e:  # keep the session alive on a bad sentence
            print(f'ERROR: {e}', file=sys.stderr)


if __name__ == '__main__':
    main()
