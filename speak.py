#!/usr/bin/env python3
"""speak.py - tiny text-to-speech helper for CosyVoice on a 4GB GPU.

Usage:
    ./speak.py "Some text to speak"     # one-shot: synthesize, save WAV, play it
    ./speak.py                          # interactive mode: type lines, hear them
    echo "text" | ./speak.py -          # read text from stdin (one-shot)

Options:
    --prompt PATH       reference audio for voice cloning (default: asset/zero_shot_prompt.wav)
    --prompt-text TXT   transcript of the reference audio (must match --prompt)
    --speed FLOAT       speaking speed, default 1.0
    --out DIR           directory for saved WAVs (default: output/)
    --no-play           save only, don't play
    --model DIR         model directory (default: pretrained_models/Fun-CosyVoice3-0.5B)

Interactive mode commands: :q to quit. Everything else is treated as text to speak.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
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


def synthesize(model, text, args):
    """Yield-safety: collect all chunks, save the last/only one, return path."""
    import torchaudio
    os.makedirs(args.out, exist_ok=True)
    out_path = None
    t0 = time.time()
    for batch in model.inference_zero_shot(text, args.prompt_text, args.prompt,
                                           stream=False, speed=args.speed):
        out_path = os.path.join(
            args.out, 'speak_{}.wav'.format(datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
        torchaudio.save(out_path, batch['tts_speech'], model.sample_rate)
    if out_path is None:
        raise RuntimeError('model produced no audio')
    dur = 0.0
    print(f'  -> {out_path} ({time.time() - t0:.1f}s to generate)', flush=True)
    return out_path


def load_model(args):
    import torch
    if not torch.cuda.is_available():
        print('WARNING: CUDA not available, falling back to CPU (very slow).', file=sys.stderr)
    print(f'Loading {args.model} on {"GPU" if torch.cuda.is_available() else "CPU"} '
          f'(first load takes ~1 minute)...', flush=True)
    t0 = time.time()
    from cosyvoice.cli.cosyvoice import AutoModel
    model = AutoModel(model_dir=args.model, fp16=torch.cuda.is_available())
    print(f'Model ready in {time.time() - t0:.0f}s.', flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description='CosyVoice TTS helper', add_help=True)
    parser.add_argument('text', nargs='*', help='text to speak (omit for interactive mode)')
    parser.add_argument('--prompt', default=DEFAULT_PROMPT)
    parser.add_argument('--prompt-text', default=DEFAULT_PROMPT_TEXT)
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--out', default='output')
    parser.add_argument('--no-play', action='store_true')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    args = parser.parse_args()

    if not os.path.exists(args.prompt):
        sys.exit(f'prompt audio not found: {args.prompt}')

    model = load_model(args)

    # one-shot mode: explicit text, or "-" to read stdin
    if args.text or (len(sys.argv) > 1 and sys.argv[1] == '-'):
        text = ' '.join(args.text) if args.text else sys.stdin.read().strip()
        if not text:
            sys.exit('no input text')
        print(f'Speaking: {text[:80]}{"..." if len(text) > 80 else ""}', flush=True)
        wav = synthesize(model, text, args)
        play(wav, args.no_play)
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
            wav = synthesize(model, line, args)
            play(wav, args.no_play)
        except KeyboardInterrupt:
            print('(interrupted)', file=sys.stderr)
        except Exception as e:  # keep the session alive on a bad sentence
            print(f'ERROR: {e}', file=sys.stderr)


if __name__ == '__main__':
    main()