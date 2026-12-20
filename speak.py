#!/usr/bin/env python3
"""speak.py - tiny text-to-speech helper for CosyVoice on a 4GB GPU.

Usage:
    ./speak.py "Some text to speak"     # one-shot: synthesize, save WAV, play it
    ./speak.py                          # interactive mode: type lines, hear them
    echo "text" | ./speak.py -          # read text from stdin (one-shot)

If the TTS daemon is running (./tts_daemon.sh start), synthesis goes through
it - no model load per invocation (up to a minute on a small GPU) - and, on a
GPU fast enough for it, its audio is streamed into the player while it is
generated, so playback starts after about a second.
Otherwise the model is loaded locally in this process (slower first call,
works standalone).

WAV files are only written by one-shot runs that synthesize locally, unless
--no-save says otherwise: the interactive REPL and daemon synthesis play audio
without saving it (a temporary file for playback is removed afterwards - the
same thing --no-save does in one-shot local runs).
Playback: pw-play, else aplay, fed raw PCM; $TTS_PLAYER overrides it (see tts_client.py).

Options:
    --prompt PATH       reference audio for voice cloning (default: a voice from voices/ chosen
                        by language - German text austrian_male, else british_male; see
                        voices/README.md for $TTS_VOICE / $TTS_VOICE_DE)
    --prompt-text TXT   transcript of that audio, with CosyVoice3's prefix (needed with --prompt)
    --speed FLOAT       speaking speed, default 1.0
    --out DIR           directory for saved WAVs (one-shot local runs; default: output/)
    --no-save           don't save the WAV; play from a temporary file and remove it
                        (one-shot local runs only - daemon/interactive never save anyway)
    --no-play           skip playback (local one-shot still saves a WAV, unless --no-save)
    --model DIR         model directory (default: pretrained_models/Fun-CosyVoice3-0.5B)
    --device {auto,cpu,cuda,vulkan}
                        auto: use daemon if running, else the best local backend (default:
                        CUDA, else Vulkan, else CPU - see tts_vulkan.py)
                        cpu/cuda/vulkan: always load the model locally with that backend
                        (bypasses the daemon, whose backend is fixed at its startup)
    --gpu N             local CUDA device index for local loading (default: first GPU)
    --no-daemon         never use the daemon, always load the model locally

Interactive mode commands: :q to quit. Everything else is treated as text to speak.
"""
import argparse
import io
import os
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

# run as a script with another interpreter: re-exec under the project venv ($TTS_VENV: a venv that
# local_setup.sh built elsewhere, with VENV=...; relative to the repo). Not on import.
_VENV = os.path.join(REPO_DIR, os.environ.get('TTS_VENV') or '.venv')
_VENV_PY = os.path.join(_VENV, 'bin', 'python')
if __name__ == '__main__' and os.path.exists(_VENV_PY) and os.path.realpath(sys.prefix) != os.path.realpath(_VENV):
    os.execv(_VENV_PY, [_VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])

os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)

import tts_client  # noqa: E402  (stdlib only; shared with tts_mcp.py)
import tts_text  # noqa: E402  (stdlib only; numbers per language - the daemon applies it itself)

DEFAULT_MODEL = 'pretrained_models/Fun-CosyVoice3-0.5B'


def voice_of(text, args):
    """(prompt audio, prompt text) for this text: --prompt if given, else the voice for its language."""
    return (args.prompt, args.prompt_text) if args.prompt else tts_client.voice_for_text(text)


def play_pcm(reader, rate):
    """Feed raw 16-bit mono PCM from reader to the player as it arrives; returns when played."""
    cmd = tts_client.raw_player_command(rate)
    if cmd is None:
        print('WARNING: no audio player found (tried pw-play, aplay; or set TTS_PLAYER).', file=sys.stderr)
        return
    player = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
    try:
        _, error = tts_client.pump(reader, player)
        player.wait()
    except KeyboardInterrupt:
        player.kill()
        player.wait()
        print('(playback interrupted)', file=sys.stderr)
        return
    if error is not None:
        print(f'WARNING: the audio stream broke off: {error}', file=sys.stderr)
    elif player.returncode != 0:
        print(f'WARNING: {os.path.basename(cmd[0])} exited with {player.returncode}', file=sys.stderr)


def play(wav_path, no_play):
    if no_play:
        return
    with wave.open(wav_path) as w:
        frames, rate = w.readframes(w.getnframes()), w.getframerate()
    play_pcm(io.BytesIO(frames), rate)


def out_path(args):
    os.makedirs(args.out, exist_ok=True)
    return os.path.join(
        args.out, 'speak_{}.wav'.format(datetime.now().strftime('%Y%m%d_%H%M%S_%f')))


def temp_wav_path():
    """Temporary WAV for playback only - interactive/daemon/--no-save runs are not saved."""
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

def daemon_info():
    """The daemon's health info if it is ready, else None."""
    info = tts_client.health()
    return info if info and info.get('status') == 'ok' else None


def daemon_speak(info, text, args):
    """Synthesize via the daemon, streaming the audio into the player (never saved)."""
    # always name the voice: the daemon's own defaults may differ (its environment at startup),
    # and it caches prepared voices, so sending them costs nothing
    prompt, prompt_text = voice_of(text, args)
    payload = {'text': text, 'speed': args.speed,
               'prompt_path': os.path.abspath(prompt), 'prompt_text': prompt_text}
    t0 = time.time()
    reader, rate = tts_client.open_speech(payload, info)
    try:
        print(f'  (audio starts after {time.time() - t0:.1f}s)', flush=True)
        play_pcm(reader, rate)
    finally:
        reader.close()


# ---------- local (in-process) path ----------

def load_model(args):
    import tts_vulkan  # backends: CUDA, Vulkan, CPU
    print(f'Loading {args.model} (backend: {args.device}; 10 s to a minute, depending on the GPU)...', flush=True)
    t0 = time.time()
    model, backend, device = tts_vulkan.load_model(args.model, args.device)
    if backend == 'cpu' and args.device == 'auto':
        print('WARNING: no GPU backend available, running on the CPU (slow).', file=sys.stderr)
    print(f'Model ready in {time.time() - t0:.0f}s ({backend} on {device}).', flush=True)
    return model


def local_speak(model, text, args, save):
    import soundfile
    import torch
    t0 = time.time()
    speech = None
    prompt, prompt_text = voice_of(text, args)
    for batch in model.inference_zero_shot(tts_text.prepare(text), prompt_text, prompt,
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

def speak_once(text, args, info, model, save):
    print(f'Speaking: {text[:80]}{"..." if len(text) > 80 else ""}', flush=True)
    if info:
        daemon_speak(info, text, args)
        return
    wav = local_speak(model, text, args, save)
    try:
        play(wav, args.no_play)
    finally:
        if not save:
            os.remove(wav)  # temporary file existed only for playback


def main():
    parser = argparse.ArgumentParser(description='CosyVoice TTS helper')
    parser.add_argument('text', nargs='*', help='text to speak (omit for interactive mode)')
    parser.add_argument('--prompt', default=None)
    parser.add_argument('--prompt-text', default=None)
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--out', default='output',
                        help='directory for saved WAVs (one-shot local runs only)')
    parser.add_argument('--no-save', action='store_true',
                        help='do not save the WAV; play from a temporary file and remove it '
                             '(one-shot local runs only - daemon/interactive runs never save anyway)')
    parser.add_argument('--no-play', action='store_true',
                        help='skip playback; refused when nothing would be kept anyway '
                             '(daemon/interactive runs, or --no-save)')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'vulkan'], default='auto',
                        help='auto: daemon if running else the best local backend; cpu/cuda/vulkan force local loading')
    parser.add_argument('--gpu', type=int, default=None, help='local CUDA device index for local loading')
    parser.add_argument('--no-daemon', action='store_true', help='ignore the TTS daemon, load model locally')
    args = parser.parse_args()

    if args.prompt:
        if not os.path.exists(args.prompt):
            sys.exit(f'prompt audio not found: {args.prompt}')
        if not args.prompt_text:
            sys.exit('--prompt needs --prompt-text: the exact transcript of that audio, prefixed with '
                     f'{tts_client.CV3_PROMPT_PREFIX!r} for CosyVoice3')
    elif args.prompt_text:
        sys.exit('--prompt-text only goes with --prompt')
    else:
        try:  # the voices chosen by language must exist
            tts_client.voice(tts_client.DEFAULT_VOICE)
            if tts_client.GERMAN_VOICE:
                tts_client.voice(tts_client.GERMAN_VOICE)
        except FileNotFoundError as e:
            sys.exit(f'speak.py: {e}')

    stdin_mode = len(sys.argv) > 1 and sys.argv[1] == '-'
    interactive = not args.text and not stdin_mode

    # device selection must happen before torch gets imported anywhere
    if args.device in ('cpu', 'vulkan'):  # PyTorch stays on the CPU; Vulkan needs no CUDA
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    info = None
    if not args.no_daemon and args.device == 'auto':
        info = daemon_info()

    # audio that would be neither played nor saved is pure waste - refuse early
    if args.no_play and (info or interactive or args.no_save):
        sys.exit('--no-play discards all audio in this mode: daemon/interactive runs never '
                 'save WAVs, and --no-save skips saving in one-shot local runs; remove '
                 '--no-play or --no-save.')

    model = None
    if info:
        print(f'Using TTS daemon at {tts_client.DAEMON_URL} (fast path).', flush=True)
    else:
        if args.device != 'auto':
            print(f'Device forced to {args.device.upper()} - loading model locally.', flush=True)
        elif not args.no_daemon:
            print('TTS daemon not running - loading model locally '
                  '(tip: ./tts_daemon.sh start for instant synthesis).', flush=True)
        try:
            model = load_model(args)
        except (RuntimeError, FileNotFoundError) as e:  # backend unavailable, no model
            sys.exit(f'speak.py: {e}')

    # one-shot mode: explicit text, or "-" to read stdin
    if args.text or stdin_mode:
        text = sys.stdin.read().strip() if stdin_mode else ' '.join(args.text).strip()
        if not text:
            sys.exit('no input text')
        try:
            speak_once(text, args, info, model, save=info is None and not args.no_save)
        except tts_client.DaemonError as e:
            sys.exit(f'ERROR: {e}')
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
            speak_once(line, args, info, model, save=False)  # REPL never saves files
        except KeyboardInterrupt:
            print('(interrupted)', file=sys.stderr)
        except Exception as e:  # keep the session alive on a bad sentence
            print(f'ERROR: {e}', file=sys.stderr)


if __name__ == '__main__':
    main()
