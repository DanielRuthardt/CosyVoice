"""tts_client.py - get speech from the TTS daemon and play it (stdlib only).

Shared by speak.py (runs in .venv) and tts_mcp.py (runs in .venv-mcp). Audio travels as raw
16-bit little-endian mono PCM: streamed by the daemon while it is generated (/tts/stream), or
taken from a complete WAV (/tts) when the daemon cannot stream it, and piped into a player's
stdin - playback starts with the first chunk and no temporary files are involved.

Environment:
    TTS_PORT     daemon port (default 50777)
    TTS_PLAYER   playback command reading raw PCM from stdin; {rate} is replaced by the sample
                 rate (default: pw-play --raw ..., else aplay -t raw ...)
    TTS_VOICE    default voice, a name in voices/ (default british_male; see voices/README.md)
    TTS_VOICE_DE voice for German text (default austrian_male; empty: TTS_VOICE for everything)
"""
import contextlib
import http.client
import io
import json
import os
import re
import shlex
import shutil
import urllib.error
import urllib.request
import uuid
import wave

DAEMON_URL = 'http://127.0.0.1:{}'.format(os.environ.get('TTS_PORT', '50777'))
VOICES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'voices')
DEFAULT_VOICE = os.environ.get('TTS_VOICE', 'british_male')
GERMAN_VOICE = os.environ.get('TTS_VOICE_DE', 'austrian_male')  # empty: German uses DEFAULT_VOICE too
CV3_PROMPT_PREFIX = 'You are a helpful assistant.<|endofprompt|>'

# frequent words of one language only (no "in", "an", "so", "was", "will", "war", "hat", ...)
_GERMAN_WORDS = frozenset(
    'der die das den dem des und ist nicht ich du er sie es wir ihr ein eine einen einem einer mit auf'
    ' für von zu zum zur im auch noch nach wie oder aber wenn dass weil sich mich mir dir dich uns euch'
    ' ja nein danke bitte fertig erledigt habe haben bist sind wird werden kann können soll sollen muss'
    ' müssen gibt jetzt hier schon nur sehr alle alles bei aus über'.split())
_ENGLISH_WORDS = frozenset(
    'the and is are not you it with for of to this that were would can could should have has had be been'
    ' do does did what which there their they them we our your my me he she his her a on at by from but'
    ' if or all any yes done please thanks'.split())


def language(text):
    """'de' if text reads as German, else 'en'. A word-list heuristic - enough to pick a voice."""
    words = re.findall(r'[a-zäöüß]+', text.lower())
    german = sum(w in _GERMAN_WORDS or any(c in 'äöüß' for c in w) for w in words)
    english = sum(w in _ENGLISH_WORDS for w in words)
    return 'de' if german > english else 'en'


def voice_for_text(text):
    """Voice (audio path, prompt text) that should speak `text`: GERMAN_VOICE for German text."""
    return voice(GERMAN_VOICE if GERMAN_VOICE and language(text) == 'de' else DEFAULT_VOICE)


def voice(name=DEFAULT_VOICE):
    """(prompt audio path, CosyVoice3 prompt text) of voices/<name>.flac|.wav + <name>.txt."""
    for ext in ('.flac', '.wav'):
        audio = os.path.join(VOICES_DIR, name + ext)
        if os.path.exists(audio):
            break
    else:
        raise FileNotFoundError(f'no voice {name!r} in {VOICES_DIR} (expected {name}.flac or {name}.wav)')
    with open(os.path.join(VOICES_DIR, name + '.txt'), encoding='utf-8') as f:
        return audio, CV3_PROMPT_PREFIX + f.read().strip()


def voice_gender(name):
    """'male', 'female' or None (unknown, or 'neutral') for voices/<name>: from <name>.json
    ({"gender": ...}, the attribute SSML selects voices by), else from a _male/_female suffix."""
    try:
        with open(os.path.join(VOICES_DIR, name + '.json'), encoding='utf-8') as f:
            gender = json.load(f).get('gender')
        if gender in ('male', 'female', 'neutral'):
            return gender if gender != 'neutral' else None
    except (OSError, ValueError, AttributeError):
        pass
    return next((g for g in ('male', 'female') if name.endswith('_' + g)), None)


def voices_in_use(info=None):
    """Names of the voices the daemon speaks with: default, and the one for German if set.
    From its /health answer (`info`), else from TTS_VOICE / TTS_VOICE_DE as seen here."""
    voices = (info or {}).get('voices') or {'default': DEFAULT_VOICE, 'de': GERMAN_VOICE}
    return [v for v in (voices.get('default'), voices.get('de')) if v]


class DaemonError(Exception):
    """The daemon refused a request (the message includes its reason) or could not be reached."""


def health(timeout=2):
    """The daemon's /health JSON, or None when it is unreachable."""
    try:
        with urllib.request.urlopen(DAEMON_URL + '/health', timeout=timeout) as resp:
            return json.load(resp)
    except (OSError, ValueError):
        return None


def request(path, payload, timeout=1800):
    """POST JSON to the daemon; returns the open response."""
    req = urllib.request.Request(DAEMON_URL + path, data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        detail = e.read().decode('utf-8', 'replace')
        try:
            detail = json.loads(detail).get('detail', detail)
        except (ValueError, AttributeError):
            pass
        raise DaemonError(f'The TTS daemon rejected the request (HTTP {e.code}): {detail}') from None
    except OSError as e:
        raise DaemonError(f'Cannot reach the TTS daemon: {e}') from None


def new_request_id():
    """For a request's "request_id": cancel() can then stop it."""
    return uuid.uuid4().hex


def cancel(request_id):
    """Ask the daemon to stop a request (best effort: errors are ignored). Needed where a waiting
    client cannot simply close its connection - the daemon stops a request whose client goes away."""
    with contextlib.suppress(DaemonError, OSError, http.client.HTTPException):
        with request('/cancel', {'request_id': request_id}, timeout=10) as resp:
            resp.read()


def open_speech(payload, info=None):
    """Start synthesis of payload (text, speed, ...). Returns (reader, sample_rate); reader.read1()
    yields raw PCM - while it is generated if the daemon streams (GPU daemons), else all at once.
    Close the reader when done; closing it early tells the daemon to stop."""
    info = info if info is not None else (health() or {})
    # the daemon offers streaming only on a GPU (CUDA or Vulkan) that generates faster than it plays
    if info.get('streaming'):
        resp = request('/tts/stream', payload)
        return resp, int(resp.headers['X-Sample-Rate'])
    with request('/tts', payload) as resp:
        data = resp.read()
    with wave.open(io.BytesIO(data)) as w:
        return io.BytesIO(w.readframes(w.getnframes())), w.getframerate()


def raw_player_command(rate):
    """Command that plays raw 16-bit little-endian mono PCM at `rate` Hz from stdin, or None."""
    custom = os.environ.get('TTS_PLAYER')
    if custom:
        return shlex.split(custom.replace('{rate}', str(rate)))
    if shutil.which('pw-play'):
        return [shutil.which('pw-play'), '--raw', f'--rate={rate}', '--channels=1', '--format=s16', '-']
    if shutil.which('aplay'):
        return [shutil.which('aplay'), '-q', '-t', 'raw', '-f', 'S16_LE', '-c', '1', '-r', str(rate), '-']
    return None


def pump(reader, player):
    """Copy PCM from reader into the player's stdin as it arrives, then close stdin.

    Returns (bytes copied, error): error is set if the daemon's stream broke off. A player that
    went away (killed, or exited on its own) simply ends the copy.
    """
    copied = 0
    try:
        while True:
            chunk = reader.read1(65536)
            if not chunk:
                return copied, None
            player.stdin.write(chunk)
            player.stdin.flush()
            copied += len(chunk)
    except (BrokenPipeError, ValueError):
        return copied, None
    except (http.client.HTTPException, OSError) as e:
        return copied, e
    finally:
        with contextlib.suppress(OSError, ValueError):
            player.stdin.close()
