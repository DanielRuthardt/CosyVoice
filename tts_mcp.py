#!/usr/bin/env python3
"""tts_mcp.py - MCP server that lets agents speak through the shared CosyVoice TTS daemon.

Tools:
    speak               say text on this machine's speakers; on a fast GPU the audio is streamed
                        from the daemon while it is generated, so playback starts after about a
                        second. Returns when playback has finished - or at once with wait=false,
                        and the speech plays in the background, after this server's earlier speech
    synthesize_to_file  synthesize text into a new WAV file without playing it

The server's instructions ask the agent for a spoken summary at the end of each turn, in
Simplified Technical English (ASD-STE100), with wait=false; TTS_MCP_SUMMARIES=off leaves that
out, so the agent speaks only when asked to.

When the speaker changes - another agent spoke last, or nobody for 10 minutes - the speech
starts with an announcement: "Hey, Otto here, working on CosyVoice." (German text: "Hallo, hier
ist Otto, ich arbeite an CosyVoice."). The nickname belongs to the agent session (OpenCode
sends its ID with each call), the project is this server's working directory; see
tts_speaker.py. The announcement and the speech are one utterance - unless another agent
speaks in between, after the speech went out without it: then it is synthesized on its own.
`tts_mcp.py --introduce SESSION_ID` says the announcement alone, at once: the OpenCode plugin
runs it when a session starts, and when it is back after a break.

Every MCP client session starts its own copy of this small stdio server (no torch, starts in
well under a second); all copies share one keep-warm daemon (tts_daemon.py on
127.0.0.1:$TTS_PORT). If no daemon is running, the first tool call starts one through
`tts_daemon.sh start --no-wait` - serialised by a lock, detached so it outlives the agent -
and reports progress while the model loads. Later calls, from any agent, reuse it;
`./tts_daemon.sh stop` frees the VRAM again. Playback is serialised across all agents, so
they never talk over each other.

Runs in its own venv (.venv-mcp, built by local_setup.sh): the MCP SDK needs newer
pydantic/uvicorn than the pinned TTS stack in .venv. It re-execs itself there, so register
the absolute path of this file as a stdio server command, e.g.
    opencode mcp add tts --global -- /path/to/CosyVoice/tts_mcp.py
    claude mcp add --scope user tts -- /path/to/CosyVoice/tts_mcp.py

Environment (set in the MCP client config):
    TTS_MCP_AUTOSTART      lazy (default): start the daemon on the first tool call
                           eager: start it as soon as this server launches
                           off: never start it; tools fail until `./tts_daemon.sh start`
    TTS_MCP_START_TIMEOUT  seconds a tool call waits for a loading daemon (default 300)
    TTS_MCP_MAX_CHARS      longest accepted text (default 2000)
    TTS_MCP_SUMMARIES      on (default): the instructions ask for spoken summaries; off: they don't
    TTS_MCP_ANNOUNCE       change (default): announce the speaker when it changes; always; off
    TTS_PLAYER             playback command reading raw 16-bit mono PCM from stdin; {rate} is
                           replaced by the sample rate (default: pw-play --raw, else aplay)
    TTS_PORT, TTS_MODEL    as for the daemon (see tts_daemon.py)
"""
import os
import sys

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(REPO_DIR, '.venv-mcp')

# re-exec inside .venv-mcp (sys.prefix is the venv directory only when running from it)
if os.path.realpath(sys.prefix) != os.path.realpath(VENV_DIR):
    _venv_python = os.path.join(VENV_DIR, 'bin', 'python')
    if not os.path.exists(_venv_python):
        sys.exit(f'tts_mcp.py: {_venv_python} is missing - run ./local_setup.sh first')
    os.execv(_venv_python, [_venv_python, os.path.abspath(__file__)] + sys.argv[1:])

import asyncio
import contextlib
import fcntl
import http.client
import io
import logging
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from datetime import datetime
from typing import Annotated

import anyio
from pydantic import Field

import tts_client  # stdlib only; shared with speak.py
import tts_speaker  # stdlib only; nicknames and when to announce them
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

DAEMON_SH = os.path.join(REPO_DIR, 'tts_daemon.sh')
RUN_DIR = os.path.join(REPO_DIR, '.daemon')
PID_FILE = os.path.join(RUN_DIR, 'tts_daemon.pid')
LOG_FILE = os.path.join(RUN_DIR, 'tts_daemon.log')
PLAYBACK_LOCK = os.path.join(RUN_DIR, 'playback.lock')
OUTPUT_DIR = os.path.join(REPO_DIR, 'output')
SESSION_META = 'ai.opencode/sessionID'  # OpenCode's session ID in a tool call's _meta
PAUSE = 0.25  # seconds of silence between an announcement and the speech

AUTOSTART = os.environ.get('TTS_MCP_AUTOSTART', 'lazy')
START_TIMEOUT = float(os.environ.get('TTS_MCP_START_TIMEOUT', '300'))
MAX_CHARS = int(os.environ.get('TTS_MCP_MAX_CHARS', '2000'))
SUMMARIES = os.environ.get('TTS_MCP_SUMMARIES', 'on')
ANNOUNCE = os.environ.get('TTS_MCP_ANNOUNCE', 'change')
if AUTOSTART not in ('lazy', 'eager', 'off'):
    sys.exit(f'tts_mcp.py: TTS_MCP_AUTOSTART must be lazy, eager or off, not {AUTOSTART!r}')
if SUMMARIES not in ('on', 'off'):
    sys.exit(f'tts_mcp.py: TTS_MCP_SUMMARIES must be on or off, not {SUMMARIES!r}')
if ANNOUNCE not in ('change', 'always', 'off'):
    sys.exit(f'tts_mcp.py: TTS_MCP_ANNOUNCE must be change, always or off, not {ANNOUNCE!r}')
SPEAKERS = tts_speaker.Speakers(RUN_DIR)
PROJECT = tts_speaker.project_name()  # clients start this server in the project's directory

log = logging.getLogger('tts_mcp')


# ---------- daemon access (blocking; called from worker threads) ----------

def daemon_ready():
    info = tts_client.health()
    return bool(info) and info.get('status') == 'ok'


def daemon_alive():
    """The pid-file process exists and is tts_daemon.py (it may still be loading)."""
    try:
        with open(PID_FILE) as f:
            pid = int(f.read().strip())
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return b'tts_daemon.py' in f.read()
    except (OSError, ValueError):
        return False


def start_daemon():
    """Launch the daemon unless it runs (locked and detached by tts_daemon.sh); no waiting."""
    proc = subprocess.run([DAEMON_SH, 'start', '--no-wait'], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    if proc.returncode != 0:
        raise ToolError(f'Could not start the TTS daemon: {proc.stdout.strip()}')
    log.info('tts_daemon.sh start: %s', proc.stdout.strip())


def daemon_log_tail(lines=15):
    try:
        with open(LOG_FILE, 'rb') as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 16384))
            return '\n'.join(f.read().decode('utf-8', 'replace').splitlines()[-lines:])
    except OSError:
        return '(no daemon log found)'


def synthesize(text, speed, request_id):
    """Complete WAV (mono 16-bit PCM) from /tts - for files, where streaming gains nothing."""
    try:
        with tts_client.request('/tts', {'text': text, 'speed': speed, 'request_id': request_id}) as resp:
            return resp.read()
    except tts_client.DaemonError as e:
        raise ToolError(str(e)) from None
    except (http.client.HTTPException, OSError) as e:
        raise ToolError(f'Lost the connection to the TTS daemon during synthesis: {e}') from None


def announcement_audio(text):
    """(raw PCM, sample rate) of an announcement on its own, followed by a short pause. Fresh
    each time, like all speech: a cached take would repeat a rare bad one forever."""
    data = synthesize(text, 1.0, tts_client.new_request_id())
    with wave.open(io.BytesIO(data)) as w:
        rate = w.getframerate()
        return w.readframes(w.getnframes()) + bytes(2 * int(rate * PAUSE)), rate


def feed(player, pcm):
    """Write audio into the player's stdin (it may have gone away: then pump ends too)."""
    with contextlib.suppress(BrokenPipeError, ValueError):
        player.stdin.write(pcm)
        player.stdin.flush()


def stop_request(request_id):
    """The call ended early (cancelled, or failed): the daemon should stop working on it. The
    worker thread waiting for its answer cannot close the connection itself, so ask the daemon
    instead - from a thread of its own, as this runs while the call is being cancelled."""
    threading.Thread(target=tts_client.cancel, args=(request_id,), daemon=True).start()


def wav_info(data):
    """(seconds, sample rate) of a WAV in memory."""
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate(), w.getframerate()


async def ensure_daemon(ctx=None):
    """Make sure a healthy daemon is running. Returns None if it already was, else a note.
    Reports progress while the model loads through ctx, if given (background speech has none)."""
    if await anyio.to_thread.run_sync(daemon_ready):
        return None
    if AUTOSTART == 'off':
        raise ToolError('The TTS daemon is not running and TTS_MCP_AUTOSTART=off; '
                        f'start it with: {DAEMON_SH} start')
    t0 = time.monotonic()
    await anyio.to_thread.run_sync(start_daemon)
    while not await anyio.to_thread.run_sync(daemon_ready):
        elapsed = time.monotonic() - t0
        if not await anyio.to_thread.run_sync(daemon_alive):
            raise ToolError('The TTS daemon exited while loading the model. Last log lines:\n'
                            + daemon_log_tail())
        if elapsed > START_TIMEOUT:
            raise ToolError(f'The TTS model is still loading after {elapsed:.0f}s; the daemon keeps '
                            'loading in the background - try again in a minute.')
        if ctx is not None:
            await ctx.report_progress(elapsed, message=f'Loading the TTS model ({elapsed:.0f}s)...')
        await anyio.sleep(1)
    return (f'(The shared TTS daemon was not running; waited {time.monotonic() - t0:.0f}s for the model '
            'to load. It stays loaded for later calls.)')


# ---------- playback ----------

SETPRIV = shutil.which('setpriv')


def player_env():
    """Some MCP clients start servers with a minimal environment; PipeWire/PulseAudio clients
    need XDG_RUNTIME_DIR to find the sound server."""
    env = dict(os.environ)
    runtime_dir = f'/run/user/{os.getuid()}'
    if 'XDG_RUNTIME_DIR' not in env and os.path.isdir(runtime_dir):
        env['XDG_RUNTIME_DIR'] = runtime_dir
    return env


@contextlib.asynccontextmanager
async def playback_turn():
    """Cross-process lock: agents speaking at the same time take turns instead of overlapping."""
    os.makedirs(RUN_DIR, exist_ok=True)
    fd = os.open(PLAYBACK_LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await anyio.sleep(0.2)
        yield
    finally:
        os.close(fd)  # releases the lock


async def play_stream(reader, rate, key=None, intro=None, name=None):
    """Play raw PCM from reader as it arrives, in this machine's playback turn. intro: async
    function, called once the turn has begun; raw PCM it returns (at `rate`) plays first. The
    turn ends by recording `key` (called `name`) as the last speaker. Returns (seconds played,
    intro included)."""
    cmd = tts_client.raw_player_command(rate)
    if cmd is None:
        raise ToolError('No audio player found (tried pw-play and aplay); set TTS_PLAYER, '
                        'or use synthesize_to_file instead.')
    # --pdeathsig: the player stops even if this server is killed without a chance to clean up
    run = ([SETPRIV, '--pdeathsig', 'TERM', '--'] if SETPRIV else []) + cmd
    async with playback_turn():
        lead = await intro() if intro else None
        with tempfile.TemporaryFile() as errors:
            player = subprocess.Popen(run, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                      stderr=errors, env=player_env())
            try:
                if lead:
                    await anyio.to_thread.run_sync(feed, player, lead, abandon_on_cancel=True)
                copied, error = await anyio.to_thread.run_sync(tts_client.pump, reader, player,
                                                               abandon_on_cancel=True)
                await anyio.to_thread.run_sync(player.wait, abandon_on_cancel=True)
            except BaseException:  # call cancelled or client gone: stop the audio right away
                player.kill()
                player.wait()
                raise
            finally:
                if key:  # the listener heard this speaker last, even if only in part
                    with contextlib.suppress(OSError):
                        SPEAKERS.spoke(key, name)
            if error is not None:
                raise ToolError(f'The audio stream from the TTS daemon broke off: {error}')
            if player.returncode != 0:
                errors.seek(0)
                raise ToolError(f'Audio playback failed ({shlex.join(cmd)} exited with {player.returncode}): '
                                + errors.read().decode('utf-8', 'replace').strip()[-500:])
    return (copied + len(lead or b'')) / 2 / rate, bool(lead)


# ---------- MCP server ----------

INSTRUCTIONS = (
    "Text-to-speech on the user's own computer (local CosyVoice model). speak() says text out loud; "
    'synthesize_to_file() writes a WAV file instead. Write spoken text as plain sentences: no markdown, '
    'code, file names, paths, URLs or lists. speak() returns once the speech has been played, or at once '
    'with wait=false: the speech then plays in the background, after any earlier speech. The first call '
    'can take a minute while the shared model loads; later calls from any agent are quick.')
# Simplified Technical English: short, unambiguous sentences suit listening, where nothing can be re-read
SUMMARY_RULE = (
    ' Spoken summaries: at the end of each turn, just before your final answer, call speak() with '
    'wait=false and a summary of that answer. Write it in Simplified Technical English (ASD-STE100): at '
    'most three short sentences, active voice, one fact per sentence. Say the result first, then what the '
    'user must do or decide. Write numbers as words. Use the language of the conversation. Speak progress '
    'notes only when the user asks for them. Subagents do not speak.')

mcp = MCPServer(
    'cosyvoice-tts',
    version='1.1',
    instructions=INSTRUCTIONS + (SUMMARY_RULE if SUMMARIES == 'on' else ''),
)

Text = Annotated[str, Field(
    min_length=1, max_length=MAX_CHARS,
    description=(f'What to say, as plain text (at most {MAX_CHARS} characters). Chinese, English, '
                 'Japanese, Korean, German, Spanish, French, Italian or Russian.'))]
Speed = Annotated[float, Field(ge=0.5, le=2.0, description='Speaking rate; 1.0 is normal.')]
Wait = Annotated[bool, Field(description=(
    'true: return when the speech has been played. false: return at once; the speech plays in the '
    'background, after any earlier speech (use it for summaries, so you can go on working).'))]


def clean(text):
    text = text.strip()
    if not text:
        raise ToolError('Nothing to say: the text is empty.')
    return text


_order = []  # [anyio.Lock]: this server's speech plays in call order (the lock queues FIFO)
_background = set()  # running background speech tasks (asyncio keeps only weak references)
_failures = {}  # speaker key -> errors of its background speech, reported by its next speak call


def speech_order():
    if not _order:
        _order.append(anyio.Lock())  # created in the server's event loop, on first use
    return _order[0]


def name_pool(info):
    """The nicknames that fit the daemon's voices (`info`: its /health answer): male names for
    male voices, and so on - see tts_speaker.names_for."""
    return tts_speaker.names_for(tts_client.voice_gender(v) for v in tts_client.voices_in_use(info))


class Announcement:
    """This speech's announcement of its speaker ("Hey, Otto here, working on CosyVoice.")."""

    def __init__(self, key, text, info):
        self.key = key
        self.name = SPEAKERS.name(key, name_pool(info))
        self.text = tts_speaker.announcement(self.name, PROJECT, tts_client.language(text))

    async def due(self):
        return await anyio.to_thread.run_sync(SPEAKERS.due, self.key, ANNOUNCE, self.name)

    def intro(self, rate):
        """For play_stream, when the speech went out without the announcement because none was
        due: another agent may have spoken since, which is certain only in the playback turn.
        Then the announcement is synthesized on its own (the speech waits for it)."""
        async def lead():
            if not await self.due():
                return None
            try:
                pcm, clip_rate = await anyio.to_thread.run_sync(announcement_audio, self.text, abandon_on_cancel=True)
            except (ToolError, OSError, wave.Error, EOFError) as e:  # speak without it
                log.warning('could not synthesize the announcement %r: %s', self.text, e)
                return None
            return pcm if clip_rate == rate else None
        return lead


async def say(text, speed, key, ctx=None):
    """Synthesize text and play it, after this server's earlier speech, announcing the speaker
    `key` first if it differs from the last one. Returns the tool's report. A cancelled call
    stops its synthesis and playback at once."""
    async with speech_order():
        note = await ensure_daemon(ctx)
        info = await anyio.to_thread.run_sync(tts_client.health)
        announcement = prepended = None
        if ANNOUNCE != 'off':
            announcement = await anyio.to_thread.run_sync(Announcement, key, text, info)
            # due now: one utterance, which sounds natural (stays due: this speaker's speech is
            # serialized here, and only another speaker's turn or time can change the answer)
            prepended = await announcement.due()
        spoken = f'{announcement.text} {text}' if prepended else text
        cancelled = threading.Event()
        request_id = tts_client.new_request_id()

        def open_speech():
            reader, rate = tts_client.open_speech({'text': spoken, 'speed': speed, 'request_id': request_id}, info)
            if cancelled.is_set():  # call cancelled while waiting for the first audio
                reader.close()
            return reader, rate

        t0 = time.monotonic()
        try:
            reader, rate = await anyio.to_thread.run_sync(open_speech, abandon_on_cancel=True)
        except tts_client.DaemonError as e:
            raise ToolError(str(e)) from None
        except BaseException:
            cancelled.set()
            stop_request(request_id)  # else the daemon would finish the synthesis (on a slow GPU: minutes)
            raise
        first_audio = time.monotonic() - t0
        try:
            late = announcement.intro(rate) if announcement and not prepended else None
            seconds, introduced = await play_stream(reader, rate, key, late, announcement and announcement.name)
            announced = prepended or introduced
        except BaseException:
            stop_request(request_id)  # a live stream may still be generating
            raise
        finally:
            reader.close()  # closing a live stream early also makes the daemon stop
    return ' '.join(filter(None, [
        f'Spoke {seconds:.1f}s of audio; the first audio was ready after {first_audio:.1f}s.',
        f'It began with "{announcement.text}"' if announced else '', note]))


async def say_in_background(text, speed, key):
    """Background speech: nobody waits for it, so a failure is logged and reported by the
    speaker's next speak call. It ends with this server (shutdown cancels it, which stops the
    player)."""
    try:
        await say(text, speed, key)
    except Exception as e:  # noqa: BLE001 - ToolError, or anything unexpected
        log.warning('background speech failed: %s', e)
        _failures.setdefault(key, []).append(str(e))


@mcp.tool(title='Speak aloud', annotations=ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False))
async def speak(ctx: Context, text: Text, speed: Speed = 1.0, wait: Wait = True) -> str:
    """Say something out loud on the user's computer; returns when it has been played, or at
    once with wait=false.

    On a fast GPU the audio streams while it is generated, so it starts after about a second;
    on slower hardware it plays once it is complete. Speech is queued, so it never overlaps:
    this server's in call order, other agents' in turns.
    """
    text = clean(text)
    key = tts_speaker.speaker_key((ctx.request_context.meta or {}).get(SESSION_META))
    failed = ' '.join(f'(Earlier background speech failed: {e})' for e in _failures.pop(key, []))
    try:
        if wait:
            report = await say(text, speed, key, ctx)
        else:
            if AUTOSTART == 'off' and not await anyio.to_thread.run_sync(daemon_ready):
                raise ToolError('The TTS daemon is not running and TTS_MCP_AUTOSTART=off; '
                                f'start it with: {DAEMON_SH} start')
            task = asyncio.get_running_loop().create_task(say_in_background(text, speed, key))
            _background.add(task)
            task.add_done_callback(_background.discard)
            report = 'Speaking in the background.'
    except ToolError as e:
        raise ToolError(' '.join(filter(None, [str(e), failed]))) from None
    return ' '.join(filter(None, [report, failed]))


@mcp.tool(title='Synthesize speech to a WAV file', annotations=ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False))
async def synthesize_to_file(
        ctx: Context,
        text: Text,
        path: Annotated[str | None, Field(description=(
            'Absolute path of the .wav file to create; its directory must exist and the file must '
            'not. Default: a new file in the output/ directory of the CosyVoice checkout.'))] = None,
        speed: Speed = 1.0) -> str:
    """Synthesize speech into a new WAV file (mono 16-bit PCM) without playing it."""
    text = clean(text)
    if path is None:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        path = os.path.join(OUTPUT_DIR, datetime.now().strftime('mcp_%Y%m%d_%H%M%S_%f.wav'))
    else:
        path = os.path.expanduser(path)
        if not os.path.isabs(path):
            raise ToolError(f'path must be absolute, got {path!r}.')
        if not path.lower().endswith('.wav'):
            raise ToolError(f'path must end in .wav, got {path!r}.')
        if not os.path.isdir(os.path.dirname(path)):
            raise ToolError(f'Directory does not exist: {os.path.dirname(path)}')
        if os.path.lexists(path):
            raise ToolError(f'{path} already exists; choose a new file name.')
    note = await ensure_daemon(ctx)
    t0 = time.monotonic()
    request_id = tts_client.new_request_id()
    try:
        wav = await anyio.to_thread.run_sync(synthesize, text, speed, request_id, abandon_on_cancel=True)
    except BaseException:
        stop_request(request_id)
        raise
    synthesis = time.monotonic() - t0
    try:
        with open(path, 'xb') as f:  # exclusive create: never overwrites, even in a race
            f.write(wav)
    except OSError as e:
        raise ToolError(f'Could not write {path}: {e}') from None
    seconds, rate = wav_info(wav)
    return ' '.join(filter(None, [
        f'Wrote {path} ({seconds:.1f}s, {rate / 1000:g} kHz mono 16-bit PCM; synthesis took {synthesis:.1f}s).',
        note]))


def eager_start():
    try:
        if not daemon_ready():
            start_daemon()
    except Exception as e:  # never take the MCP server down over this; tool calls retry
        log.warning('eager daemon start failed: %s', e)


# ---------- introductions (opencode-plugin/) ----------

async def introduce(key, name, text):
    """Speak a session's introduction now. Its speaker counts as the last one as soon as the
    playback turn begins, so the agent's next speech does not repeat it. Returns seconds played."""
    await ensure_daemon()
    info = await anyio.to_thread.run_sync(tts_client.health)
    try:
        reader, rate = await anyio.to_thread.run_sync(
            tts_client.open_speech, {'text': text, 'request_id': tts_client.new_request_id()}, info)
    except tts_client.DaemonError as e:
        raise ToolError(str(e)) from None

    async def claim():  # play_stream's intro hook: nothing to play first, just take the turn
        await anyio.to_thread.run_sync(SPEAKERS.spoke, key, name)

    try:
        seconds, _ = await play_stream(reader, rate, key, claim, name)
    finally:
        reader.close()
    return seconds


def introduce_command(argv):
    """tts_mcp.py --introduce SESSION_ID [--again] [--sample TEXT]: say "Hey, Max here, working on
    <project>." for that session now (the project: the working directory). opencode-plugin/ runs
    it at the first prompt of a session, and after a break. Prints the name first, then what it
    said; a line on stderr records it (the plugin appends stderr to .daemon/introductions.log)."""
    import argparse
    parser = argparse.ArgumentParser(prog='tts_mcp.py --introduce', description=introduce_command.__doc__)
    parser.add_argument('--introduce', metavar='SESSION_ID', required=True)
    parser.add_argument('--again', action='store_true', help='back after a break: "Hey, Max here again, ..."')
    parser.add_argument('--sample', default='', help="some text in the session's language (default: English)")
    args = parser.parse_args(argv)
    key = tts_speaker.speaker_key(args.introduce)
    name = SPEAKERS.name(key, name_pool(tts_client.health()))  # no daemon yet: the voices configured here
    print(name, flush=True)
    text = tts_speaker.announcement(name, PROJECT, tts_client.language(args.sample), again=args.again)
    try:
        seconds = anyio.run(introduce, key, name, text)
    except ToolError as e:
        sys.exit(f'{datetime.now():%Y-%m-%d %H:%M:%S} {key}: no introduction: {e}')
    print(f'said "{text}" ({seconds:.1f}s)', flush=True)
    print(f'{datetime.now():%Y-%m-%d %H:%M:%S} {key}: "{text}" ({seconds:.1f}s)', file=sys.stderr, flush=True)


if __name__ == '__main__':
    if '--introduce' in sys.argv[1:]:
        introduce_command(sys.argv[1:])
        sys.exit(0)
    if AUTOSTART == 'eager':
        threading.Thread(target=eager_start, daemon=True).start()
    mcp.run()  # stdio
