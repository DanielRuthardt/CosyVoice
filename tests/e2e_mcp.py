#!/usr/bin/env python3
"""End-to-end tests: the MCP server (tts_mcp.py), driven by the official MCP SDK client, against
the real TTS daemon. Audio goes to tests/fake_player.py, which stays silent and logs what it got.

    .venv-mcp/bin/python tests/e2e_mcp.py          # needs a running daemon: ./tts_daemon.sh start
    .venv-mcp/bin/python tests/e2e_mcp.py --cold   # also stops the daemon to test the autostart;
                                                   # it ends up running with default settings
Waits scale with the daemon's measured speed (rtf in /health), so slow GPUs and CPUs pass too,
just more slowly. Exit status: 0 if every check passed, 1 if one failed, 2 if no daemon runs.
"""
import http.client
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import wave

import anyio
from mcp import Client, MCPError, StdioServerParameters

TESTS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TESTS)
sys.path.insert(0, REPO)
import tts_client  # noqa: E402
import tts_speaker  # noqa: E402

SERVER = os.path.join(REPO, 'tts_mcp.py')
DAEMON_SH = os.path.join(REPO, 'tts_daemon.sh')
PLAYER = os.path.join(TESTS, 'fake_player.py')
PORT = int(os.environ.get('TTS_PORT', '50777'))
EN = 'The build has finished, and all of the tests have passed.'
DE = 'Der Build ist fertig, und alle Tests sind erfolgreich durchgelaufen.'
MEDIUM = 'This announcement takes a few seconds, so that there is time to interrupt it.'
LONG = ('This is a long announcement, so that there is time to interrupt it. It goes on for several '
        'sentences. Each of them adds a few more seconds of speech. Nobody should hear the end of it.')
SPOKE = re.compile(r'Spoke (\d+\.\d)s of audio; the first audio was ready after (\d+\.\d)s\.')
RTF = 1.0  # synthesis seconds per audio second, from /health once the daemon runs
results = []


def check(name, ok, detail=''):
    results.append((name, bool(ok)))
    print(f'{"PASS" if ok else "FAIL"}  {name}' + ('' if ok or not detail else f'\n      {detail}'), flush=True)


def synthesis_time(audio_seconds):
    """Generous upper bound for synthesizing that much audio on this daemon."""
    return 30 + 3 * RTF * audio_seconds


def name_pool():
    """The nicknames that fit the daemon's voices: male names for its two male voices."""
    return tts_speaker.names_for(tts_client.voice_gender(v) for v in tts_client.voices_in_use(tts_client.health()))


def server(player_log, speedup='4', **env):
    """stdio parameters for a tts_mcp.py session that plays into the fake player, in this
    checkout (the project it announces), by default without announcing speakers."""
    environment = dict(os.environ)
    environment.update(FAKE_PLAYER_LOG=player_log, FAKE_PLAYER_SPEEDUP=speedup, TTS_MCP_ANNOUNCE='off',
                       TTS_PLAYER=f'{shlex.quote(sys.executable)} {shlex.quote(PLAYER)} {{rate}}')
    environment.update(env)
    return StdioServerParameters(command=SERVER, env=environment, cwd=REPO)


async def call(client, tool, arguments, **kwargs):
    """(is_error, text) of a tool call; argument validation errors count as errors."""
    try:
        result = await client.call_tool(tool, arguments, **kwargs)
    except MCPError as e:
        return True, str(e)
    return result.is_error, ' '.join(c.text for c in result.content if c.type == 'text')


def events(player_log):
    try:
        with open(player_log) as f:
            return [json.loads(line) for line in f]
    except FileNotFoundError:
        return []


def running(pid):
    """Process exists and is not a zombie."""
    try:
        with open(f'/proc/{pid}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[0] != 'Z'
    except OSError:
        return False


def busy():
    return (tts_client.health() or {}).get('busy')


async def wait_for(condition, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        await anyio.sleep(0.1)
    return condition()


def wait_sync(condition, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not condition():
        time.sleep(0.1)
    return condition()


def wav_seconds(path):
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate(), (w.getnchannels(), w.getsampwidth(), w.getframerate())


async def test_daemon_and_tools(log):
    info = tts_client.health() or {}
    check('daemon /health: ok, voices, streaming decision, measured speed, busy flag',
          info.get('status') == 'ok' and info.get('voices', {}).get('default') and isinstance(info.get('streaming'), bool)
          and (info.get('rtf') is None or info['rtf'] > 0) and info.get('busy') is False, info)
    for mode in ('legacy', 'auto'):  # classic initialize handshake / discovery of the newer revision
        async with Client(server(log), mode=mode) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            check(f'{mode} connection: tools speak and synthesize_to_file, text required',
                  set(tools) == {'speak', 'synthesize_to_file'}
                  and all('text' in t.input_schema.get('required', []) for t in tools.values()), sorted(tools))
            instructions = client.instructions or ''
            check(f'{mode} connection: the instructions ask for spoken summaries in Simplified Technical English',
                  'Spoken summaries' in instructions and 'ASD-STE100' in instructions, instructions)
    wait = tools.get('speak') and tools['speak'].input_schema.get('properties', {}).get('wait', {})
    check('speak takes wait, a boolean that defaults to true', wait and wait.get('type') == 'boolean'
          and wait.get('default') is True, wait)
    async with Client(server(log, TTS_MCP_SUMMARIES='off')) as client:
        instructions = client.instructions or ''
    check('TTS_MCP_SUMMARIES=off: the instructions leave the spoken summaries out',
          instructions.startswith("Text-to-speech on the user's own computer") and 'Spoken summaries' not in instructions,
          instructions)


async def test_speak(log):
    async with Client(server(log, TTS_MCP_MAX_CHARS='300')) as client:
        for lang, text in (('English', EN), ('German', DE)):
            n = len(events(log))
            error, out = await call(client, 'speak', {'text': text})
            spoke = SPOKE.match(out)
            check(f'speak ({lang}) reports what it played', not error and spoke, out)
            ends = [e for e in events(log)[n:] if e['event'] == 'end']
            check(f'speak ({lang}): the player got all of it, 24 kHz',
                  spoke and len(ends) == 1 and ends[0]['rate'] == 24000
                  and abs(ends[0]['bytes'] / 2 / 24000 - float(spoke[1])) < 0.06, ends)
        error, out = await call(client, 'speak', {'text': '   '})
        check('speak refuses empty text', error and 'Nothing to say' in out, out)
        error, out = await call(client, 'speak', {'text': 'Far too long. ' * 30})
        check('speak refuses text over TTS_MCP_MAX_CHARS', error, out)


async def test_background(log):
    async with Client(server(log)) as client:
        n = len(events(log))
        t0 = time.monotonic()
        error, out = await call(client, 'speak', {'text': MEDIUM, 'wait': False})
        returned, returned_at = time.monotonic() - t0, time.time()
        check('speak with wait=false returns at once', not error and out == 'Speaking in the background.'
              and returned < 1, f'{out} (after {returned:.2f}s)')
        error, out = await call(client, 'speak', {'text': EN})  # waits: plays after the background speech
        spoke = SPOKE.match(out)
        playbacks = {}
        for e in events(log)[n:]:
            playbacks.setdefault(e['pid'], {})[e['event']] = e
        first, second = (sorted(playbacks.values(), key=lambda p: p['start']['t']) + [{}, {}])[:2]
        check('the background speech plays in full, after the call returned, and the next speech after it',
              not error and spoke and len(playbacks) == 2 and 'end' in first and 'end' in second
              and returned_at < first['start']['t'] and first['end']['t'] <= second['start']['t']
              and first['end']['bytes'] / 2 / 24000 > 2, f'{out} {events(log)[n:]}')

    started = []
    async with Client(server(log, speedup='1')) as client:  # the session ends while background speech plays
        n = len(events(log))
        await call(client, 'speak', {'text': MEDIUM, 'wait': False})
        started = await wait_for(lambda: [e for e in events(log)[n:] if e['event'] == 'start'], synthesis_time(6))
    pid = started[0]['pid'] if started else None
    stopped = pid and await wait_for(lambda: not running(pid), 5)
    check('background speech ends with its MCP session', stopped and not [e for e in events(log)[n:] if e['event'] == 'end'],
          events(log)[n:] or 'playback did not start in time')

    params = server(log)
    params.env['TTS_PLAYER'] = 'false'  # a player that fails at once
    async with Client(params) as client:
        await call(client, 'speak', {'text': EN, 'wait': False})
        await anyio.sleep(3 + 2 * RTF * 4)  # time to synthesize about 4 s of audio and fail; nothing reports it yet
        error, out = await call(client, 'speak', {'text': EN, 'wait': False})
    check('a failed background speech is reported by the next speak call',
          not error and out.startswith('Speaking in the background. (Earlier background speech failed:'), out)


async def test_announcements(log):
    a, b = 'ses_e2eAnnouncementA', 'ses_e2eAnnouncementB'  # as OpenCode sends them in _meta
    speakers = tts_speaker.Speakers(os.path.join(REPO, '.daemon'))

    async def say(client, session, text, wait=True):
        """(error, report, seconds played, announcement) - the report counts every second played"""
        n = len(events(log))
        error, out = await call(client, 'speak', {'text': text, 'wait': wait}, meta={'ai.opencode/sessionID': session})
        spoke = SPOKE.match(out)
        ends = [e for e in events(log)[n:] if e['event'] == 'end']  # another agent's may end first
        played = ends[-1]['bytes'] / 2 / 24000 if ends else None
        began = re.search(r'It began with "([^"]+)"', out)
        ok = not error and spoke and played is not None and abs(played - float(spoke[1])) < 0.06
        return ok, out, played or 0, began and began[1]

    try:
        for key in (a, b):
            speakers.forget(key)
        async with Client(server(log, TTS_MCP_ANNOUNCE='change')) as client:
            first = await say(client, a, EN)
            name_a = re.fullmatch(r'Hey, (\w+) here, working on Cosy Voice\.', first[3] or '')
            again = await say(client, a, EN)
            check('a new speaker is announced first: "Hey, <name> here, working on <project>.", '
                  "with a name that fits the voices' gender", first[0] and name_a and name_a[1] in name_pool(), first)
            check('the same speaker right after is not announced, and its speech is shorter by the announcement',
                  again[0] and again[3] is None and first[2] - again[2] > 1, f'{first} {again}')
            os.makedirs(speakers.chosen_dir, exist_ok=True)
            with open(os.path.join(speakers.chosen_dir, a), 'w') as f:
                f.write('Zoe')  # as /speech name Zoe does in OpenCode
            chosen = await say(client, a, EN)
            check('a name the user chose replaces the automatic one, and is announced at once',
                  chosen[0] and chosen[3] == 'Hey, Zoe here, working on Cosy Voice.' and chosen[2] - again[2] > 1, chosen)
            other = await say(client, b, DE)
            name_b = re.fullmatch(r'Hallo, hier ist (\w+), ich arbeite an Cosy Voice\.', other[3] or '')
            check('another session is announced with another name, in the language of its speech',
                  other[0] and name_b and name_a and name_b[1] not in (name_a[1], 'Zoe'), other)
            with speakers._state() as state:
                state['last']['at'] -= tts_speaker.ANNOUNCE_AFTER + 1
            later = await say(client, b, DE)
            check('after ten minutes of silence the same speaker is announced again',
                  later[0] and later[3] and name_b and name_b[1] in later[3], later)

        # another agent (another server) gets in between: the speech went out without the
        # announcement, so it is synthesized on its own in the playback turn
        async with Client(server(log, TTS_MCP_ANNOUNCE='change')) as one, Client(server(log, TTS_MCP_ANNOUNCE='change')) as two:
            await say(one, a, EN)  # a spoke last
            n = len(events(log))
            await call(two, 'speak', {'text': LONG, 'wait': False}, meta={'ai.opencode/sessionID': b})
            await wait_for(lambda: [e for e in events(log)[n:] if e['event'] == 'start'], synthesis_time(15))
            late = await say(one, a, EN)  # asked while b plays: not due yet - due once b has finished
        check('a speaker is announced even when another agent got in after its speech was sent',
              late[0] and late[3] == 'Hey, Zoe here, working on Cosy Voice.' and late[2] - again[2] > 1, late)

        async with Client(server(log, TTS_MCP_ANNOUNCE='always')) as client:
            twice = [await say(client, a, EN) for _ in range(2)]
        check('TTS_MCP_ANNOUNCE=always announces every speech', all(t[0] and t[3] for t in twice), twice)
    finally:
        for key in (a, b):
            speakers.forget(key)


async def test_introduction(log):
    """As opencode-plugin/ does at the first prompt of a session, and after a break."""
    key = 'ses_e2eIntroduction'
    speakers = tts_speaker.Speakers(os.path.join(REPO, '.daemon'))
    speakers.forget(key)
    try:
        n = len(events(log))
        params = server(log)
        proc = subprocess.run([SERVER, '--introduce', key, '--again', '--sample', DE], env=params.env, cwd=REPO,
                              capture_output=True, text=True, timeout=synthesis_time(4))
        lines = proc.stdout.splitlines() + ['', '']
        name = lines[0]
        ends = [e for e in events(log)[n:] if e['event'] == 'end']
        check("tts_mcp.py --introduce prints the session's name, then speaks it, in the sample's language",
              proc.returncode == 0 and name in name_pool() and len(ends) == 1 and ends[0]['bytes'] / 2 / 24000 > 1
              and lines[1].startswith(f'said "Hallo, hier ist wieder {name}, ich arbeite an Cosy Voice."'),
              f'{proc.returncode} {proc.stdout!r} {proc.stderr[-300:]!r} {ends}')
        async with Client(server(log, TTS_MCP_ANNOUNCE='change')) as client:
            error, out = await call(client, 'speak', {'text': EN}, meta={'ai.opencode/sessionID': key})
        check("the session's next speech does not repeat the introduction",
              not error and SPOKE.match(out) and 'It began with' not in out, out)
    finally:
        speakers.forget(key)


async def test_files(log):
    async with Client(server(log)) as client:
        error, out = await call(client, 'synthesize_to_file', {'text': EN})
        wrote = re.match(r'Wrote (/\S+\.wav) \((\d+\.\d)s, 24 kHz mono 16-bit PCM; synthesis took', out)
        ok = not error and wrote and os.path.dirname(wrote[1]) == os.path.join(REPO, 'output')
        if ok:
            seconds, fmt = wav_seconds(wrote[1])
            ok = fmt == (1, 2, 24000) and abs(seconds - float(wrote[2])) < 0.06
            os.remove(wrote[1])
        check('synthesize_to_file: by default a new 24 kHz mono 16-bit WAV in output/', ok, out)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'speech.wav')
            error, out = await call(client, 'synthesize_to_file', {'text': EN, 'path': path})
            check('synthesize_to_file writes to the given absolute path', not error and os.path.getsize(path) > 44, out)
            before = os.stat(path)
            error, out = await call(client, 'synthesize_to_file', {'text': DE, 'path': path})
            after = os.stat(path)
            check('synthesize_to_file never overwrites a file',
                  error and 'already exists' in out and (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), out)
            for why, bad, message in (('a relative path', 'speech2.wav', 'must be absolute'),
                                      ('a name not ending in .wav', os.path.join(d, 'speech.mp3'), 'must end in .wav'),
                                      ('a missing directory', os.path.join(d, 'missing', 'x.wav'), 'does not exist')):
                error, out = await call(client, 'synthesize_to_file', {'text': EN, 'path': bad})
                check(f'synthesize_to_file refuses {why}', error and message in out, out)
            seconds = {}
            for speed in (1.0, 1.5):
                path = os.path.join(d, f'speed_{speed}.wav')
                await call(client, 'synthesize_to_file', {'text': MEDIUM, 'path': path, 'speed': speed})
                seconds[speed] = wav_seconds(path)[0] if os.path.exists(path) else 0
            ratio = seconds[1.5] / seconds[1.0] if seconds[1.0] else 0
            check('speed 1.5 speaks faster', 0.5 < ratio < 0.85, f'duration ratio {ratio:.2f}')


async def test_turns(log):
    n = len(events(log))
    outcomes = []
    async with Client(server(log)) as a, Client(server(log)) as b:
        async def say(client, text):
            outcomes.append(await call(client, 'speak', {'text': text}))

        async with anyio.create_task_group() as tg:
            tg.start_soon(say, a, EN)
            tg.start_soon(say, b, DE)
    spans = {}
    for e in events(log)[n:]:
        spans.setdefault(e['pid'], {})[e['event']] = e['t']
    times = sorted((s.get('start', 0), s.get('end', 0)) for s in spans.values())  # per playback
    check('two agents speaking at once take turns',
          len(outcomes) == 2 and not any(error for error, _ in outcomes) and len(times) == 2
          and all(end for _, end in times) and times[0][1] <= times[1][0], f'{outcomes} {times}')


async def test_interruptions(log):
    # real-time playback of a few seconds: time enough to interrupt it once it has started
    async with Client(server(log, speedup='1')) as client:
        n = len(events(log))
        async with anyio.create_task_group() as tg:
            tg.start_soon(call, client, 'speak', {'text': MEDIUM})
            started = await wait_for(lambda: [e for e in events(log)[n:] if e['event'] == 'start'], synthesis_time(6))
            await anyio.sleep(0.5)
            tg.cancel_scope.cancel()
        pid = started[0]['pid'] if started else None
        stopped = pid and await wait_for(lambda: not running(pid), 3)
        ended = [e for e in events(log)[n:] if e['event'] == 'end']
        check('cancelling a speak call stops its playback at once', stopped and not ended,
              events(log)[n:] or 'playback did not start in time')
        t0 = time.monotonic()
        error, out = await call(client, 'speak', {'text': EN})
        check('after a cancelled call, the next one plays normally', not error and SPOKE.match(out), out)
        print(f'      (took {time.monotonic() - t0:.1f}s)')

    async with Client(server(log)) as client:  # cancelled before any audio, while being synthesized
        n = len(events(log))
        async with anyio.create_task_group() as tg:
            tg.start_soon(call, client, 'speak', {'text': LONG})
            was_busy = await wait_for(busy, 30)
            await anyio.sleep(1)
            tg.cancel_scope.cancel()
        t0 = time.monotonic()
        idle = await wait_for(lambda: busy() is False, 5 + 3 * RTF)
        took = time.monotonic() - t0
        await anyio.sleep(1)
        players = {e['pid'] for e in events(log)[n:] if e['event'] == 'start'}
        check('a call cancelled during synthesis stops the daemon too, and nothing plays on',
              was_busy and idle and not any(map(running, players)) and not [e for e in events(log)[n:] if e['event'] == 'end'],
              f'daemon busy at the cancel: {was_busy}, idle again after {took:.1f}s: {idle}, players: {events(log)[n:]}')
        print(f'      (daemon idle {took:.1f}s after the cancel)')

    n = len(events(log))
    started = []
    try:
        async with Client(server(log, speedup='1')) as client, anyio.create_task_group() as tg:
            tg.start_soon(call, client, 'speak', {'text': MEDIUM})
            started = await wait_for(lambda: [e for e in events(log)[n:] if e['event'] == 'start'], synthesis_time(6))
            if started:
                os.kill(started[0]['ppid'], signal.SIGKILL)  # the MCP server dies without cleaning up
            await anyio.sleep(1)
            tg.cancel_scope.cancel()
    except Exception:  # noqa: BLE001 - the session broke, as intended
        pass
    pid = started[0]['pid'] if started else None
    stopped = pid and await wait_for(lambda: not running(pid), 3)
    check('a killed MCP server takes its playback with it',
          stopped and any(e['event'] == 'terminated' for e in events(log)[n:]), events(log)[n:] or 'playback did not start in time')


def test_client_gone():
    """A client that is killed cannot cancel: the daemon has to notice its closed connection."""
    for path in ('/tts', '/tts/stream'):
        conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=600)
        conn.request('POST', path, body=json.dumps({'text': LONG}).encode(), headers={'Content-Type': 'application/json'})
        was_busy = wait_sync(busy, 30)
        time.sleep(1)
        conn.close()  # gone without reading the answer, like a killed process
        t0 = time.monotonic()
        idle = wait_sync(lambda: busy() is False, 5 + 3 * RTF)
        check(f'{path} stops when its client goes away', was_busy and idle,
              f'busy: {was_busy}, idle again after {time.monotonic() - t0:.1f}s: {idle}')


async def test_autostart(log):
    subprocess.run([DAEMON_SH, 'stop'], stdout=subprocess.DEVNULL, check=True)
    async with Client(server(log, TTS_MCP_AUTOSTART='off')) as client:
        error, out = await call(client, 'speak', {'text': EN})
    check('TTS_MCP_AUTOSTART=off: a stopped daemon is reported, not started',
          error and 'TTS_MCP_AUTOSTART=off' in out and tts_client.health() is None, out)

    progress = []

    async def on_progress(done, total, message):
        progress.append(message)

    t0 = time.monotonic()
    async with Client(server(log)) as client:
        error, out = await call(client, 'speak', {'text': EN}, progress_callback=on_progress)
    check('the first call starts a stopped daemon and then speaks', not error and 'was not running' in out, out)
    check('progress is reported while the model loads', progress and 'Loading the TTS model' in progress[-1], progress[-3:])
    print(f'      (cold start and speech took {time.monotonic() - t0:.0f}s)')

    subprocess.run([DAEMON_SH, 'stop'], stdout=subprocess.DEVNULL, check=True)
    async with Client(server(log, TTS_MCP_AUTOSTART='eager')):
        up = await wait_for(lambda: (tts_client.health() or {}).get('status') == 'ok', 300)
    check('TTS_MCP_AUTOSTART=eager starts the daemon without a tool call', up)


async def main():
    global RTF
    cold = '--cold' in sys.argv[1:]
    if not cold and (tts_client.health() or {}).get('status') != 'ok':
        print('The TTS daemon is not running: ./tts_daemon.sh start (or run with --cold)', file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, 'player.log')
        if cold:
            await test_autostart(log)
        RTF = (tts_client.health() or {}).get('rtf') or 1.0
        print(f'(daemon speed: RTF {RTF})')
        await test_daemon_and_tools(log)
        await test_speak(log)
        await test_background(log)
        await test_announcements(log)
        await test_introduction(log)
        await test_files(log)
        await test_turns(log)
        await test_interruptions(log)
        test_client_gone()
    failed = [name for name, ok in results if not ok]
    print(f'\n{len(results) - len(failed)}/{len(results)} checks passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(anyio.run(main))
