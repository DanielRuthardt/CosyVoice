#!/usr/bin/env python3
"""Silent stand-in for pw-play in tests: reads raw 16-bit mono PCM from stdin, paced like
playback ($FAKE_PLAYER_SPEEDUP times faster than real time, default 4), and appends JSON lines
to $FAKE_PLAYER_LOG: "start", then "end" with the byte count, or "terminated" on SIGTERM.

    TTS_PLAYER="python tests/fake_player.py {rate}" FAKE_PLAYER_LOG=/tmp/player.log ...
"""
import json
import os
import signal
import sys
import time

rate = int(sys.argv[1])
speedup = float(os.environ.get('FAKE_PLAYER_SPEEDUP', '4'))
total = 0


def log(event):
    with open(os.environ['FAKE_PLAYER_LOG'], 'a') as f:
        f.write(json.dumps({'event': event, 'pid': os.getpid(), 'ppid': os.getppid(), 'rate': rate,
                            'bytes': total, 't': time.time()}) + '\n')


def terminated(signum, frame):
    log('terminated')
    sys.exit(128 + signum)


signal.signal(signal.SIGTERM, terminated)
log('start')
t0 = time.monotonic()
while True:
    chunk = os.read(0, 65536)
    if not chunk:
        break
    total += len(chunk)
    ahead = total / 2 / rate / speedup - (time.monotonic() - t0)  # "played" so far vs elapsed
    if ahead > 0:
        time.sleep(ahead)
log('end')
