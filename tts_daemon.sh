#!/bin/sh
# Manage the CosyVoice TTS daemon (keep-warm model server shared by speak.py and tts_mcp.py).
#   start [--no-wait]   launch it unless already running, then wait until the model is loaded
#   stop | status | restart | logs
cd "$(dirname "$0")" || exit 1

PIDFILE=.daemon/tts_daemon.pid
LOGFILE=.daemon/tts_daemon.log
LOCKFILE=.daemon/start.lock
PORT="${TTS_PORT:-50777}"
VENV="${TTS_VENV:-.venv}"  # the venv local_setup.sh built (VENV=... there)
URL="http://127.0.0.1:$PORT/health"

# is_daemon PID: alive and really tts_daemon.py - after a reboot a stale pid file can name an
# unrelated process, which must neither block a start nor be killed by stop
is_daemon() { kill -0 "$1" 2>/dev/null && tr '\0' ' ' <"/proc/$1/cmdline" 2>/dev/null | grep -q 'tts_daemon\.py'; }
running() { [ -f "$PIDFILE" ] && is_daemon "$(cat "$PIDFILE")"; }
healthy() { curl -sf "$URL" 2>/dev/null | grep -q '"status": *"ok"'; }

case "$1" in
  start)
    mkdir -p .daemon
    # One starter at a time (terminal, several MCP servers): otherwise two of them can both see
    # "not running" and load the model twice.
    exec 9>"$LOCKFILE"
    flock 9
    if running; then
      echo "daemon already running (pid $(cat "$PIDFILE"))"
    else
      # setsid: own session, so the daemon outlives the shell or agent that started it.
      # stdin from /dev/null, and 9>&- so it does not inherit (and keep holding) the start lock.
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TTS_PORT="$PORT" \
        setsid "$VENV/bin/python" tts_daemon.py </dev/null >>"$LOGFILE" 2>&1 9>&- &
      pid=$!
      echo "$pid" > "$PIDFILE"
      # hold the lock until the child runs tts_daemon.py, so the next starter recognises it
      i=0
      while [ "$i" -lt 50 ] && kill -0 "$pid" 2>/dev/null && ! is_daemon "$pid"; do
        sleep 0.1
        i=$((i + 1))
      done
      echo "started (pid $pid), log: $LOGFILE"
    fi
    exec 9>&-
    [ "$2" = "--no-wait" ] && exit 0
    echo "waiting for the model to load..."
    i=0
    while [ "$i" -lt 90 ]; do
      if healthy; then
        echo "daemon ready!"
        exit 0
      fi
      if ! running; then
        echo "daemon exited during startup - last log lines:"
        tail -n 20 "$LOGFILE"
        exit 1
      fi
      sleep 2
      i=$((i + 1))
    done
    echo "daemon not healthy after 3 minutes - check $LOGFILE"
    exit 1
    ;;
  stop)
    if running; then
      pid=$(cat "$PIDFILE")
      kill "$pid"
      # wait until it is gone: frees the VRAM and the port, so restart cannot race it
      i=0
      while [ "$i" -lt 60 ] && kill -0 "$pid" 2>/dev/null; do
        sleep 0.5
        i=$((i + 1))
      done
      if kill -0 "$pid" 2>/dev/null; then
        echo "daemon (pid $pid) still running 30s after SIGTERM"
        exit 1
      fi
      rm -f "$PIDFILE"
      echo "stopped"
    else
      rm -f "$PIDFILE"
      echo "not running"
    fi
    ;;
  status)
    if running; then
      echo "process alive (pid $(cat "$PIDFILE"))"
      curl -sf "$URL" 2>/dev/null && echo || echo "(model still loading or unreachable)"
    else
      echo "not running"
    fi
    ;;
  restart)
    "$0" stop && "$0" start
    ;;
  logs)
    tail -n 50 -f "$LOGFILE"
    ;;
  *)
    echo "usage: $0 {start [--no-wait]|stop|status|restart|logs}"
    exit 1
    ;;
esac
