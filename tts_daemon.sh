#!/bin/sh
# Manage the CosyVoice TTS daemon (keep-warm model server used by speak.py).
cd "$(dirname "$0")" || exit 1

PIDFILE=.daemon/tts_daemon.pid
LOGFILE=.daemon/tts_daemon.log
PORT="${TTS_PORT:-50777}"
URL="http://127.0.0.1:$PORT/health"

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "$1" in
  start)
    if running; then
      echo "daemon already running (pid $(cat "$PIDFILE"))"
      exit 0
    fi
    mkdir -p .daemon
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TTS_PORT="$PORT" \
      nohup .venv/bin/python tts_daemon.py >>"$LOGFILE" 2>&1 &
    echo $! > "$PIDFILE"
    echo "started (pid $(cat "$PIDFILE")), log: $LOGFILE - waiting for model to load..."
    i=0
    while [ "$i" -lt 90 ]; do
      if curl -sf "$URL" 2>/dev/null | grep -q '"status": *"ok"\|"status":"ok"'; then
        echo "daemon ready!"
        exit 0
      fi
      sleep 2
      i=$((i + 1))
    done
    echo "daemon not healthy after 3 minutes - check $LOGFILE"
    exit 1
    ;;
  stop)
    if running; then
      kill "$(cat "$PIDFILE")" && rm -f "$PIDFILE" && echo "stopped"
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
    "$0" stop
    sleep 1
    "$0" start
    ;;
  logs)
    tail -n 50 -f "$LOGFILE"
    ;;
  *)
    echo "usage: $0 {start|stop|status|restart|logs}"
    exit 1
    ;;
esac
