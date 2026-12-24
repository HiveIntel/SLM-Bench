#!/usr/bin/env bash
# node control: scripts/node.sh start|stop|restart|status
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PID="$ROOT/logs/node.pid"; LOG="$ROOT/logs/node.log"; PORT="${SLMBENCH_PORT:-8800}"
stop() {
  if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then
    p=$(cat "$PID"); pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; sleep 1; kill -9 "$p" 2>/dev/null; rm -f "$PID"; echo "stopped $p"
  else
    echo "not running"
    rm -f "$PID"
  fi
}
start() {
  mkdir -p "$ROOT/logs"
  for p in "$PORT" "${LLAMA_PORT:-8081}"; do
    if ss -ltnH "sport = :$p" 2>/dev/null | grep -q .; then
      echo "port $p is in use by another program: set SLMBENCH_PORT / LLAMA_PORT, or stop it yourself"; return 1
    fi
  done
  # binaries copied from another device of the same JetPack carry its RUNPATH; find their libraries here
  export LD_LIBRARY_PATH="$ROOT/third_party/llama.cpp/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  PY="$ROOT/.venv/bin/python"; [ -x "$PY" ] || PY=python3   # devices without python3-venv use user site-packages
  # setsid + </dev/null: fully detach, so a remote `ssh host node.sh start` returns
  cd "$ROOT" || return 1
  setsid nohup "$PY" -m slmbench.node > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PID"
  for i in $(seq 1 80); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { echo "started $(cat "$PID")"; return 0; }; sleep 0.5; done
  echo "failed to start; tail of $LOG:"; tail -20 "$LOG"; return 1
}
# shared boards run the node in a container (scripts/deploy_node_docker.sh writes docker-node.env: NAME, IMAGE, RUN_ARGS)
if [ -f "$ROOT/docker-node.env" ]; then
  . "$ROOT/docker-node.env"
  stop() { docker rm -f "$NAME" >/dev/null 2>&1 && echo "stopped $NAME" || echo "not running"; }
  start() {
    mkdir -p "$ROOT/logs"
    docker run -d --name "$NAME" $RUN_ARGS "$IMAGE" >/dev/null || return 1
    for i in $(seq 1 80); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { echo "started $NAME"; return 0; }; sleep 0.5; done
    echo "failed to start; tail of docker logs $NAME:"; docker logs --tail 20 "$NAME" 2>&1; return 1
  }
fi
case "${1:-status}" in
  start) start ;; stop) stop ;; restart) stop; start ;;
  status) curl -s "http://127.0.0.1:$PORT/health" || echo "not running" ;;
esac
