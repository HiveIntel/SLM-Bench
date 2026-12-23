#!/usr/bin/env bash
# Deploy a node in Docker to a shared Jetson-class board and open an SSH tunnel to it.
#
#   scripts/deploy_node_docker.sh <user@host> <local_port> [device_id]
#
# Nothing is installed on the host: llama.cpp (the Spark's commit, built for the board's GPU) and the node's
# Python deps live in the image slm-bench-node:<commit>, built on the board. ~/slm-bench on the host holds only
# code (slmbench/, scripts/, mounted read-only), models/ and logs/. The container uses host networking so the
# node stays on 127.0.0.1:8800, reachable only through the tunnel (/load can start llama-server with arbitrary
# arguments). It runs as the SSH user, so files it writes stay theirs. scripts/node.sh start|stop|restart
# drives the container once docker-node.env exists, which is how the campaign runner restarts it.
#
# Needs key-based SSH, Docker usable without sudo and the NVIDIA container runtime; stops and says what is
# missing otherwise. Also stops if ports 8800 or 8081 are taken on the board.
set -euo pipefail
HOST=${1:?user@host}; LPORT=${2:?local port, e.g. 8803}; DEV_ID=${3:-}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=8"
R='~/slm-bench'
COMMIT=$(git -C "$ROOT/third_party/llama.cpp" rev-parse --short=8 HEAD)
IMAGE="slm-bench-node:$COMMIT"

echo "== preflight on $HOST"
$SSH "$HOST" 'set -u; bad=""
command -v docker >/dev/null || bad="$bad no-docker"
docker info >/dev/null 2>&1 || bad="$bad docker-needs-sudo(add $USER to the docker group)"
docker info --format "{{json .Runtimes}}" 2>/dev/null | grep -q nvidia || bad="$bad no-nvidia-runtime"
for p in 8800 8081; do ss -ltnH "sport = :$p" | grep -q . && bad="$bad port-$p-in-use"; done
command -v rsync >/dev/null || bad="$bad no-rsync"
[ -f /etc/nv_tegra_release ] || bad="$bad not-a-jetson"
echo "board: $(tr -d "\0" < /proc/device-tree/model)"; head -1 /etc/nv_tegra_release
echo "mem: $(free -g | awk "/Mem:/{print \$2}") GB, disk free: $(df -BG --output=avail ~ | tail -1)"
if [ -n "$bad" ]; then echo "MISSING:$bad"; exit 3; fi'

L4T=$($SSH "$HOST" "head -1 /etc/nv_tegra_release" | sed -E 's/# R([0-9]+).*REVISION: ([0-9]+).*/\1.\2/')
# JetPack 7 (L4T 38 on, Jetson Thor) runs the standard arm64 CUDA images: take the one matching the driver's CUDA
CUDA=$($SSH "$HOST" "nvidia-smi 2>/dev/null" | sed -nE 's/.*CUDA Version: ([0-9]+\.[0-9]+).*/\1/p' | head -1)
case "$L4T" in 36.*) BASE=nvcr.io/nvidia/l4t-jetpack:r36.4.0 ;; 35.*) BASE=nvcr.io/nvidia/l4t-jetpack:r35.4.1 ;;
  38.*|39.*) case "$CUDA" in 13.0) BASE=nvcr.io/nvidia/cuda:13.0.3-devel-ubuntu24.04 ;; 13.1) BASE=nvcr.io/nvidia/cuda:13.1.2-devel-ubuntu24.04 ;;
               13.2) BASE=nvcr.io/nvidia/cuda:13.2.1-devel-ubuntu24.04 ;; *) echo "no CUDA image for L4T $L4T, CUDA '$CUDA'"; exit 4 ;; esac ;;
  *) echo "unsupported L4T $L4T"; exit 4 ;; esac
BOARD=$($SSH "$HOST" "tr -d '\\0' < /proc/device-tree/model")
case "$BOARD" in *Thor*) ARCH=110 ;; *Orin*) ARCH=87 ;; *Xavier*) ARCH=72 ;; *) echo "unknown board: $BOARD"; exit 4 ;; esac
echo "   L4T $L4T -> $BASE, sm_$ARCH"

echo "== sync code and llama.cpp source ($COMMIT)"
$SSH "$HOST" "mkdir -p $R/models $R/logs $R/docker-build"
rsync -az --delete --exclude __pycache__ "$ROOT/slmbench/" "$HOST:slm-bench/slmbench/"
rsync -az --exclude __pycache__ "$ROOT/scripts/" "$HOST:slm-bench/scripts/"
rsync -az --delete --exclude build --exclude .git "$ROOT/third_party/llama.cpp/" "$HOST:slm-bench/docker-build/llama.cpp/"
rsync -az "$ROOT/docker/edge-node/Dockerfile" "$HOST:slm-bench/docker-build/"

echo "== build $IMAGE on the board (log: ~/slm-bench/logs/docker-build.log)"
if ! $SSH "$HOST" "docker image inspect $IMAGE >/dev/null 2>&1"; then
  # detached: a long CUDA build must not depend on this SSH session staying up
  # a board's daemon.json may name a DNS server unreachable here, and build steps can't
  # change resolv.conf: resolve what apt and pip fetch on the host and pin it in the build's /etc/hosts
  ADDH=$($SSH "$HOST" 'for h in ports.ubuntu.com pypi.org files.pythonhosted.org; do
    ip=$(getent ahostsv4 $h | awk "NR==1{print \$1}"); [ -n "$ip" ] && printf -- "--add-host %s:%s " $h $ip; done')
  echo "   $ADDH"
  $SSH "$HOST" "cd $R/docker-build && setsid nohup docker build --network host $ADDH --build-arg BASE=$BASE --build-arg CUDA_ARCH=$ARCH \
    -t $IMAGE . > $R/logs/docker-build.log 2>&1 < /dev/null & echo \$! > $R/logs/docker-build.pid"
  while $SSH "$HOST" "kill -0 \$(cat $R/logs/docker-build.pid) 2>/dev/null"; do sleep 60; $SSH "$HOST" "tail -1 $R/logs/docker-build.log" | cut -c1-150; done
  $SSH "$HOST" "docker image inspect $IMAGE >/dev/null 2>&1" || { $SSH "$HOST" "tail -30 $R/logs/docker-build.log"; exit 5; }
fi

echo "== start node"
$SSH "$HOST" "cd $R && H=\$HOME/slm-bench && G=\$(for g in video render; do getent group \$g | cut -d: -f3 | sed 's/^/--group-add /'; done | tr '\n' ' ') && cat > docker-node.env <<EOF
NAME=slm-bench-node-\$USER
IMAGE=$IMAGE
RUN_ARGS=\"--runtime nvidia --network host --user \$(id -u):\$(id -g) \$G -e HOME=/tmp -e SLMBENCH_POWER_BACKEND=jetson -e SLMBENCH_DEVICE_ID=${DEV_ID:-\$(hostname)} -v \$H/models:/work/models -v \$H/logs:/work/logs -v \$H/slmbench:/work/slmbench:ro\"
EOF
scripts/node.sh restart"

echo "== tunnel localhost:$LPORT -> $HOST:127.0.0.1:8800"
pkill -f "^ssh .*-L $LPORT:127.0.0.1:8800" || true   # anchored: never matches a shell whose command line mentions it
ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -fN -L "$LPORT:127.0.0.1:8800" "$HOST"
curl -sf "http://127.0.0.1:$LPORT/health" && echo
