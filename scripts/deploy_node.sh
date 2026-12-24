#!/usr/bin/env bash
# Deploy a node to an edge device and open an SSH tunnel to it.
#
#   scripts/deploy_node.sh <user@host> <jetson|pi> <local_port> [model.gguf]
#
# - copies slmbench/ and scripts/ to ~/slm-bench on the device
# - creates ~/slm-bench/.venv with the node's runtime deps (no torch)
# - builds llama.cpp there: CUDA on Jetson, CPU with native flags on Pi
# - copies the model, starts the node bound to 127.0.0.1:8800 on the device
# - forwards localhost:<local_port> on the Spark to it over SSH
#
# The node is never exposed on the LAN: /load can start llama-server with
# arbitrary arguments. Needs key-based SSH. Does not use sudo; if system
# packages are missing it stops and prints what to install.
set -euo pipefail
HOST=${1:?user@host}; KIND=${2:?jetson|pi}; LPORT=${3:?local port, e.g. 8801}
MODEL=${4:-models/Llama-3.2-1B-Instruct-Q4_K_M.gguf}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=8"
R='~/slm-bench'

echo "== preflight on $HOST"
$SSH "$HOST" 'missing=""; for c in python3 git gcc g++ make rsync; do command -v $c >/dev/null || missing="$missing $c"; done
command -v cmake >/dev/null || [ -x ~/.local/bin/cmake ] || python3 -m pip --version >/dev/null 2>&1 || missing="$missing cmake-or-pip"
python3 -c "import venv, ensurepip" 2>/dev/null || python3 -m pip --version >/dev/null 2>&1 || missing="$missing python3-venv-or-pip"
if [ -n "$missing" ]; then echo "MISSING:$missing"; exit 3; fi; echo ok'

echo "== sync code"
$SSH "$HOST" "mkdir -p $R/models $R/logs $R/third_party"
rsync -az --delete --exclude __pycache__ "$ROOT/slmbench/" "$HOST:slm-bench/slmbench/"
rsync -az --exclude __pycache__ "$ROOT/scripts/" "$HOST:slm-bench/scripts/"
rsync -az --progress "$ROOT/$MODEL" "$HOST:slm-bench/models/"

echo "== python env"
DEPS="fastapi 'uvicorn[standard]' httpx psutil pydantic"
$SSH "$HOST" "cd $R && if python3 -c 'import venv, ensurepip' 2>/dev/null; then
    [ -x .venv/bin/python ] || python3 -m venv .venv; .venv/bin/pip install -q --upgrade pip; .venv/bin/pip install -q $DEPS
  else
    echo '   no python3-venv: installing into user site-packages'; python3 -m pip install -q --user $DEPS
  fi
  command -v cmake >/dev/null || [ -x ~/.local/bin/cmake ] || { echo '   no cmake: installing from PyPI into ~/.local'; python3 -m pip install -q --user cmake; }"

echo "== llama.cpp ($KIND)"
if [ "$KIND" = jetson ]; then
  # CMake's "native" needs 3.24+; JetPack 6 ships 3.22. Map the board instead.
  BOARD=$($SSH "$HOST" "tr -d '\\0' < /proc/device-tree/model")
  case "$BOARD" in *Orin*) ARCH=87 ;; *Xavier*) ARCH=72 ;; *TX2*) ARCH=62 ;; *Nano*) ARCH=53 ;; *) echo "unknown Jetson board: $BOARD"; exit 4 ;; esac
  echo "   board: $BOARD -> sm_$ARCH"
  FLAGS="-DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=$ARCH"
else
  FLAGS="-DGGML_NATIVE=ON"
fi
$SSH "$HOST" "export PATH=\$HOME/.local/bin:\$PATH; cd $R/third_party && { [ -d llama.cpp ] || { git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp.git && git -C llama.cpp checkout -q $(cat "$ROOT/campaign/llama_cpp_commit.txt"); }; } && cd llama.cpp \
  && [ -x build/bin/llama-server ] || { cmake -B build $FLAGS -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF >/dev/null \
  && cmake --build build -j \$(nproc) --target llama-server llama-bench 2>&1 | tail -2; }"

echo "== start node"
PB=$([ "$KIND" = jetson ] && echo jetson || echo pi)
$SSH "$HOST" "cd $R && SLMBENCH_POWER_BACKEND=$PB SLMBENCH_DEVICE_ID=\$(hostname) scripts/node.sh restart"

echo "== tunnel localhost:$LPORT -> $HOST:127.0.0.1:8800"
pkill -f "^ssh .*-L $LPORT:127.0.0.1:8800" || true   # anchored: never matches a shell whose command line mentions it
ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -fN -L "$LPORT:127.0.0.1:8800" "$HOST"
curl -sf "http://127.0.0.1:$LPORT/health" && echo
