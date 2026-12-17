#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ "${1:-}" == "--rocm" ]]; then
  shift
  exec bash ./start-rocm.sh "$@"
fi
echo 'CPU 模式。使用 AMD ROCm 请运行 bash start-rocm.sh'
export ROADLAB_DEVICE=cpu
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then echo "Requires x86_64 Linux"; exit 1; fi
export UV_PYTHON_INSTALL_DIR="$PWD/.tools/python" UV_HTTP_TIMEOUT=600 PYTHONUTF8=1
if [[ ! -f .venv/roadlab-ready ]]; then
  mkdir -p .tools
  uv=.tools/uv-x86_64-unknown-linux-gnu/uv
  if [[ ! -x "$uv" ]]; then
    curl -fL --retry 3 -o .tools/uv.tar.gz https://github.com/astral-sh/uv/releases/download/0.8.22/uv-x86_64-unknown-linux-gnu.tar.gz
    echo "741ff1f5742c5a4a25d2f829e8395355e43f7a5ae2ebc6368e9ae2df0efb69cf  .tools/uv.tar.gz" | sha256sum -c -
    tar -xzf .tools/uv.tar.gz -C .tools
  fi
  if [[ ! -x .venv/bin/python ]]; then "$uv" venv --python 3.11 .venv; fi
  "$uv" pip install --python .venv/bin/python -r requirements.txt
  .venv/bin/python -m drive smoke --backend fast
  touch .venv/roadlab-ready
fi
exec .venv/bin/python -m drive panel
