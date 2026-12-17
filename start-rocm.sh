#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
fail() { printf 'RoadLab · %s\n请参阅 docs/Ubuntu-ROCm.md\n' "$1" >&2; exit 1; }

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  printf '%s\n' 'bash start-rocm.sh                    安装或复用环境、自检、打开控制台' \
    'bash start-rocm.sh --check-only       只准备环境并自检' \
    'bash start-rocm.sh train [参数...]    自检后执行 python -m drive train [参数...]'
  exit 0
fi
[[ "$(uname -sm)" == 'Linux x86_64' ]] || fail '需要原生 Ubuntu 24.04 x86-64。'
[[ $EUID != 0 ]] || fail '请以普通用户运行，勿用 sudo 启动训练或 Unreal。'
[[ -f /etc/os-release ]] || fail '无法识别操作系统。'
. /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 ]] || fail '此启动器配套 Ubuntu 24.04 与系统 Python 3.12。'
[[ -x /usr/bin/python3.12 ]] || fail '请先安装 python3.12 和 python3.12-venv。'
[[ -c /dev/kfd ]] || fail '缺少 /dev/kfd，请先安装 AMD 图形驱动和 ROCm 并重启。'
[[ -r /dev/kfd && -w /dev/kfd ]] || fail '无权访问 /dev/kfd，请检查 render、video 用户组并重新登录。'
render_ok=0
for dev in /dev/dri/renderD*; do
  if [[ -c "$dev" && -r "$dev" && -w "$dev" ]]; then render_ok=1; break; fi
done
[[ "$render_ok" == 1 ]] || fail '未找到可读写的 /dev/dri/renderD*，请检查驱动与用户组。'

export PYTHONUTF8=1 ROADLAB_DEVICE=rocm PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
venv=.venv-rocm
py="$venv/bin/python"
if [[ ! -x "$py" || ! -f "$venv/bin/pip" ]]; then
  /usr/bin/python3.12 -m venv "$venv" || fail '无法创建环境，请安装 python3.12-venv 并检查目录写权限。'
fi
"$py" -c 'import sys; assert sys.version_info[:2] == (3,12) and sys.prefix != sys.base_prefix' \
  || fail '请将不兼容的 .venv-rocm 移出项目，再重新运行。'
marker="$venv/roadlab-ready"
fingerprint=$(sha256sum requirements-rocm.txt requirements-common.txt | sha256sum)
if [[ ! -f "$marker" || "$(cat "$marker")" != "$fingerprint" ]]; then
  echo '首次准备 ROCm 环境。AMD 的两个 wheel 共约 1.94 GB。'
  "$py" -m pip install --upgrade --timeout 120 pip wheel setuptools
  "$py" -m pip install --timeout 600 --retries 5 -r requirements-rocm.txt
fi
"$py" -m pip check
"$py" -c 'import torch, triton, stable_baselines3, gymnasium, msgpack, tensorboard, PIL
from importlib.metadata import version
if not version("torch").startswith("2.9.1+rocm7.2.1") or not version("triton").startswith("3.5.1+rocm7.2.1"):
    raise SystemExit("环境版本不匹配，请在 .venv-rocm 中重新安装 requirements-rocm.txt")'
"$py" -m drive doctor --device rocm
printf '%s\n' "$fingerprint" > "$marker"
if [[ "${1:-}" == --check-only ]]; then
  exec "$py" -B -m unittest discover -s tests -p test_policy.py -v
fi
if [[ $# == 0 ]]; then set -- panel; fi
exec "$py" -m drive "$@"
