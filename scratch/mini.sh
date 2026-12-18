#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.elan/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
if [[ -x scratch/.venv/bin/python3 ]]; then
    export PATH="$PWD/scratch/.venv/bin:$PATH"
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# proof_syntax 会在临时目录调用 Lean，显式传给该子进程。绝不更改 elan 默认值。
export ELAN_TOOLCHAIN="$(<lean-toolchain)"
export LARK_LEAN="$(command -v lean || true)"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "需要 Python 3.11 或更高版本")'
exec python3 scratch/runner.py "$@"
