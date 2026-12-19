#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.elan/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
if [[ -x scratch/.venv/bin/python3 ]]; then
    export PATH="$PWD/scratch/.venv/bin:$PATH"
fi
export ELAN_TOOLCHAIN="$(cat lean-toolchain)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "Python 3.11+ required")'
exec python3 scratch/ptx_gemm_runner.py
