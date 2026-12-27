#!/usr/bin/env bash
# QWEN7=/path/to/checkpoint bash results/reuse16/resume.sh 0 1
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONUNBUFFERED=1
exec python -S results/reuse16/resume.py "$@"
