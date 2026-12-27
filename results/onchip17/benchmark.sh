#!/usr/bin/env bash
# Separate directories keep the two GPU runs independent.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:-onchip}
suite=${2:-main}
backend=${3:-cuda}
usage() {
  echo 'bash results/onchip17/benchmark.sh [onchip|onchip-memory|vs-direct17|vs-reuse] [main|replica] [cuda|rocm]' >&2
  exit 2
}
[[ $# -le 3 && $suite =~ ^(main|replica)$ && $backend =~ ^(cuda|rocm)$ ]] || usage
case "$stage" in
  onchip) flag=--memory ;;
  onchip-memory) flag=--memory-only ;;
  vs-direct17) flag=--compare-direct ;;
  vs-reuse) flag=--compare-reuse ;;
  *) usage ;;
esac
visible=${CUDA_VISIBLE_DEVICES:-}
if [[ $backend == rocm ]]; then
  visible=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-$visible}}
fi
if [[ ! -f ${QWEN7:-}/config.json || ! ${CARD:-} =~ ^[0-9]+$ || -z $visible || $visible == *,* ]]; then
  echo 'Set QWEN7, CARD and one visible GPU (CUDA_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES on ROCm).' >&2
  exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONUNBUFFERED=1
mkdir -p runs
out=$(mktemp -d "runs/${stage}_${suite}_XXXXXXXX")
echo "Saving reports to $out"
python -m amd_optimizer.bench17 --model "$QWEN7" --backend "$backend" --out "$out" \
  --suite "$suite" "$flag" 2>&1 | tee "$out/run.log"
