#!/usr/bin/env bash
# One GPU per invocation. Use one visibility filter for the selected backend.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:-reuse}
suite=${2:-main}
backend=${3:-cuda}
usage() {
  echo 'bash results/reuse16/benchmark.sh [reuse|reuse-memory] [main|replica] [cuda|rocm]' >&2
  echo 'bash results/reuse16/benchmark.sh [vs-direct16|vs-tile] main [cuda|rocm]' >&2
  echo 'bash results/reuse16/benchmark.sh [vs-direct16|vs-tile] repeat [cuda|rocm] MAIN_DIR' >&2
  exit 2
}
[[ $backend =~ ^(cuda|rocm)$ ]] || usage
if [[ $suite == repeat ]]; then
  [[ $# == 4 && -d $4 && -s $4/main_profile.json && ! -e $4/repeat.log ]] || usage
  out=$4
  log=repeat.log
else
  [[ $# -le 3 && $suite =~ ^(main|replica)$ ]] || usage
  log=run.log
fi
case "$stage" in
  reuse|reuse-memory)
    [[ $suite != repeat ]] || usage
    flags=(--suite "$suite" --memory)
    if [[ $stage == reuse-memory ]]; then flags=(--suite "$suite" --memory-only); fi
    ;;
  vs-direct16|vs-tile)
    [[ $suite != replica ]] || usage
    control=direct
    seed=16201
    if [[ $stage == vs-tile ]]; then control=tile; seed=16301; fi
    flags=("--compare-$control")
    if [[ $suite == repeat ]]; then
      python - "$out" "$control" <<'PY'
import json
import os
import sys
from pathlib import Path

report = json.loads((Path(sys.argv[1]) / "main_profile.json").read_text(encoding="utf-8"))
if not (report["revision"] == 16 and report["native"] == sys.argv[2] and report["complete"]):
    raise SystemExit("Expected a completed first run for the same comparison.")
if report["card"] == os.getenv("CARD"):
    raise SystemExit("Use a different GPU from the first run.")
PY
      flags+=(--jobs "$control,48,12,$((seed+20)),repeat48" "$control,24,12,$((seed+10)),repeat24"
              "$control,1,12,$seed,repeat1" "$control,8,-2,0,repeatprofile")
    fi
    ;;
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
if [[ $suite != repeat ]]; then
  mkdir -p runs
  out=$(mktemp -d "runs/${stage}_${suite}_XXXXXXXX")
fi
echo "Saving reports to $out"
if [[ $backend == rocm ]]; then
  # bench16's inline visible field only describes CUDA_VISIBLE_DEVICES.
  # Record all applied filters independently, without publishing device IDs.
  {
    printf 'CARD=%s\n' "$CARD"
    for key in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES; do
      if [[ -n ${!key:-} ]]; then
        hash=$(printf '%s' "${!key}" | sha256sum)
        printf '%s_SHA256=%s\n' "$key" "${hash%% *}"
      fi
    done
  } > "$out/${log%.log}_rocm.txt"
fi
python -m amd_optimizer.bench16 --model "$QWEN7" --backend "$backend" --out "$out" \
  "${flags[@]}" 2>&1 | tee "$out/$log"
