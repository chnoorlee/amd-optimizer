#!/usr/bin/env bash
# Run one recorded suite in a fresh directory. Set QWEN7 to the local checkpoint.
set -euo pipefail
cd "$(dirname "$0")"
stage=${1:-packed}
if [[ $stage =~ ^(reuse|reuse-memory|vs-direct16|vs-tile)$ ]]; then
  exec bash results/reuse16/benchmark.sh "$@"
fi
suite=${2:-main}
backend=${3:-cuda}
if [[ $# -gt 3 || ! $stage =~ ^(packed|prefill|clean|fresh|single|fast|memory|direct|direct-memory|compare|mma|mma-memory|vs-direct|register|register-memory|vs-direct14|vs-mma|tile|tile-memory|vs-direct15|vs-register)$ || ! $suite =~ ^(main|replica|ablation)$ || ! $backend =~ ^(cuda|rocm)$ ]]; then
  echo 'Usage: bash benchmark.sh [packed|prefill|clean|fresh|single|fast|memory|direct|direct-memory|compare|mma|mma-memory|vs-direct|register|register-memory|vs-direct14|vs-mma|tile|tile-memory|vs-direct15|vs-register] [main|replica|ablation] [cuda|rocm]' >&2
  exit 2
fi
if [[ ! -f ${QWEN7:-}/config.json ]]; then
  echo 'Set QWEN7 to the absolute path of the local Qwen2.5-7B-Instruct folder.' >&2
  exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONUNBUFFERED=1
if [[ $stage =~ ^(tile|tile-memory|vs-direct15|vs-register)$ ]]; then
  if [[ $suite == ablation || ( $stage == vs-* && $suite != main ) ]]; then
    echo 'Use main or replica for tile, and main for comparisons.' >&2
    exit 2
  fi
  mkdir -p runs
  out=$(mktemp -d "runs/${stage}_${suite}_XXXXXXXX")
  echo "Saving reports to $out"
  case $stage in
    tile) flag=--memory ;;
    tile-memory) flag=--memory-only ;;
    vs-direct15) flag=--compare-direct ;;
    vs-register) flag=--compare-register ;;
  esac
  python -m amd_optimizer.bench15 --model "$QWEN7" --backend "$backend" --out "$out" \
    --suite "$suite" "$flag" 2>&1 | tee "$out/run.log"
  exit 0
fi
if [[ $stage =~ ^(register|register-memory|vs-direct14|vs-mma)$ ]]; then
  if [[ $suite == ablation || ( $stage == vs-* && $suite != main ) ]]; then
    echo 'Use main or replica for register, and main for comparisons.' >&2
    exit 2
  fi
  mkdir -p runs
  out=$(mktemp -d "runs/${stage}_${suite}_XXXXXXXX")
  echo "Saving reports to $out"
  flags=(--memory)
  if [[ $stage == register-memory ]]; then
    flags=(--memory-only)
  elif [[ $stage == vs-* ]]; then
    control=direct
    if [[ $stage == vs-mma ]]; then control=mma; fi
    flags=("--compare-$control" --jobs "$control,1,12,12001,inc1" "$control,24,12,12011,inc24"
           "$control,48,12,12021,inc48" "$control,8,-2,0,profile")
  fi
  python -m amd_optimizer.bench14 --model "$QWEN7" --backend "$backend" --out "$out" \
    --suite "$suite" "${flags[@]}" 2>&1 | tee "$out/run.log"
  exit 0
fi
if [[ $stage =~ ^(mma|mma-memory|vs-direct)$ ]]; then
  if [[ $suite == ablation || ( $stage == vs-direct && $suite != main ) ]]; then
    echo 'Use main or replica for mma, and main for vs-direct.' >&2
    exit 2
  fi
  mkdir -p runs
  out=$(mktemp -d "runs/${stage}_${suite}_XXXXXXXX")
  echo "Saving reports to $out"
  flags=(--memory)
  if [[ $stage == mma-memory ]]; then
    flags=(--memory-only)
  elif [[ $stage == vs-direct ]]; then
    flags=(--compare-direct --jobs direct,1,12,12001,inc1 direct,24,12,12011,inc24
           direct,48,12,12021,inc48 direct,8,-2,0,profile)
  fi
  python -m amd_optimizer.bench13 --model "$QWEN7" --backend "$backend" --out "$out" \
    --suite "$suite" "${flags[@]}" 2>&1 | tee "$out/run.log"
  exit 0
fi
if [[ $stage =~ ^(direct|direct-memory|compare)$ ]]; then
  if [[ $suite == ablation || ( $stage == compare && $suite != main ) ]]; then
    echo 'Use main or replica for direct, and main for compare.' >&2
    exit 2
  fi
  mkdir -p runs
  out=$(mktemp -d "runs/${stage}_${suite}_XXXXXXXX")
  echo "Saving reports to $out"
  flags=(--memory)
  if [[ $stage == direct-memory ]]; then
    flags=(--memory-only)
  elif [[ $stage == compare ]]; then
    flags=(--compare-single --jobs single,1,12,12001,inc1 single,24,12,12011,inc24
           single,48,12,12021,inc48 single,8,-2,0,profile)
  fi
  python -m amd_optimizer.bench12 --model "$QWEN7" --backend "$backend" --out "$out" \
    --suite "$suite" "${flags[@]}" 2>&1 | tee "$out/run.log"
  exit 0
fi
if [[ $stage =~ ^(single|fast|memory)$ ]]; then
  if [[ $suite == ablation ]]; then
    echo 'Use main or replica for v11.' >&2
    exit 2
  fi
  mkdir -p runs
  out=$(mktemp -d "runs/${stage}_${suite}_XXXXXXXX")
  echo "Saving reports to $out"
  flags=(--mode "$stage" --memory)
  if [[ $stage == fast ]]; then
    flags+=(--native-down)
  elif [[ $stage == memory ]]; then
    # No second model. For a stock-checked comparison, use the single suite.
    flags=(--mode single --memory-only)
  fi
  python -m amd_optimizer.bench11 --model "$QWEN7" --backend "$backend" --out "$out" \
    --suite "$suite" "${flags[@]}" 2>&1 | tee "$out/run.log"
  exit 0
fi
module=amd_optimizer.packed_bench
if [[ $stage == prefill ]]; then
  module=amd_optimizer.qwen_bench9
fi
spec=$(python - "$stage" "$suite" <<'PY'
import json
import sys
from pathlib import Path

stage, suite = sys.argv[1:]
folder = "prefill" if stage == "prefill" else "packed"
jobs = json.loads((Path("results") / folder / "jobs.json").read_text())[suite]
if stage in ("clean", "fresh"):
    if suite == "ablation":
        raise SystemExit("clean and fresh require main or replica")
    control = "lean_dispatch," if stage == "clean" else "full,"
    jobs = " ".join(j for j in jobs.split() if j.startswith(control) and not j.endswith(",profile"))
print(jobs)
PY
)
read -r -a jobs <<< "$spec"
mkdir -p runs
out=$(mktemp -d "runs/${stage}_${suite}_XXXXXXXX")
echo "Saving reports to $out"
python -m "$module" --model "$QWEN7" --backend "$backend" --out "$out" \
  --prefix "$suite" --jobs "${jobs[@]}" 2>&1 | tee "$out/run.log"
