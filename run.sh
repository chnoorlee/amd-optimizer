#!/usr/bin/env bash
# Use the current Linux Python environment. Never install or swap GPU packages.
set -euo pipefail
cd "$(dirname "$0")"
backend=${1:-rocm}
mode=${2:-suite}
if [[ $# -gt 2 || ! $backend =~ ^(rocm|cuda)$ || ! $mode =~ ^(direct|graph|suite|suite-graph|smoke|demo|qwen|replay|eager|chat)$ ]]; then
  echo 'Usage: bash run.sh [rocm|cuda] [suite|suite-graph|direct|graph|smoke|demo|qwen|replay|eager|chat]' >&2
  exit 2
fi
if [[ ( $mode == qwen || $mode == replay || $mode == eager || $mode == chat ) && ! -d ${MODEL_DIR:-} ]]; then
  echo 'Set MODEL_DIR to your local Qwen2.5 safetensors directory.' >&2
  exit 2
fi
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-1}
mkdir -p runs
out=$(mktemp -d "runs/${backend}_${mode}_XXXXXXXX")
exec > >(tee "$out/run.log") 2>&1
echo "Run folder: $out"
python -m amd_optimizer.doctor --backend "$backend"
AMD_OPTIMIZER_TEST_MODE="$mode" python -m unittest discover -s tests -v
if [[ $mode == smoke ]]; then
  exit 0
fi
if [[ $mode == demo ]]; then
  python -m amd_optimizer.demo --backend "$backend" --out "$out/benchmark.json"
  exit 0
fi
if [[ $mode == eager || $mode == chat ]]; then
  options=()
  if [[ $mode == chat ]]; then
    options+=(--variant "${VARIANT:-exact_mean}" --new-tokens "${NEW_TOKENS:-24}" --pairs "${PAIRS:-12}" --seed "${SEED:-842}")
  fi
  python -m "amd_optimizer.$mode" --backend "$backend" --model "$MODEL_DIR" --out "$out/benchmark.json" "${options[@]}"
  echo "All cases accepted. See $out/benchmark.json"
  exit 0
fi
options=()
case "$mode" in
  suite|suite-graph)
    module=amd_optimizer.suite
    renderer=amd_optimizer.dashboard
    baseline=results/suite3_direct.json
    if [[ $mode == suite-graph ]]; then
      options+=(--graph)
      baseline=results/suite3_graph.json
    fi
    ;;
  qwen|replay)
    module=amd_optimizer.qwen
    renderer=amd_optimizer.generation_report
    if [[ $mode == replay ]]; then
      module=amd_optimizer.replay
      renderer=amd_optimizer.replay_report
    fi
    options+=(--model "$MODEL_DIR" --prompt-tokens "${PROMPT_TOKENS:-128}")
    # The same folder name need not refer to the same checkpoint. Require an
    # explicit reference file, and have the renderer match its content hashes.
    baseline=""
    ;;
  *)
    module=amd_optimizer
    renderer=amd_optimizer.report
    baseline="results/cuda_${mode}.json"
    if [[ $mode == graph ]]; then
      options+=(--graph)
    fi
    if [[ ${PROFILE:-1} == 1 ]]; then
      options+=(--profile)
    fi
    ;;
esac
status=0
python -m "$module" --backend "$backend" "${options[@]}" --out "$out/benchmark.json" || status=$?
if [[ ! -s $out/benchmark.json ]]; then
  echo 'No benchmark was recorded.' >&2
  exit 1
fi
python -m "$renderer" "$out/benchmark.json" --out "$out/report.html"
if ((status != 0)); then
  echo 'Incomplete measurement. Inspect run.log and benchmark.json.' >&2
  exit "$status"
fi
if [[ ! -f $baseline ]]; then
  baseline=""
fi
baseline=${BASELINE-$baseline}
if [[ $backend == rocm && -n $baseline ]]; then
  python -m "$renderer" "$baseline" "$out/benchmark.json" --out "$out/comparison.html"
fi
echo "Complete. Open the HTML files in $out."
