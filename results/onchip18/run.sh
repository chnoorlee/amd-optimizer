#!/usr/bin/env bash
# Run the three existing two-card protocols in sequence, once, from a fresh directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# != 2 || ! $1 =~ ^[0-9]+$ || ! $2 =~ ^[0-9]+$ || $1 == "$2" ]]; then
    echo "usage: bash results/onchip18/run.sh CARD_A CARD_B" >&2
    exit 2
fi
mkdir -p runs
logdir=$(mktemp -d runs/chain18_XXXXXXXX)
echo "Protocol logs in $logdir"
export PYTHONUNBUFFERED=1

# Use only a path emitted by the successful current process. No glob over prior runs.
run_path() {
    local path
    path=$(sed -n 's/^New run: //p' "$logdir/$1.log")
    # Python 3.12+ returns an absolute path even when mkdtemp receives dir="runs".
    path=${path#"$(pwd -P)/"}
    [[ "$path" =~ ^runs/resume${1}_[A-Za-z0-9_-]+$ && -d "$path" && ! -L "$path" ]] || {
        echo "No unique v$1 output in this workspace" >&2
        return 1
    }
    printf '%s\n' "$path"
}

bash results/reuse16/resume.sh "$@" 2>&1 | tee "$logdir/16.log"
v16=$(run_path 16)
python -S results/onchip17/resume.py --after-v16 "$v16" "$@" 2>&1 | tee "$logdir/17.log"
v17=$(run_path 17)
python -S results/onchip17/resume.py --after-v16 "$v16" --wide --after-v17 "$v17" "$@" 2>&1 | tee "$logdir/18.log"
v18=$(run_path 18)
printf 'Verified reports in %s, %s and %s\n' "$v16" "$v17" "$v18"
