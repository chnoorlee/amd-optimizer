"""Read-only CUDA health snapshot by physical index. Never export UUIDs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

INIT = """import ctypes
print(ctypes.CDLL("libcuda.so.1").cuInit(0))
"""


def check(card):
    row = dict(index=card)
    try:
        data = subprocess.run([
            "nvidia-smi", "-i", str(card),
            "--query-gpu=index,uuid,utilization.gpu,memory.free,power.draw,gpu_recovery_action",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        if data.returncode:
            return dict(row, smi_exit=data.returncode)
        index, uid, util, free, power, action = (field.strip() for field in data.stdout.split(","))
        if int(index) != card or not uid.startswith("GPU-"):
            raise ValueError("unexpected GPU identity")
        row.update(smi_exit=0, utilization_pct=util, free_MiB=free, power_W=power,
                   recovery_action=action)
        result = subprocess.run([sys.executable, "-S", "-c", INIT], capture_output=True,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=uid), text=True, timeout=30)
        if result.returncode:
            row["probe_exit"] = result.returncode
        else:
            row["cuInit"] = int(result.stdout)
    except subprocess.TimeoutExpired:
        row["timeout"] = True
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("indices", nargs="+", type=int)
    args = parser.parse_args()
    if min(args.indices) < 0 or len(set(args.indices)) != len(args.indices):
        parser.error("expected distinct, nonnegative GPU indices")
    report = dict(mode="cuda_initialization_only", hardware_timings=False,
                  cards=[check(i) for i in args.indices])
    with args.output.open("x", encoding="utf-8") as out:
        print(json.dumps(report, indent=2), file=out)


if __name__ == "__main__":
    main()
