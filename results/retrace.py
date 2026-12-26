"""Recollect an incomplete GPU trace with idle padding outside the request.

Never used for paired timings. Some profiler sessions clip the first few
GPU events at trace boundaries despite complete host-side launch counts.
"""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch

from amd_optimizer import packed_bench, qwen, qwen_bench9


class PaddedProfile(torch.profiler.profile):
    def __enter__(self):
        result = super().__enter__()
        time.sleep(0.25)
        return result

    def __exit__(self, *args):
        time.sleep(0.25)
        return super().__exit__(*args)


def run(loaded, stage, out, prefix):
    runners = {"prefill": qwen_bench9, "packed": packed_bench}
    runner = runners[stage]
    specs = json.loads((Path(__file__).parent / stage / "jobs.json").read_text(encoding="utf-8"))
    (job,) = [spec for spec in specs[prefix].split() if spec.endswith(",profile")]
    if job.split(",")[-3] != "-2":
        raise ValueError("retrace only accepts profile jobs")
    with patch.object(torch.profiler, "profile", PaddedProfile):
        runner.run(loaded, out, prefix, job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=["cuda", "rocm"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=["prefill", "packed"], required=True)
    parser.add_argument("--prefix", choices=["main", "replica", "ablation"], required=True)
    args = parser.parse_args()
    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    with torch.inference_mode():
        run(qwen.load_model(args), args.stage, args.out, args.prefix)
