"""First-layer diagnostic of lower-pressure tiles. Use a fresh CUDA process."""
import argparse
from pathlib import Path

import torch
import triton

from amd_optimizer import gemm12, single11
from amd_optimizer.storage import write_json
from . import micro


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or not triton.__version__.startswith("3.4."):
        p.error("requires a new output file and Triton 3.4")
    torch.manual_seed(micro.SEED)
    tensors, hashes = micro.weights(args.model)
    cases = []
    variants = [
        ("gate", ("gate", "up"), gemm12.GATE, (64, 16, 4, 2), (128, 16, 4, 1)),
        ("down", ("down",), gemm12.DOWN, (64, 32, 4, 2), (128, 16, 4, 1)),
    ]
    for kind, slots, config, short, long in variants:
        op = single11.Projection(kind, *(tensors[s] for s in slots))
        saved = config.copy()
        try:
            config.update({False: short, True: long})
            for m in (52, 64, 2033):
                case = micro.trial(m, op, tensors)
                cases.append(dict(case, tile=config[m == 2033]))
        finally:
            config.update(saved)
    write_json(args.out, dict(mode="lower_pressure", device=torch.cuda.get_device_name(),
                              torch=torch.__version__, triton=triton.__version__,
                              seed=micro.SEED, repeats=micro.REPEATS,
                              weights_sha256=hashes, cases=cases))


if __name__ == "__main__":
    main()
