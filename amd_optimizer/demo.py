"""Demonstrate profiling, reversible substitution and a separate held-out timing."""

import argparse
from pathlib import Path

import torch
from torch import nn

from .__main__ import fingerprint
from .bench import device_info, evaluate
from .model import AddNorm, SwiGLUBlock
from .pipeline import optimize_model
from .storage import write_json


class FeedForward(nn.Module):
    def __init__(self, block, final):
        super().__init__()
        self.block = block
        self.final = final

    def forward(self, x, residual):
        x, residual = self.block(x, residual)
        return self.final(x, residual)[0]


@torch.inference_mode()
def benchmark(backend):
    device_info(backend)
    rows, width, inner = 2048, 1536, 8960
    torch.manual_seed(73)
    model = FeedForward(SwiGLUBlock(width, inner), AddNorm(width)).eval().half()
    raw = torch.randn(3, 2, rows, width).half()
    identity = fingerprint([*model.parameters(), raw])
    model.cuda()
    # Keep an independent parent, sharing the original children and their weights.
    reference = FeedForward(model.block, model.final).eval()
    calibration, validation, heldout = [tuple(batch.unbind()) for batch in raw.cuda()]
    with optimize_model(model, calibration, validation, backend=backend, top_k=2) as (
        chosen,
        report,
    ):
        report.update(
            mode="pipeline_demo",
            input_sha256=identity,
            shape=dict(rows=rows, width=width, inner=inner, dtype="fp16"),
        )
        report["heldout"] = evaluate(
            {"native": reference, "selected": chosen},
            heldout,
            reference(*heldout),
            report["protocol"],
        )
    report["restored"] = model.block is reference.block and model.final is reference.final
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("rocm", "cuda"), default="rocm")
    parser.add_argument("--out", type=Path, default=Path("runs/demo.json"))
    args = parser.parse_args()
    report = benchmark(args.backend)
    write_json(args.out, report)
    for row in report["ranking"]:
        choice = report["layers"].get(row["name"], {}).get("selected", "skipped")
        print(f'{row["name"]}: {row["median_us"]:.3f} us during profiling, proposed {choice}')
    print("Applied:", report["applied"], "Restored:", report["restored"])
    results = report["heldout"]
    if not report["restored"] or not all(r["valid"] for r in results.values()):
        print("Failed independent validation. Inspect", args.out)
        return 1
    print(f'Held-out native: {results["native"]["median_us"]:.3f} us')
    print(f'Held-out {report["selected"]}: {results["selected"]["median_us"]:.3f} us')
    print("Full record:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
