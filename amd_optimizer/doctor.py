"""Check the intended GPU and run a tiny correctness probe before benchmarking."""

import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("rocm", "cuda"), default="rocm")
    args = parser.parse_args()
    try:
        import torch
        from .bench import check, device_info
        from .kernels import candidates, fused, reference

        info = device_info(args.backend)
        print(json.dumps(info, indent=2), flush=True)
        with torch.inference_mode():
            # Partial last row group, non-power-of-two width, and exact cancellation.
            x = torch.randn(5, 127, device="cuda", dtype=torch.float16)
            residual = torch.randn_like(x)
            residual[0] = -x[0]
            weight = torch.randn_like(x[0])
            config = next(
                c
                for c in candidates(127, args.backend, info["wave_size"])
                if c.rows_per_program == 2
            )
            inputs = (x, residual, weight, 1e-6)
            verdict = check(fused(*inputs, config), reference(*inputs))
            if not verdict["valid"]:
                raise ValueError(f"FP16 smoke test failed: {verdict}")
            print("FP16 GPU smoke test passed.", verdict)
    except Exception as exc:
        print(f"GPU check failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        if args.backend == "rocm":
            print(
                "Check ROCm GPU support, /dev/kfd and /dev/dri access, and the "
                "matching PyTorch HIP and Triton builds. See README.md.",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
