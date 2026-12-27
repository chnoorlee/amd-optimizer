"""Adaptive inference kernel selection on ROCm and CUDA."""

__version__ = "0.15.0"


def optimize(
    model,
    example_inputs,
    *,
    backend="rocm",
    budget=5,
    min_gain=0.03,
    cache_dir=None,
    return_report=False,
):
    """Select a verified inference module for a representative fixed shape.

    Accepts AddNorm, SwiGLUBlock, bias-free Linear, Softmax(-1) and CausalAttention.
    Run under inference_mode(). Optional configuration hints are revalidated.
    return_report=True returns (module, calibration_record), not held-out data.
    """
    from .api import calibrate

    return calibrate(model, example_inputs, backend, budget, min_gain, cache_dir, return_report)
