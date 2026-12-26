"""Calibrate the supported inference layers once per representative shape."""

import torch
from torch import nn

from . import attention, cache
from .bench import device_info, evaluate, search, tune
from .layers import CausalAttention, TritonAttention, TritonLinear
from .model import AddNorm, SwiGLUBlock, variants
from .projections import block_variants, choose, tune_linear


def _validate(model, args, budget, min_gain):
    if type(model) not in (AddNorm, SwiGLUBlock, nn.Linear, nn.Softmax, CausalAttention):
        raise TypeError(
            "expected AddNorm, SwiGLUBlock, bias-free Linear, Softmax or CausalAttention"
        )
    if isinstance(model, AddNorm) and (
        type(model.norm) is not nn.RMSNorm or model.norm.weight is None or model.norm.eps is None
    ):
        raise TypeError("expected the original affine RMSNorm with explicit epsilon")
    if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        raise ValueError("calibration requires eval mode without forward hooks")
    if any("forward" in vars(m) for m in model.modules()):
        raise TypeError("instance-level forward replacements are unsupported")
    if isinstance(model, SwiGLUBlock) and any(
        type(m) is not nn.Linear for m in (model.gate_up, model.down)
    ):
        raise TypeError("expected unmodified Linear projections")
    if any(type(m) is nn.Linear and m.bias is not None for m in model.modules()):
        raise ValueError("expected bias-free linear projections")
    if type(budget) is not int or budget < 1 or not 0 <= min_gain < 1:
        raise ValueError("budget must be positive and min_gain must be in [0, 1)")
    if isinstance(model, nn.Softmax):
        if len(args) != 1 or args[0].ndim < 1 or model.dim != -1 or args[0].shape[-1] > 16384:
            raise ValueError("expected last-axis Softmax(dim=-1) of width <= 16384")
    elif isinstance(model, nn.Linear):
        if len(args) != 1 or args[0].ndim < 1 or args[0].shape[-1] != model.in_features:
            raise ValueError("expected one input with the specified feature width")
    elif isinstance(model, CausalAttention):
        attention._validate_attention(*args)
    elif len(args) != 2 or args[0].ndim < 2 or args[0].shape != args[1].shape:
        raise ValueError("expected matching input and residual")
    x = args[0]
    if (
        not x.is_cuda
        or x.dtype not in (torch.float16, torch.bfloat16)
        or not x.numel()
        or any(
            t.device != x.device
            or t.dtype != x.dtype
            or t.is_neg()
            or (not t.is_contiguous() and not isinstance(model, CausalAttention))
            for t in (*args, *model.parameters())
        )
    ):
        raise ValueError("expected matching nonempty FP16 or BF16 inputs and model on one GPU")


def alternatives(model, args, device, protocol, hints=None):
    """Construct all methods using calibration data only."""
    hints = hints or {}
    configs, history = {}, {}
    if isinstance(model, AddNorm):
        cfg, history["norm"] = tune(args, model.norm, device, protocol, hints.get("norm"))
        methods = variants(model, cfg)
        if isinstance(model, SwiGLUBlock):
            extra, pair = block_variants(model, args, cfg, device, protocol, hints=hints)
            methods.update(extra)
            history["pair"] = pair
            configs.update(gate=pair["gate"]["best"], down=pair["down"]["best"])
        configs["norm"] = history["norm"]["best"]
    else:
        methods = variants(model, None)
        if isinstance(model, nn.Softmax):
            from . import softmax

            space = softmax.candidates(args[0].shape[-1], device["backend"], device["wave_size"])
            cfg, history["softmax"] = search(
                space, softmax.TritonSoftmax, args, model(*args), protocol, hints.get("softmax")
            )
            if cfg:
                methods["triton"] = softmax.TritonSoftmax(cfg).eval()
            configs["softmax"] = history["softmax"]["best"]
        elif isinstance(model, CausalAttention):
            q, k, _ = args
            space = attention.candidates(
                q.size(2), k.size(2), q.size(3), device["backend"], device["wave_size"]
            )
            cfg, history["attention"] = search(
                space, TritonAttention, args, model(*args), protocol, hints.get("attention")
            )
            if cfg:
                methods["triton"] = TritonAttention(cfg).eval()
            configs["attention"] = history["attention"]["best"]
        else:
            cfg, history["linear"] = tune_linear(
                args[0], model.weight, device, protocol, hint=hints.get("linear")
            )
            if cfg:
                methods["triton"] = TritonLinear(model, cfg).eval()
            configs["linear"] = history["linear"]["best"]
    return methods, configs, history


@torch.inference_mode()
def calibrate(
    model, example_inputs, backend, budget, min_gain, cache_dir=None, return_report=False
):
    args = tuple(example_inputs)
    _validate(model, args, budget, min_gain)
    protocol = dict(budget=budget, repeats=10, rounds=7, seed=73, graph=False, min_gain=min_gain)
    with torch.cuda.device(args[0].device):
        device = device_info(backend)
        path = cache.location(cache_dir, model, args, device, protocol)
        methods, configs, history = alternatives(model, args, device, protocol, cache.read(path))
        records = evaluate(methods, args, model(*args), protocol)
        winner = choose(records, min_gain)
        cache.save(path, **configs)
    if return_report:
        return methods[winner], dict(
            device=device,
            protocol=protocol,
            min_gain=min_gain,
            tuning=history,
            selected=winner,
            measurements=records,
        )
    return methods[winner]
