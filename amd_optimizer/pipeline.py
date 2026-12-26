"""Profile supported submodules, then trial their replacements in the parent."""

import random
import statistics
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial

import torch
from torch import nn

from . import optimize
from .bench import device_info, prepare, sample
from .layers import CausalAttention
from .model import AddNorm, SwiGLUBlock
from .projections import choose


def _targets(model):
    """Never instrument a block and a child of that block, or rewrite aliases."""
    paths = list(model.named_modules(remove_duplicate=False))
    counts = Counter(m for _, m in paths)
    targets = {}
    for path, layer in paths:
        if not path or counts[layer] != 1 or "forward" in vars(layer):
            continue
        if any(path.startswith(parent + ".") for parent in targets):
            continue
        if (
            type(layer) in (AddNorm, SwiGLUBlock, CausalAttention)
            or (type(layer) is nn.Linear and layer.bias is None)
            or (type(layer) is nn.Softmax and layer.dim == -1)
        ):
            targets[path] = layer
    return targets


def _signature(inputs):
    if not inputs or any(type(t) is not torch.Tensor or t.layout != torch.strided for t in inputs):
        return None
    return tuple((t.shape, t.stride(), t.dtype, t.device, t.is_neg()) for t in inputs)


class _Dispatch(nn.Module):
    """Only apply a proposal to the exact activation layout it was calibrated on."""

    def __init__(self, original, proposal, signature):
        super().__init__()
        self.original = original
        self.proposal = proposal
        self.signature = signature
        self.eval()

    def forward(self, *args, **kwargs):
        if kwargs or _signature(args) != self.signature:
            return self.original(*args, **kwargs)
        return self.proposal(*args)


@contextmanager
def _installed(model, replacements):
    with ExitStack() as stack:
        for path, replacement in replacements.items():
            prefix, _, name = path.rpartition(".")
            parent = model.get_submodule(prefix)
            original = getattr(parent, name)
            stack.callback(setattr, parent, name, original)
            setattr(parent, name, replacement)
        yield


def _rank(model, args, targets, rounds):
    """Group event pairs by layer and forward. Exclude profiling from final timings."""
    for _ in range(2):
        model(*args)
    calls = {layer: [[] for _ in range(rounds)] for layer in targets.values()}
    signatures = {layer: set() for layer in targets.values()}

    def before(layer, inputs, kwargs):
        signatures[layer].add(None if kwargs else _signature(inputs))
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        calls[layer][index].append((start, end))
        # Initialize both events before the measured span.
        start.record()
        end.record()
        start.record()

    def after(layer, inputs, output):
        calls[layer][index][-1][1].record()

    with ExitStack() as stack:
        for layer in targets.values():
            stack.callback(layer.register_forward_pre_hook(before, with_kwargs=True).remove)
            stack.callback(layer.register_forward_hook(after).remove)
        for index in range(rounds):
            model(*args)
    torch.cuda.synchronize()
    ranking = []
    for name, layer in targets.items():
        batches = calls[layer]
        counts = [len(batch) for batch in batches]
        durations = [1000 * sum(a.elapsed_time(b) for a, b in batch) for batch in batches]
        reason = None
        if not any(counts):
            reason = "not_called"
        elif len(set(counts)) != 1 or len(signatures[layer]) != 1:
            reason = "dynamic_calls_or_layouts"
        elif None in signatures[layer]:
            reason = "requires_positional_tensors"
        ranking.append(
            dict(
                name=name,
                module=type(layer).__name__,
                calls=counts,
                median_us=statistics.median(durations),
                skipped=reason,
            )
        )
    return sorted(ranking, key=lambda row: -row["median_us"]), signatures


def _capture(model, args, targets):
    """Snapshot just the first call per shortlisted module, outside the event spans."""
    snapshots = {}

    def save(layer, inputs):
        if layer not in snapshots and _signature(inputs) is not None:
            snapshots[layer] = tuple(t.detach().clone() for t in inputs)

    with ExitStack() as stack:
        for layer in targets.values():
            stack.callback(layer.register_forward_pre_hook(save).remove)
        model(*args)
    return snapshots


def _verify_calls(model, args, replacements, expected_calls):
    """Require the validation path to exercise every proposed replacement."""
    calls = Counter()

    def observe(layer, inputs, kwargs):
        if kwargs or _signature(inputs) != layer.signature:
            raise ValueError("activation layout changed on validation")
        calls[layer] += 1

    with ExitStack() as stack:
        for layer in replacements.values():
            stack.callback(layer.register_forward_pre_hook(observe, with_kwargs=True).remove)
        model(*args)
    if any(calls[layer] != expected_calls[name] for name, layer in replacements.items()):
        raise ValueError("call counts changed on validation")


def _compare(model, args, replacements, expected_calls, protocol):
    """Alternate clean and patched forwards. Never include installation in a sample."""
    expected = model(*args)
    outputs = expected if isinstance(expected, tuple) else (expected,)
    if len(outputs) != (2 if isinstance(expected, tuple) else 1) or any(
        type(t) is not torch.Tensor
        or t.dtype not in (torch.float16, torch.bfloat16)
        or t.device != args[0].device
        for t in outputs
    ):
        raise TypeError("expected one FP16/BF16 tensor or (output, exact residual)")
    fn = partial(model, *args)
    options = {"native": {}, "optimized": replacements}
    records = {}
    for name, changes in options.items():
        with _installed(model, changes):
            try:
                if changes:
                    _verify_calls(model, args, changes, expected_calls)
                _, verdict, _ = prepare(fn, expected, protocol)
            except (TypeError, ValueError, RuntimeError, AttributeError) as exc:
                if name == "native" or isinstance(exc, torch.OutOfMemoryError):
                    raise
                verdict = dict(valid=False, reason=type(exc).__name__, detail=str(exc)[:300])
        records[name] = verdict
        if not verdict["valid"]:
            return records
        verdict["samples_us"] = []
    order = list(options)
    rng = random.Random(protocol["seed"])
    for _ in range(protocol["rounds"]):
        rng.shuffle(order)
        for name in order:
            with _installed(model, options[name]):
                fn()
                records[name]["samples_us"].append(sample(fn, protocol))
    for verdict in records.values():
        verdict["median_us"] = statistics.median(verdict["samples_us"])
    return records


def _plan(model, args, validation, report, cache_dir):
    p = report["protocol"]
    targets = _targets(model)
    ranking, signatures = _rank(model, args, targets, p["profile_rounds"])
    report["ranking"] = ranking
    names = [entry["name"] for entry in ranking if not entry["skipped"]][: p["top_k"]]
    shortlist = {name: targets[name] for name in names}
    snapshots = _capture(model, args, shortlist) if shortlist else {}
    replacements = {}
    for name, layer in shortlist.items():
        inputs = snapshots.pop(layer, ())
        if _signature(inputs) not in signatures[layer]:
            report["layers"][name] = dict(skipped="activation_layout_changed")
            continue
        try:
            proposal, record = optimize(
                layer,
                inputs,
                backend=report["device"]["backend"],
                budget=p["budget"],
                min_gain=p["min_gain"],
                cache_dir=cache_dir,
                return_report=True,
            )
        except (ValueError, TypeError) as exc:
            report["layers"][name] = dict(skipped=type(exc).__name__, detail=str(exc)[:300])
            continue
        report["layers"][name] = record
        if record["selected"] != "native":
            replacements[name] = _Dispatch(layer, proposal, _signature(inputs))
    if not replacements:
        report["reason"] = "no_proposals"
        return {}
    expected_calls = {row["name"]: row["calls"][0] for row in ranking}
    records = _compare(model, validation, replacements, expected_calls, p)
    report["measurements"] = records
    if not records["native"]["valid"]:
        raise RuntimeError("native parent failed validation")
    if not records["optimized"]["valid"]:
        report["reason"] = "validation_failed"
        return {}
    if choose(records, p["min_gain"]) == "native":
        report["reason"] = "insufficient_gain"
        return {}
    report["selected"] = "optimized"
    report["applied"] = list(replacements)
    return replacements


@contextmanager
def optimize_model(
    model,
    example_inputs,
    validation_inputs,
    *,
    backend="rocm",
    top_k=3,
    budget=5,
    min_gain=0.03,
    cache_dir=None,
):
    """Yield (model, report) in single-caller inference mode, restoring children on exit.

    Use a deterministic, stateless parent with positional tensors, no hooks and one
    GPU. Pass two independent batches of matching layout. The second batch gates
    deployment; use a third batch to measure performance after selection.
    """
    if any(type(n) is not int or n < 1 for n in (top_k, budget)) or not 0 <= min_gain < 1:
        raise ValueError("need positive top_k and budget, and min_gain in [0, 1)")
    if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        raise ValueError("expected an eval-mode model without forward hooks")
    args, validation = tuple(example_inputs), tuple(validation_inputs)
    if _signature(args) is None or _signature(args) != _signature(validation):
        raise ValueError("expected two batches of matching positional tensors")
    device = args[0].device
    if device.type != "cuda" or any(
        t.device != device for t in (*args, *model.parameters(), *model.buffers())
    ):
        raise ValueError("all inputs and model tensors must be on one GPU")
    with torch.cuda.device(device), torch.inference_mode():
        if all(torch.equal(a, b) for a, b in zip(args, validation)):
            raise ValueError("use distinct calibration and validation inputs")
        report = dict(
            device=device_info(backend),
            protocol=dict(
                top_k=top_k,
                budget=budget,
                min_gain=min_gain,
                profile_rounds=3,
                rounds=7,
                repeats=10,
                seed=73,
                graph=False,
            ),
            layers={},
            measurements={},
            selected="native",
            applied=[],
        )
        replacements = _plan(model, args, validation, report, cache_dir)
        with _installed(model, replacements):
            yield model, report
