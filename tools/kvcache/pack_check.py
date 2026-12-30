"""Replay real cache tensors and audit idle packing on a single CPU thread."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import weakref

from .turn_bench import digest, forward, prepare
from .turn_report import verify


def memory_trace(tensors):
    """Observe live tensor storages at torch operator boundaries, excluding model state."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    class Trace(TorchDispatchMode):
        def __init__(self, initial):
            super().__init__()
            self.refs = weakref.WeakValueDictionary()
            self.peak = 0
            self.observe(initial)

        def observe(self, values):
            for value in values:
                if isinstance(value, torch.Tensor):
                    self.refs[id(value)] = value
            storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                        for t in self.refs.values()}
            self.peak = max(self.peak, sum(storages.values()))

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            self.observe(out if isinstance(out, (list, tuple)) else (out,))
            return out

    return Trace(tensors)


def audit(tensors, expected):
    """Consume the list in place, releasing each source after its replacement."""
    import torch
    from amd_optimizer.kvcache_pack import pack

    shape = tuple(tensors[0].shape)
    if [digest(t, shape) for t in tensors] != expected:
        raise ValueError("input cache differs from full reference")
    if (len({t.untyped_storage().data_ptr() for t in tensors}) != len(tensors)
            or any(t.untyped_storage().nbytes() != 2 * t.numel() for t in tensors)):
        raise ValueError("expected independent, right-sized KV storage")
    raw = sum(t.untyped_storage().nbytes() for t in tensors)
    raw_wrappers = sys.getsizeof(tensors) + sum(sys.getsizeof(t) for t in tensors)
    with memory_trace(tensors) as encode:
        for i in range(len(tensors)):
            tensors[i] = pack(tensors[i])
    sizes = [item.nbytes for item in tensors]
    packed = sum(sizes)
    n = torch.Size(shape).numel()
    headers = sum(size < 2 * n for size in sizes)
    # Separate CPython overhead from actual tensor storages. Exclude native handles.
    wrappers = sys.getsizeof(tensors) + sum(
        sys.getsizeof(t) + sys.getsizeof(t.shape) + sys.getsizeof(t.payload)
        + sys.getsizeof(vars(t)) for t in tensors)
    with memory_trace([p.payload for p in tensors]) as decode:
        for i in range(len(tensors)):
            tensors[i] = tensors[i].restore()
    hashes = [digest(t, shape) for t in tensors]
    if hashes != expected or packed > raw or min(encode.peak, decode.peak) < raw:
        raise ValueError("round trip or storage accounting failed")
    return dict(shape=shape, raw_bytes=raw, stored_bytes=packed, sizes=sizes,
                base_bytes=headers, verbatim_tensors=len(sizes) - headers,
                exception_bytes=packed - headers * (1 + 3 * n // 2)
                - (len(sizes) - headers) * 2 * n,
                raw_python_wrapper_bytes=raw_wrappers, python_wrapper_bytes=wrappers,
                encode_observed_peak=encode.peak,
                decode_observed_peak=decode.peak, restored_sha256=hashes)


def capture(model, meta, ids, expected, reference, step):
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=model.config)
    row = forward(model, cache, ids, 0, "cpu")
    if digest(row, (meta["vocab"],)) != expected[0]:
        raise ValueError("full logits changed")
    tensors = [t for layer in cache.layers for t in (layer.keys, layer.values)]
    shape = (1, meta["heads"], len(ids), meta["head_dim"])
    if len(tensors) != 2 * meta["layers"] or any(t.shape != shape for t in tensors):
        raise ValueError("unexpected prefill geometry")
    token = row.argmax().item()
    del cache, row
    result = audit(tensors, expected[1:])

    # Resume from the restored tensors alone. This continuation is outside the
    # storage trace and uses the same segmentation as its uncompressed control.
    fresh = DynamicCache(config=model.config)
    for i, layer in enumerate(fresh.layers):
        k, v = tensors[2*i:2*i+2]
        layer.lazy_initialization(k, v)
        layer.keys, layer.values = k, v
    del tensors, k, v
    following = forward(model, fresh, [token], len(ids), "cpu")
    shape = (1, meta["heads"], len(ids) + 1, meta["head_dim"])
    state = dict(input_id=token, step=step, output_id=following.argmax().item(),
                 logits=digest(following, (meta["vocab"],)),
                 kv=[digest(t, shape) for layer in fresh.layers for t in (layer.keys, layer.values)])
    if (state["output_id"] != reference["ids"][step]
            or state["logits"] != reference["logits"][step]
            or state["kv"] != reference["kv"][step]):
        raise ValueError("restored continuation differs from its uncompressed control")
    result["continuation"] = state
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a fresh output")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                      NVIDIA_VISIBLE_DEVICES="void", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    os.environ.pop("TRANSFORMERS_SDPA_FORCE_GQA", None)
    native = (args.evidence / "native.json").read_bytes()
    data = json.loads(native)
    verify(data, json.loads((args.evidence / "compact.json").read_bytes()))
    args.device = "cpu"
    import torch
    model, _, meta = prepare(args)
    if (model.training or model.config._attn_implementation != "sdpa"
            or any(t.dtype != torch.bfloat16 or t.device.type != "cpu" for t in model.parameters())
            or any(data["meta"][k] != v for k, v in meta.items() if k != "hardware")):
        raise ValueError("model or environment changed")
    with torch.inference_mode():
        single = next(c for c in data["cases"] if c["name"] == "single")
        if single["prompt"] != meta["seed"] + [data["meta"]["prior_id"]]:
            raise ValueError("missing next-token control")
        cases = {"seed": capture(model, meta, meta["seed"], data["meta"]["prior_hashes"],
                                 single["trials"][0]["reuse"], 0)}
        if cases["seed"]["continuation"]["input_id"] != data["meta"]["prior_id"]:
            raise ValueError("previous turn changed")
        for c in data["cases"]:
            if c["hit"]:
                full = c["trials"][0]["full"]
                hashes = [full["logits"][0], *full["kv"][0]]
                if len(full["ids"]) < 2:
                    raise ValueError("two generated tokens required for the control")
                result = capture(model, meta, c["prompt"], hashes, full, 1)
                if result["continuation"]["input_id"] != full["ids"][0]:
                    raise ValueError("prompt prediction changed")
                cases[c["name"]] = result
    doc = dict(raw_sha256=hashlib.sha256(native).hexdigest(), cases=cases)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(doc, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
