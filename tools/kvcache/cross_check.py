"""Recompute the four combinations of cache implementation and prompt segmentation.

This CPU diagnostic hashes live snapshots at each step. No latency is measured.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from .turn_bench import digest, forward, prepare, prior_hashes
from .turn_report import differences, first, verify


def snapshot(cache, meta, length):
    if len(cache.layers) != meta["layers"] or cache.get_seq_length() < length:
        raise ValueError("incomplete cache")
    shape = (1, meta["heads"], length, meta["head_dim"])
    return [digest(t[:, :, :length], shape)
            for layer in cache.layers for t in (layer.keys, layer.values)]


def run_case(model, decode, meta, case, split, tail):
    from transformers.cache_utils import DynamicCache
    from amd_optimizer.kvcache_tail import new_tail

    prompt, limit = case["prompt"], case["limit"]
    cut = case["hit"] if split else 0
    capacity = len(prompt) + limit - 1
    cache = new_tail(model.config, capacity) if tail else DynamicCache(config=model.config)
    if cut:
        prior = forward(model, cache, prompt[:cut], 0, "cpu")
        if (prior_hashes(prior, cache, meta) != meta["prior_hashes"]
                or prior.argmax().item() != meta["prior_id"]):
            raise ValueError("previous turn changed")
    result = dict(ids=[], logits=[], kv=[], inputs=[], key_strides=[])
    start, tokens = cut, prompt[cut:]
    for step in range(limit):
        result["inputs"].append(tokens)
        row = forward(model, cache, tokens, start, "cpu")
        start += len(tokens)
        result["logits"].append(digest(row, (meta["vocab"],)))
        result["kv"].append(snapshot(cache, meta, start))
        result["key_strides"].append(list(cache.layers[0].keys.stride()))
        if step == 0:
            prefix = snapshot(cache, meta, case["hit"])
            result["prefix_kv"] = prefix
            result["prefix_first_changed_slot"] = first(meta["prior_hashes"][1:], prefix)
        token = row.argmax().item()
        result["ids"].append(token)
        if token in meta["eos"]:
            break
        tokens = [token]
    result["text"] = decode(result["ids"])
    return result


def cross(model, decode, meta, case):
    rows = {}
    for split in (False, True):
        for tail in (False, True):
            key = ("split" if split else "full") + ("_tail" if tail else "_dynamic")
            rows[key] = run_case(model, decode, meta, case, split, tail)
            print(case["name"], key, rows[key]["ids"], flush=True)
    for trial in case["trials"]:
        for key, name in (("full", "full_dynamic"), ("reuse", "split_tail")):
            if differences(trial[key], rows[name]):
                raise ValueError(f"{name} differs from original benchmark")
    comparisons = {}
    for a, b in (("full_dynamic", "full_tail"), ("split_dynamic", "split_tail"),
                 ("full_dynamic", "split_dynamic"), ("full_dynamic", "split_tail")):
        comparisons[f"{a}_vs_{b}"] = differences(rows[a], rows[b])
    return dict(rows=rows, differences=comparisons)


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
    native, compact = [(args.evidence / f"{m}.json").read_bytes() for m in ("native", "compact")]
    data = json.loads(native)
    verify(data, json.loads(compact))
    args.device = "cpu"
    import torch
    model, decode, meta = prepare(args)
    if (model.training or model.config._attn_implementation != "sdpa"
            or any(t.dtype != torch.bfloat16 or t.device.type != "cpu" for t in model.parameters())
            or any(data["meta"][k] != v for k, v in meta.items() if k != "hardware")):
        raise ValueError("expected matching 7B CPU experiment")
    with torch.inference_mode():
        cases = {c["name"]: cross(model, decode, data["meta"], c) for c in data["cases"] if c["hit"]}
    result = dict(mode="native", raw_sha256=hashlib.sha256(native).hexdigest(), cases=cases)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
