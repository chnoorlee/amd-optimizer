"""Time exact one-position reuse and full prefill on a single CPU thread.

Run from a snapshot providing tools.kvcache.aligned_check. This benchmark
measures requests with a ready seed. Its setup costs are recorded separately.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

from tools.kvcache.aligned_check import aligned_prefill, restore_first, save_first
from tools.kvcache.cross_check import snapshot
from tools.kvcache.turn_bench import digest, forward, prepare, prior_hashes


def require(condition, message):
    if not condition:
        raise ValueError(message)


def seed(model, meta, ref):
    from transformers.cache_utils import DynamicCache

    start = perf_counter_ns()
    cache = DynamicCache(config=model.config)
    scores = forward(model, cache, meta["seed"], 0, "cpu")
    token = scores.argmax().item()
    ready = perf_counter_ns()
    require(token == meta["prior_id"] and prior_hashes(scores, cache, meta) == meta["prior_hashes"],
            "seed does not match")
    hashes = snapshot(cache, meta, 1)
    begin = perf_counter_ns()
    saved = save_first(cache)
    elapsed = perf_counter_ns() - begin
    sizes = [item.nbytes for pair in saved for item in pair]
    require(sizes == ref["sizes"] and sum(sizes) == ref["payload_bytes"], "unexpected packed sizes")
    restored = restore_first(model.config, saved)
    require(hashes == ref["hashes"] == snapshot(restored, meta, 1), "prefix did not round-trip")
    return saved, dict(seed_ns=ready - start, pack_ns=elapsed, sizes=sizes, hashes=hashes)


def request(model, decode, meta, case, saved, arm):
    from transformers.cache_utils import DynamicCache

    prompt = case["prompt"]
    require(prompt[:3] == meta["seed"] and case["hit"] == 3 and case["limit"] == 2, "case")
    reuse = arm == "aligned"
    scores, tokens, stamps, states = [], [], [], []
    cpu = thread_time_ns()
    start = perf_counter_ns()
    cache = restore_first(model.config, saved) if reuse else DynamicCache(config=model.config)
    ready = perf_counter_ns()
    for step in range(case["limit"]):
        if step:
            row = forward(model, cache, tokens[-1:], len(prompt), "cpu")
        elif reuse:
            row = aligned_prefill(model, cache, prompt[1:])
        else:
            row = forward(model, cache, prompt, 0, "cpu")
        token = row.argmax().item()
        stamps.append(perf_counter_ns() - start)
        scores.append(row)
        tokens.append(token)
        # DynamicCache replaces its tensors on append. Keep references for
        # post-timing checks of both steps, including the first live state.
        states.append(tuple(t for layer in cache.layers for t in (layer.keys, layer.values)))
        if token in meta["eos"]:
            break
    thread_ns = thread_time_ns() - cpu
    logits = [digest(row, (meta["vocab"],)) for row in scores]
    kv, sizes = [], []
    for i, tensors in enumerate(states):
        shape = (1, meta["heads"], len(prompt) + i, meta["head_dim"])
        kv.append([digest(t, shape) for t in tensors])
        sizes.append(sum(t.numel() * t.element_size() for t in tensors))
    return dict(arm=arm, ids=tokens, text=decode(tokens), logits=logits, kv=kv,
                cache_init_ns=ready - start, emitted_ns=stamps, thread_ns=thread_ns,
                logical_kv_bytes=sizes)


def schedule():
    # One warmup pair per case, then six pairs with three starts per arm.
    for i in range(-1, 6):
        for j, name in enumerate(("single", "multi")):
            order = ("full", "aligned")
            for arm in (order[::-1] if (i + j) % 2 else order):
                yield i, name, arm


def experiment(args, out):
    import torch

    raw = args.native.read_bytes()
    control = args.aligned.read_bytes()
    native, ref = json.loads(raw), json.loads(control)
    require(ref["raw_sha256"] == sha256(raw).hexdigest() and ref["reused_positions"] == 1,
            "wrong comparison")
    require(ref["mode"] == native["mode"] == "native", "mode")
    model, decode, meta = prepare(args)
    require(not model.training and model.config._attn_implementation == "sdpa"
            and torch.get_num_threads() == torch.get_num_interop_threads() == 1
            and all(p.device.type == "cpu" and p.dtype == torch.bfloat16 for p in model.parameters()),
            "expected single-thread BF16 CPU SDPA")
    require(all(v == native["meta"][k] for k, v in meta.items() if k != "hardware"), "metadata")
    meta = native["meta"]
    cases = {case["name"]: case for case in native["cases"]}
    require(set(cases) == {"single", "multi"} and len(cases) == len(native["cases"]), "case set")
    with torch.inference_mode():
        saved, setup = seed(model, meta, ref)
        header = dict(native_sha256=sha256(raw).hexdigest(), aligned_sha256=sha256(control).hexdigest(),
                      setup=setup, device="cpu", dtype="bfloat16", threads=1, repeats=6,
                      versions={k: meta[k] for k in ("python", "torch", "transformers")})
        print(json.dumps(header, allow_nan=False), file=out, flush=True)
        for i, name, arm in schedule():
            case = cases[name]
            row = request(model, decode, meta, case, saved, arm)
            controls = [t["full"] for t in case["trials"]] + [ref["cases"][name]["aligned"]]
            exact = all(row[k] == c[k] for c in controls for k in ("ids", "text", "logits", "kv"))
            print(json.dumps(dict(round=i, case=name, exact=exact, **row), allow_nan=False),
                  file=out, flush=True)
            print(i, name, arm, row["emitted_ns"], exact, flush=True)
            require(exact, "output diverged, stop timing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "native", "aligned", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    args.device = "cpu"
    os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                      NVIDIA_VISIBLE_DEVICES="void", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    os.environ.pop("TRANSFORMERS_SDPA_FORCE_GQA", None)
    with args.out.open("x", encoding="utf-8") as out:
        experiment(args, out)
