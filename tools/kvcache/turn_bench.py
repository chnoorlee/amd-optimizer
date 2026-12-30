"""Offline paired Qwen2 benchmark. Each invocation runs one SDPA configuration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

from .run import CONFIG, WEIGHTS
from .turn_report import differences


FILES = {
    "generation_config.json": "3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def prepare(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from amd_optimizer.qwen import _digest, _weight_digest

    if not args.model:
        if args.device != "cpu":
            raise ValueError("CUDA requires an offline 7B checkpoint")
        from .run import prepare as tiny
        args.last_only = False
        model, decode, meta = tiny(args)
        for key in ("repeats", "block_size", "max_bytes", "new_tokens"):
            del meta[key]
        return model, decode, meta

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(13)
    device = args.device
    if device == "cuda":
        if (torch.version.hip or torch.cuda.device_count() != 1
                or not torch.cuda.is_bf16_supported(including_emulation=False)):
            raise RuntimeError("expected one native BF16 CUDA device")
        device = "cuda:0"
        hardware = torch.cuda.get_device_name(0)
    else:
        hardware = next((line.split(":", 1)[1].strip()
                         for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")), "unknown")
    root = args.model
    if (_digest([root / "config.json"]) != CONFIG or _weight_digest(root) != WEIGHTS
            or any(hashlib.sha256((root / k).read_bytes()).hexdigest() != v
                   for k, v in FILES.items())):
        raise ValueError("wrong checkpoint or tokenizer")
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(root, **opts)
    model, loading = AutoModelForCausalLM.from_pretrained(
        root, **opts, use_safetensors=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", output_loading_info=True)
    if any(loading.get(k) for k in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")):
        raise ValueError("incomplete or unexpected weights")
    model.to(device).eval()
    c = model.config
    eos = model.generation_config.eos_token_id
    ids = tok.encode("中国的首都是", add_special_tokens=False)
    extra = tok.encode("，请继续。", add_special_tokens=False)
    meta = dict(model="Qwen2.5-7B-Instruct", weights=WEIGHTS, config_sha256=CONFIG,
                template="raw-ids:" + hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),
                tokenizer_files=FILES, device=device, hardware=hardware,
                python=platform.python_version(), torch=str(torch.__version__),
                transformers=transformers.__version__, threads=torch.get_num_threads(),
                layers=c.num_hidden_layers, heads=c.num_key_value_heads,
                head_dim=c.hidden_size // c.num_attention_heads, max_length=c.max_position_embeddings,
                vocab=c.vocab_size, seed=ids, extra=extra,
                eos=[eos] if isinstance(eos, int) else list(eos or []))

    def decode(tokens):
        return tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    return model, decode, meta


def hit_length(prefix, prompt):
    return len(prefix) if len(prefix) < len(prompt) and prompt[:len(prefix)] == prefix else 0


def forward(model, cache, tokens, start, device):
    import torch
    end = start + len(tokens)
    out = model(input_ids=torch.tensor([tokens], device=device),
                attention_mask=torch.ones((1, end), device=device, dtype=torch.long),
                position_ids=torch.arange(start, end, device=device)[None], cache=cache,
                use_cache=True, logits_to_keep=1)
    if out.cache is not cache or cache.get_seq_length() != end:
        raise RuntimeError("unexpected cache length or ownership")
    return out.logits[0, -1]


def digest(t, shape):
    import torch
    if t.dtype != torch.bfloat16 or t.shape != shape or not torch.isfinite(t).all():
        raise RuntimeError("invalid BF16 output")
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def prior_hashes(logits, cache, meta):
    shape = (1, meta["heads"], len(meta["seed"]), meta["head_dim"])
    return [digest(logits, (meta["vocab"],))] + [
        digest(t, shape) for layer in cache.layers for t in (layer.keys, layer.values)]


def arm(model, decode, meta, case, reuse):
    import torch
    from transformers.cache_utils import DynamicCache
    from amd_optimizer.kvcache_tail import new_tail

    device = meta["device"]
    gpu = device != "cpu"
    prefix, prompt, limit = (case[k] for k in ("prefix", "prompt", "limit"))
    capacity = max(len(prefix), len(prompt) + limit - 1)
    cache = None
    if reuse and prefix:
        cache = new_tail(model.config, capacity)
        first = forward(model, cache, prefix, 0, device)
        if (first.argmax().item() != meta["prior_id"]
                or prior_hashes(first, cache, meta) != meta["prior_hashes"]):
            raise RuntimeError("previous turn changed")
        del first
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    rows, ids, stamps = [], [], []
    begin = time.perf_counter_ns()
    start = hit_length(prefix, prompt) if reuse else 0
    if not start:
        cache = None
        cache = new_tail(model.config, capacity) if reuse else DynamicCache(config=model.config)
    tokens = prompt[start:]
    for step in range(limit):
        row = forward(model, cache, tokens, start, device)
        token = row.argmax().item()
        stamps.append(time.perf_counter_ns())
        rows.append(row)
        ids.append(token)
        if token in meta["eos"]:
            break
        start += len(tokens)
        tokens = [token]
    if gpu:
        torch.cuda.synchronize(device)
    stop = time.perf_counter_ns()
    peak = torch.cuda.max_memory_allocated(device) if gpu else None
    # Both cache types are append-only. Slice the final prefix outside timing
    # instead of retaining a chain of large dynamic caches during measurement.
    tensors = [t for layer in cache.layers for t in (layer.keys, layer.values)]
    if (len(tensors) != 2 * meta["layers"] or
            any(t.size(-2) != len(prompt) + len(ids) - 1 for t in tensors)):
        raise RuntimeError("incomplete layers")
    kv = []
    for end in range(len(prompt), len(prompt) + len(ids)):
        shape = (1, meta["heads"], end, meta["head_dim"])
        kv.append([digest(t[:, :, :end], shape) for t in tensors])
    return dict(ids=ids, text=decode(ids), logits=[digest(r, (meta["vocab"],)) for r in rows],
                kv=kv, ttft_ms=(stamps[0] - begin) / 1e6, wall_ms=(stop - begin) / 1e6,
                decode_ms=[(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])],
                peak_bytes=peak, retained_bytes=sum(t.untyped_storage().nbytes() for t in tensors))


def inputs(meta):
    prefix = meta["seed"]
    single = prefix + [meta["prior_id"]]
    multi = single + meta["extra"]
    yield "single", prefix, single
    yield "multi", prefix, multi
    yield "cold", [], prefix
    for i, name in ((len(prefix) - 1, "partial"), (0, "miss")):
        changed = multi.copy()
        changed[i] = (changed[i] + 1) % meta["vocab"]
        yield name, prefix, changed


def measure(args, model, decode, meta):
    import torch
    from transformers.cache_utils import DynamicCache

    if (model.training or model.config._attn_implementation != "sdpa"
            or any(p.dtype != torch.bfloat16 or str(p.device) != meta["device"]
                   for p in model.parameters())):
        raise RuntimeError("expected frozen BF16 SDPA")
    cache = DynamicCache(config=model.config)
    prior = forward(model, cache, meta["seed"], 0, meta["device"])
    meta["prior_hashes"] = prior_hashes(prior, cache, meta)
    meta["prior_id"] = prior.argmax().item()
    del prior, cache
    if meta["prior_id"] in meta["eos"]:
        raise ValueError("seed ended the conversation")
    meta.update(protocol="tail-v1", hits_only=args.hits_only, limit=args.limit,
                attention="sdpa", dtype="bfloat16", graph=False)
    data = dict(mode=args.mode, meta=meta, repeats=args.repeats, cases=[])
    for name, prefix, prompt in inputs(meta):
        if args.hits_only and name not in ("single", "multi"):
            continue
        if len(prompt) + args.limit > meta["max_length"]:
            raise ValueError("prompt too long")
        case = dict(name=name, prefix=prefix, prompt=prompt, hit=hit_length(prefix, prompt),
                    limit=args.limit, trials=[])
        data["cases"].append(case)
        for repeat in range(args.repeats):
            trial = dict(order=["reuse", "full"] if repeat % 2 else ["full", "reuse"])
            for key in trial["order"]:
                trial[key] = arm(model, decode, meta, case, key == "reuse")
                print(name, repeat, key, trial[key]["wall_ms"], flush=True)
            diff = differences(trial["full"], trial["reuse"])
            trial["selected"] = "reuse" if case["hit"] and not diff else "full"
            case["trials"].append(trial)
            print("differences", diff, flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--mode", choices=["native", "compact"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--hits-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.limit < 1 or args.out.exists():
        parser.error("use positive counts and a fresh output")
    if args.device == "cpu":
        os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
                          ROCR_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void")
    elif (not args.model or not args.model.is_dir()
          or not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
          or "," in os.environ["CUDA_VISIBLE_DEVICES"]):
        parser.error("assign a single GPU and a local checkpoint")
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", RAYON_NUM_THREADS="1", BLIS_NUM_THREADS="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    flag = "TRANSFORMERS_SDPA_FORCE_GQA"
    if args.mode == "compact":
        os.environ[flag] = "1"
    else:
        os.environ.pop(flag, None)
    import torch
    model, decode, meta = prepare(args)
    with torch.inference_mode():
        data = measure(args, model, decode, meta)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
