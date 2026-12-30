"""Replay the first decoder block from an already verified local 7B run on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

from .run import CONFIG, WEIGHTS


def load_block(path):
    import torch
    from safetensors import safe_open
    from transformers import Qwen2Config, Qwen2Model
    from amd_optimizer.qwen import _digest

    if _digest([path / "config.json"]) != CONFIG:
        raise ValueError("config mismatch")
    config = Qwen2Config.from_pretrained(path, local_files_only=True)
    config.num_hidden_layers = 1
    config.layer_types = config.layer_types[:1]
    config.vocab_size = 1  # use external embeddings
    config._attn_implementation = "sdpa"
    # Match the checkpoint loader. A blanket .bfloat16() also rounds RoPE frequencies.
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = Qwen2Model(config).eval()
    finally:
        torch.set_default_dtype(original)
    prefix = "model.layers.0."
    raw = (path / "model.safetensors.index.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028":
        raise ValueError("unexpected checkpoint index")
    shard = path / "model-00001-of-00004.safetensors"
    with shard.open("rb") as stream:
        sha = hashlib.sha256()
        while chunk := stream.read(8 << 20):
            sha.update(chunk)
    if sha.hexdigest() != "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7":
        raise ValueError("unexpected first shard")
    index = json.loads(raw)["weight_map"]

    def tensor(key):
        name = index[key]
        if name != shard.name:
            raise ValueError("invalid shard name")
        with safe_open(path / name, framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    block = model.layers[0]
    state = {k: tensor(prefix + k) for k in block.state_dict()}
    block.load_state_dict(state, strict=True, assign=True)
    embed = tensor("model.embed_tokens.weight")
    if any(t.dtype != torch.bfloat16 for t in (embed, *state.values())):
        raise ValueError("expected BF16 weights")
    return model, embed


def replay(model, embed, prompt, cut, tail, limit):
    import torch
    from transformers.cache_utils import DynamicCache
    from amd_optimizer.kvcache_tail import new_tail

    cache = (new_tail(model.config, len(prompt) + limit - 1) if tail
             else DynamicCache(config=model.config))
    data, handles = {}, []
    block = model.layers[0]

    def capture(name, x):
        data.setdefault(name, []).append(x.detach().clone())

    handles.append(block.register_forward_hook(
        lambda m, a, out: capture("block.output", out if torch.is_tensor(out) else out[0])))
    for name in ("input_layernorm", "self_attn.q_proj", "self_attn.k_proj",
                 "self_attn.v_proj", "self_attn.o_proj", "post_attention_layernorm",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        module = block.get_submodule(name)
        if name in ("self_attn.o_proj", "mlp.down_proj"):
            handles.append(module.register_forward_pre_hook(
                lambda m, a, key=name: capture(key + ".input", a[0])))
        handles.append(module.register_forward_hook(
            lambda m, a, out, key=name: capture(key, out)))
    try:
        start = 0
        for end in ([cut] if cut else []) + [len(prompt)]:
            model(inputs_embeds=embed[prompt[start:end]][None],
                  attention_mask=torch.ones((1, end), dtype=torch.long),
                  position_ids=torch.arange(start, end)[None], cache=cache, use_cache=True)
            start = end
    finally:
        for hook in handles:
            hook.remove()
    return {key: torch.cat(parts, dim=1) for key, parts in data.items()}, cache.layers[0]


def compare(full, actual):
    import torch

    rows = {}
    for name, reference in full.items():
        if (reference.shape != actual[name].shape or any(
                t.dtype != torch.bfloat16 or not torch.isfinite(t).all()
                for t in (reference, actual[name]))):
            raise ValueError("incompatible activations")
        a = reference.contiguous().view(torch.int16)
        b = actual[name].contiguous().view(torch.int16)
        rows[name] = (a != b).sum(dim=-1)[0].tolist()
    return rows


def run(args, raw, doc):
    import torch
    import transformers
    from .turn_bench import digest

    profile = dict(weights=WEIGHTS, device="cpu", python=platform.python_version(),
                   torch=str(torch.__version__), transformers=transformers.__version__,
                   dtype="bfloat16", attention="sdpa", threads=torch.get_num_threads())
    if any(doc["meta"][k] != v for k, v in profile.items()):
        raise ValueError("expected a matching CPU Qwen2.5 7B environment")
    model, embed = load_block(args.model)
    result = {}
    for case in doc["cases"]:
        if not case["hit"]:
            continue
        prompt = case["prompt"]
        full, layer = replay(model, embed, prompt, 0, False, case["limit"])
        shape = (1, 4, len(prompt), 128)
        hashes = [digest(t, shape) for t in (layer.keys, layer.values)]
        if hashes != case["trials"][0]["full"]["kv"][0][:2]:
            raise ValueError("fixture differs at first-layer K/V")
        trials = {}
        dynamic = None
        for name, cut, tail in (("full_tail", 0, True), ("dynamic", case["hit"], False),
                                ("tail", case["hit"], True), ("one_less", case["hit"] - 1, True)):
            sample, kv = replay(model, embed, prompt, cut, tail, case["limit"])
            pair = [digest(t, shape) for t in (kv.keys, kv.values)]
            if name != "one_less":
                which = "full" if not cut else "reuse"
                if pair != case["trials"][0][which]["kv"][0][:2]:
                    raise ValueError(f"{name} differs at first-layer K/V")
            if name == "dynamic":
                dynamic = sample
            if name == "tail":
                trials["tail_vs_dynamic"] = compare(dynamic, sample)
            trials[name] = compare(full, sample)
        result[case["name"]] = trials
    return dict(raw_sha256=hashlib.sha256(raw).hexdigest(),
                mode=doc["mode"], changed_elements_by_token=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                      NVIDIA_VISIBLE_DEVICES="void", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    raw = args.raw.read_bytes()
    doc = json.loads(raw)
    mode = doc["mode"]
    if mode == "compact":
        os.environ["TRANSFORMERS_SDPA_FORCE_GQA"] = "1"
    elif mode == "native":
        os.environ.pop("TRANSFORMERS_SDPA_FORCE_GQA", None)
    else:
        parser.error("unrecognized mode")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        result = run(args, raw, doc)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
