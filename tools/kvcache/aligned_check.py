"""CPU-only diagnostic. Reuse just position zero and compare two causal SDPA shapes."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from .cross_check import snapshot
from .turn_bench import digest, forward, prepare, prior_hashes
from .turn_report import differences, verify


def save_first(cache):
    from amd_optimizer.kvcache_pack import pack

    return [(pack(layer.keys[:, :, :1]), pack(layer.values[:, :, :1]))
            for layer in cache.layers]


def restore_first(config, saved):
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=config)
    if len(saved) != len(cache.layers):
        raise ValueError("incomplete seed")
    for i, (key, value) in enumerate(saved):
        cache.update(key.restore(), value.restore(), i)
    return cache


def aligned_prefill(model, cache, suffix):
    """Single CPU request, no padding or sliding windows in the original prompt.

    Position zero already has a key and value at every layer. A dummy query
    restores the square causal attention problem. Its result is discarded
    before the output projection, so it never enters a residual or the cache.
    """
    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    if (not suffix or model.training or torch.is_grad_enabled()
            or model.config.model_type != "qwen2" or model.config._attn_implementation != "sdpa"
            or model.model.has_sliding_layers or len(cache.layers) != len(model.model.layers)
            or any(layer.get_seq_length() != 1 for layer in cache.layers)):
        raise ValueError("expected one cached position and a full-attention Qwen2 suffix")
    end = len(suffix) + 1
    x = model.model.embed_tokens(torch.tensor([suffix], device="cpu"))
    cos, sin = model.model.rotary_emb(x, torch.arange(1, end, device="cpu")[None])
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        shape = (1, len(suffix), -1, attn.head_dim)
        q = attn.q_proj(h).view(shape).transpose(1, 2)
        k = attn.k_proj(h).view(shape).transpose(1, 2)
        v = attn.v_proj(h).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k, v = cache.update(k, v, i)
        q = torch.cat((torch.zeros_like(q[:, :, :1]), q), dim=2)
        out, _ = sdpa_attention_forward(attn, q, k, v, attention_mask=None,
                                        scaling=attn.scaling, is_causal=True)
        x = x + attn.o_proj(out[:, 1:].reshape(1, len(suffix), -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.lm_head(model.model.norm(x)[:, -1:])[0, -1]


def generate(model, decode, meta, case, saved, hashes, aligned):
    cache = restore_first(model.config, saved)
    if snapshot(cache, meta, 1) != hashes or case["prompt"][:len(meta["seed"])] != meta["seed"]:
        raise ValueError("wrong prefix")
    suffix = case["prompt"][1:]
    result = dict(ids=[], logits=[], kv=[])
    for step in range(case["limit"]):
        end = len(case["prompt"]) + step
        if step:
            row = forward(model, cache, [result["ids"][-1]], end - 1, "cpu")
        elif aligned:
            row = aligned_prefill(model, cache, suffix)
        else:
            row = forward(model, cache, suffix, 1, "cpu")
        if any(layer.get_seq_length() != end for layer in cache.layers):
            raise ValueError("incorrect cache length")
        result["logits"].append(digest(row, (meta["vocab"],)))
        result["kv"].append(snapshot(cache, meta, end))
        token = row.argmax().item()
        result["ids"].append(token)
        if token in meta["eos"]:
            break
    result["text"] = decode(result["ids"])
    diff = differences(case["trials"][0]["full"], result)
    result.update(differences=diff, selected="full" if diff else "candidate")
    return result


def compare(model, decode, data):
    from transformers.cache_utils import DynamicCache

    meta = data["meta"]
    cache = DynamicCache(config=model.config)
    first = forward(model, cache, meta["seed"], 0, "cpu")
    if (prior_hashes(first, cache, meta) != meta["prior_hashes"]
            or first.argmax().item() != meta["prior_id"]):
        raise ValueError("previous turn changed")
    hashes = snapshot(cache, meta, 1)
    saved = save_first(cache)
    del cache, first
    cases = {}
    for case in data["cases"]:
        if case["hit"]:
            rows = cases[case["name"]] = {}
            for name in ("ordinary", "aligned"):
                row = generate(model, decode, meta, case, saved, hashes, name == "aligned")
                rows[name] = row
                print(case["name"], name, row["differences"], flush=True)
    sizes = [t.nbytes for pair in saved for t in pair]
    return dict(reused_positions=1, hashes=hashes, cases=cases, sizes=sizes,
                payload_bytes=sum(sizes))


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
    raw = (args.evidence / "native.json").read_bytes()
    data = json.loads(raw)
    verify(data, json.loads((args.evidence / "compact.json").read_bytes()))
    args.device = "cpu"
    import torch
    model, decode, meta = prepare(args)
    if (any(t.dtype != torch.bfloat16 or t.device.type != "cpu" for t in model.parameters())
            or any(data["meta"][k] != v for k, v in meta.items() if k != "hardware")):
        raise ValueError("model or environment changed")
    with torch.inference_mode():
        doc = compare(model, decode, data)
    doc.update(raw_sha256=hashlib.sha256(raw).hexdigest(), mode="native")
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(doc, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
