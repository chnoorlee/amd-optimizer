"""Measure or verify the optional staged loader. No second model on device."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from verify import base, check_memory, check_storage, reference, sources

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def hashes():
    return {**sources(), "staged11.py": base.file_hash(base.PACKAGE / "staged11.py"),
            "stage.py": base.file_hash(Path(__file__))}


def check(data):
    base.fields(data, model=base.MODEL, custom="single", sources=hashes(),
                embedding_bytes=152064 * 3584 * 2, graph=False, compile=False)
    base.check(check_storage(data) == (True, True), "unexpected fusion flags")
    stock = reference()
    count = check_memory(data, stock)
    for trial in data["memory"]["trials"]:
        key = trial["task"], trial["new_tokens"]
        base.fields(trial, logits_sha256=stock[key][1])
    print("Staged memory and stock logits OK:", count, data["memory"]["setup"])


def collect(args):
    import torch
    from amd_optimizer import chat
    from amd_optimizer.bench11 import candidate, sample_memory, save
    from amd_optimizer.qwen_bench8 import _config
    from amd_optimizer.staged11 import load_staged

    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        plan, tok, device, meta, hf = load_staged(args)
        memory = sample_memory(plan, tok, "single")
        prompts = dict(chat.requests())
        for trial in memory["trials"]:
            n = trial["new_tokens"]
            config = _config(plan.model, tok, n)
            row, logits = candidate(plan, tok, config, prompts[trial["task"]], inspect=True)
            if logits.shape != (n, 152064) or logits.dtype != torch.float32 or any(
                row[k] != trial["row"][k] for k in ("input_length", "ids", "text")
            ):
                raise ValueError("inconsistent staged output")
            trial["logits_sha256"] = chat._digest(logits)
            del logits
        data = dict(
            model=meta, device=device, transformers=hf, sources=hashes(), card=os.getenv("CARD"),
            visible=hashlib.sha256(os.getenv("CUDA_VISIBLE_DEVICES", "").encode()).hexdigest(),
            graph=False, compile=False, custom="single", storage=plan.storage,
            checked=plan.checked, checked_bytes=plan.checked_bytes, memory=memory,
            embedding_bytes=plan.model.model.embed_tokens.weight.nbytes,
            long_gate=plan.prefill.long_gate, long_down=plan.prefill.long_down,
        )
        save(args.out, data)
        check(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cuda", "rocm"], default="cuda")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model is None:
        check(json.loads(args.out.read_text(encoding="utf-8")))
    else:
        collect(args)
