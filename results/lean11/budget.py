"""Run native and single in separate processes on one GPU, then compare on CPU.

This path checks memory and answers. It is deliberately not a paired speed test.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def collect(args):
    import gc
    import torch
    from amd_optimizer import chat, qwen
    from amd_optimizer.bench11 import candidate, load_plan, save, sources
    from amd_optimizer.qwen_bench8 import _config, _one
    from amd_optimizer.qwen_decode8 import DecodePlan

    def snapshot():
        torch.cuda.synchronize()
        return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved())

    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        if args.mode == "single":
            plan, tokenizer, device, meta, hf = load_plan(args, "single")
        else:
            model, tokenizer, device, meta, hf = qwen.load_model(args)
            plan = DecodePlan(model, "lean_dispatch")
        report = dict(
            model=meta, device=device, transformers=hf, mode=args.mode, sources=sources(),
            card=os.getenv("CARD"), setup=snapshot(), trials=[],
            runner=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        )
        if args.mode == "single":
            report.update(checked=plan.checked, checked_bytes=plan.checked_bytes, storage=plan.storage,
                          long_gate=plan.prefill.long_gate, long_down=plan.prefill.long_down)
        for task, text in chat.requests():
            for n in (1, 24, 48):
                config = _config(plan.model, tokenizer, n)

                def request(inspect):
                    if args.mode == "single":
                        return candidate(plan, tokenizer, config, text, inspect=inspect)
                    return _one(plan.model, tokenizer, plan, config, text, inspect=inspect, stock=True)

                warm, logits = request(True)
                if logits.dtype != torch.float32 or tuple(logits.shape) != (n, 152064):
                    raise ValueError("unexpected raw logits")
                digest = chat._digest(logits)
                del logits
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                row = request(False)
                memory = snapshot()
                if any(row[k] != warm[k] for k in ("ids", "text", "input_length")):
                    raise ValueError("warmup and measured output differ")
                report["trials"].append(dict(task=task, n=n, row=row, memory=memory, logits=digest))
        args.out.mkdir(parents=True, exist_ok=True)
        save(args.out / f"{args.mode}.json", report)


def compare(folder):
    from verify import base, check_snapshot, check_storage, sources

    outputs = {}
    for mode in ("stock", "single"):
        data = json.loads((folder / f"{mode}.json").read_text(encoding="utf-8"))
        base.fields(data, mode=mode, sources=sources(), runner=base.file_hash(Path(__file__)))
        if mode == "stock":
            ref = data
        else:
            for key in ("model", "device", "transformers", "card"):
                base.fields(data, **{key: ref[key]})
            base.check(check_storage(data) == (True, True), "unexpected fusion switches")
        check_snapshot(data["setup"])
        jobs = [(task, n) for task in base.TASKS for n in (1, 24, 48)]
        for (task, n), item in zip(jobs, data["trials"], strict=True):
            base.fields(item, task=task, n=n)
            m = base.TASKS[task][0]
            variant = "stock" if mode == "stock" else ("all9" if m == 2033 else "packed")
            output = base.row_check(item["row"], variant, m, n)
            check_snapshot(item["memory"])
            base.check(base.digest(item["logits"]), "bad logit digest")
            value = (output, item["logits"])
            base.check(outputs.setdefault((task, n), value) == value, f"mismatch {task} {n}")
        peak = max(t["memory"]["peak_allocated"] for t in data["trials"])
        print(mode, "setup allocated, setup peak, request peak (GiB):",
              *(round(v / 2**30, 4) for v in (
                  data["setup"]["allocated"], data["setup"]["peak_allocated"], peak)))
    print("9/9 matching token sequences, texts and raw logit digests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stock", "single", "compare"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "rocm"), default="cuda")
    args = parser.parse_args()
    if args.mode == "compare":
        compare(args.out)
    elif args.model is None:
        parser.error("--model required for collection")
    else:
        collect(args)
