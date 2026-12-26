"""Isolate the two 2033-token kernels on the same already converted model."""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from amd_optimizer import chat
from amd_optimizer.bench11 import candidate, load_plan, save, sources
from amd_optimizer.qwen_bench8 import _config, _profile

# Each tuple is (new Gate-Up, new Down). False means v9 Gate-Up or native Down.
SWITCHES = {
    "gate": ((False, False), (True, False)),
    "down": ((True, False), (True, True)),
    "both": ((False, False), (True, True)),
}


@torch.inference_mode()
def run(args):
    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    plan, tokenizer, device, model, hf = load_plan(args, "fast")
    prompt = dict(chat.requests())["logs"]
    args.out.mkdir(exist_ok=True, parents=True)
    meta = dict(
        model=model, device=device, transformers=hf, sources=sources(),
        card=os.getenv("CARD"), custom="fast", graph=False, compile=False,
        checked=plan.checked, checked_bytes=plan.checked_bytes, storage=plan.storage,
        runner=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    )

    def request(text, custom, *, inspect=False):
        plan.prefill.long_gate, plan.prefill.long_down = switches[int(custom)]
        return candidate(plan, tokenizer, config, text, inspect=inspect)

    for i, n in enumerate((1, 24, 48)):
        config = _config(plan.model, tokenizer, n)
        labels = list(SWITCHES)
        for j, label in enumerate(labels[i:] + labels[:i]):
            switches = SWITCHES[label]
            seed = 11200 + 10 * i + j
            print("start", label, n, flush=True)
            case = chat._case(request, "logs", prompt, 12, seed, require_exact=True)
            save(args.out / f"{label}{n}.json", dict(
                **meta, switches=switches, new_tokens=n, seed=seed, pairs=12, case=case
            ))
    # Trace separately after timing. The two arms share all decode kernels.
    config = _config(plan.model, tokenizer, 8)
    switches = SWITCHES["both"]
    profile = list(_profile(request))
    save(args.out / "profile.json", dict(**meta, new_tokens=8, switches=switches, cases=profile))
    if not all(case["valid"] for case in profile):
        raise RuntimeError("invalid trace")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--backend", choices=("cuda", "rocm"), default="cuda")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
