"""Checked single-session benchmark. CPU fixture by default, GPU reserved for 00."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time


WEIGHTS = "3d90d023dec1656fac2fdf95d57a3511086f1c164dcde441e4720f63092672d2"
CONFIG = "9a3f59b9adea9843584ccae0748538d5f571b5368487c2a98a1232576d34e320"
GROUPS = ("cold", "extension", "partial", "miss")


def prepare(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(13)
    if args.device == "cpu":
        c = Qwen2Config(hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                        vocab_size=128, num_hidden_layers=2, intermediate_size=64,
                        max_position_embeddings=128, attn_implementation="sdpa")
        model = Qwen2ForCausalLM(c).bfloat16().eval()
        digest = hashlib.sha256()
        for name, t in model.state_dict().items():
            digest.update(name.encode())
            digest.update(t.contiguous().view(torch.uint8).numpy().tobytes())
        weights, name, device = digest.hexdigest(), "tiny-qwen2-seed13", "cpu"
        config_hash = hashlib.sha256(c.to_json_string(use_diff=False).encode()).hexdigest()
        cpuinfo = Path("/proc/cpuinfo")
        hardware = next((s.split(":", 1)[1].strip() for s in cpuinfo.read_text().splitlines()
                         if s.startswith("model name")), "unknown") if cpuinfo.exists() else "unknown"
        template = "raw-ids:one-codepoint-per-id-U+4E00"
        seed, extra, eos = [3, 4, 5, 7], [9], []

        def decode(ids):
            return "".join(chr(0x4E00 + i) for i in ids)
    else:
        from amd_optimizer.qwen import _digest, _weight_digest

        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("expected one assigned BF16 GPU")
        device = "cuda:0"
        hardware = torch.cuda.get_device_name(0)
        config_hash = _digest([args.model / "config.json"])
        if config_hash != CONFIG:
            raise ValueError("wrong Qwen2.5 7B config")
        weights = _weight_digest(args.model)
        if weights != WEIGHTS:
            raise ValueError("wrong Qwen2.5 7B checkpoint")
        name = "Qwen2.5-7B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True,
                                                  trust_remote_code=False)
        template = "raw-ids:" + hashlib.sha256(
            tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
        seed = tokenizer.encode("Explain how a cache works in one sentence.", add_special_tokens=False)
        extra = tokenizer.encode("\nGive one example.", add_special_tokens=False)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        c = model.config
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])

        def decode(ids):
            return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if args.last_only:
        extra = []
    meta = dict(model=name, weights=weights, config_sha256=config_hash, template=template,
                device=device, hardware=hardware,
                python=platform.python_version(), torch=str(torch.__version__),
                transformers=transformers.__version__, threads=torch.get_num_threads(),
                layers=c.num_hidden_layers, heads=c.num_key_value_heads,
                head_dim=c.hidden_size // c.num_attention_heads, max_length=c.max_position_embeddings,
                vocab=c.vocab_size, seed=seed, extra=extra, eos=eos, block_size=4,
                max_bytes=64 << 20, new_tokens=3, repeats=args.repeats)
    return model, decode, meta


def trial(model, decode, m, group, trace):
    from amd_optimizer.kvcache_session import CheckedSession
    from amd_optimizer.kvcache_store import Scope

    scope = Scope("fixture", group, **{k: m[k] for k in
                  ("model", "weights", "template", "device", "layers", "heads",
                   "head_dim", "max_length")})
    session = CheckedSession(model, decode, scope, enabled=True,
                             block_size=m["block_size"], max_bytes=m["max_bytes"])
    prime = None
    prompt = list(m["seed"])
    try:
        if group != "cold":
            prime = session.generate(prompt, max_new_tokens=1, eos_ids=m["eos"], trace=trace)
            prompt += prime["full"]["ids"] + m["extra"]
            if group in ("partial", "miss"):
                i = len(m["seed"]) - 1 if group == "partial" else 0
                prompt[i] = (prompt[i] + 1) % m["vocab"]
        start = time.perf_counter_ns()
        r = session.generate(prompt, max_new_tokens=m["new_tokens"], eos_ids=m["eos"], trace=trace)
        return dict(group=group, trace=trace, checked_ms=(time.perf_counter_ns()-start)/1e6,
                    prime=prime, turn=r)
    finally:
        session.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--last-only", action="store_true",
                        help="append only the last predicted token, no extra input")
    args = parser.parse_args()
    if args.repeats < 1 or args.out.exists():
        parser.error("need positive repeats and an unused output path")
    if args.device == "cpu":
        if args.model is not None:
            parser.error("CPU mode is fixture-only")
        for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
            os.environ[key] = ""
    elif (not args.model or not args.model.is_dir() or
          not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() or
          "," in os.environ["CUDA_VISIBLE_DEVICES"]):
        parser.error("00 must assign one visible GPU and a local checkpoint")
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", RAYON_NUM_THREADS="1", BLIS_NUM_THREADS="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    model, decode, meta = prepare(args)
    # One measured trace per case, followed by timing-only rounds. No JIT/graphs.
    trials = [trial(model, decode, meta, g, i == 0)
              for i in range(args.repeats + 1) for g in GROUPS]
    data = dict(schema="kvcache-checked-v1", meta=meta, trials=trials)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)
        f.write("\n")
    for row in trials:
        print(row["group"], row["trace"], row["turn"]["fallback"], row["turn"]["comparison"])


if __name__ == "__main__":
    main()
