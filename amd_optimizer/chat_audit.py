"""Verify recorded Qwen chat pairs, including exact output and operator counts."""

import argparse
import glob
import json
import math
from pathlib import Path
import random
import re

from .chat import requests
from .eager_audit import _ids, _require
from .paired import _gain, summarize

_QWEN_7B = dict(architecture="Qwen2ForCausalLM", layers=28, hidden=3584, inner=18944)
_VARIANTS_V2 = ("exact_mean", "direct", "square", "dispatch", "lean", "lean_dispatch")
_MLP_V4 = ("mlp", "gemv", "decode", "qkv")
_GATEUP_V5 = ("gateup", "fused")
_PROJECTION_V6 = ("down", "residual", "stream")
_GATEUP_VARIANTS = (*_GATEUP_V5, *_PROJECTION_V6)
_GEMVS_PER_DECODE = {"gemv": 2, "decode": 1, "qkv": 1, **dict.fromkeys(_GATEUP_VARIANTS, 1)}
_MLP_VARIANTS = (*_MLP_V4, *_GATEUP_VARIANTS)
_TARGET_VARIANTS = ("direct", "lean", *_MLP_VARIANTS)


def _counts(p, layers, custom):
    tokens, variant = p["new_tokens"], p["variant"]
    fused = custom and variant not in ("dispatch", "lean_dispatch")
    expected = dict(
        rope_calls=layers * tokens if fused else 0,
        norm_calls=(2 * layers + 1) * tokens if fused else 0,
    )
    if p["revision"] >= 2:
        expected.update(
            layer_calls=layers * tokens if custom and variant != "exact_mean" else 0,
            square_calls=layers * tokens if custom and variant == "square" else 0,
        )
    if p["revision"] >= 3:
        lean = custom and variant in ("lean", "lean_dispatch", *_MLP_VARIANTS)
        expected["decode_calls"] = layers * (tokens - 1) if lean else 0
    if p["revision"] >= 4:
        per_decode = _GEMVS_PER_DECODE.get(variant, 0)
        expected.update(
            swiglu_calls=layers * tokens if custom and variant in _MLP_VARIANTS else 0,
            gemv_calls=per_decode * expected["decode_calls"],
        )
    if p["revision"] >= 5:
        # The joint kernel replaces only decode activations. Prefill still
        # calls the standalone SwiGLU once per layer.
        joint = custom and variant in _GATEUP_VARIANTS
        ordered_norm = custom and variant in ("fused", *_PROJECTION_V6)
        if joint:
            expected["swiglu_calls"] = layers
        expected.update(
            gateup_calls=expected["decode_calls"] if joint else 0,
            norm7_calls=(2 * layers + 1) * (tokens - 1) if ordered_norm else 0,
        )
    if p["revision"] >= 6:
        down = expected["decode_calls"] if variant in _PROJECTION_V6 else 0
        expected.update(down_calls=down, out_calls=down if variant != "down" else 0)
    return expected


def _check_counts(row, expected):
    _require(("decode_calls" in row) == ("decode_calls" in expected), "decode count schema")
    for key in (
        "swiglu_calls",
        "gemv_calls",
        "gateup_calls",
        "norm7_calls",
        "down_calls",
        "out_calls",
    ):
        _require((key in row) == (key in expected), f"{key} schema")
    for key, count in expected.items():
        _require(type(row[key]) is int and row[key] == count, key)


def _hashes_match(case):
    hashes = case["logits_sha256"]
    _require(isinstance(hashes, list) and len(hashes) == 2, "hash pair")
    _require(all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes), "logits SHA256")
    return hashes[0] == hashes[1]


def _check_timed_outputs(case, variant, valid):
    # Strict runs abort before writing timings for a divergent trajectory.
    if variant in _MLP_VARIANTS:
        _require(valid and _hashes_match(case), "strict output match")


def _exact(reference, replacement, errors):
    if any(reference[k] != replacement[k] for k in ("ids", "text", "input_length")):
        _require(errors is None, "logits for diverging trajectories")
        return False
    _require(isinstance(errors, dict), "logits")
    if errors.get("reason") == "nonfinite logits":
        _require(errors["valid"] is False, "nonfinite logits")
        return False
    rel, peak, absolute = (errors[k] for k in ("max_relative_l2", "max_peak_ratio", "max_abs"))
    _require(
        all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in (rel, peak, absolute)),
        "logit errors",
    )
    _require(errors["valid"] is (rel <= 0.016 and peak <= 0.032), "logit validity")
    _require(absolute != 0 or rel == peak == 0, "exact logits")
    return absolute == 0


def _case(case, p, layers, seed):
    rows = case["samples"]
    _require(isinstance(rows, list) and len(rows) == p["pairs"], "pair count")
    order = ["native", "custom"] * (len(rows) // 2)
    random.Random(seed).shuffle(order)
    _require([s["first"] for s in rows] == order, "pair order")
    ref, alt = case["reference"], case["replacement"]
    matched = True
    for name, warmup in (("native", ref), ("custom", alt)):
        _ids(warmup["ids"], p["new_tokens"])
        if p["variant"] in _MLP_VARIANTS:
            _require(all(i < 152064 for i in warmup["ids"]), "7B token ID outside vocabulary")
        _require(isinstance(warmup["text"], str), "decoded text")
        length, ms = warmup["input_length"], warmup["total_ms"]
        _require(type(length) is int and length > 0, "input length")
        _require(type(ms) in (float, int) and math.isfinite(ms) and ms > 0, "warmup time")
        counts = _counts(p, layers, name == "custom")
        for run in [warmup, *(s[name] for s in rows)]:
            _check_counts(run, counts)
        for s in rows:
            _require(type(s[name]["matched"]) is bool, "output match")
            matched &= s[name]["matched"]
    valid = _exact(ref, alt, case["logits"]) and matched
    _check_timed_outputs(case, p["variant"], valid)
    stats = summarize(
        [
            dict(first=s["first"], native=s["native"]["total_ms"], custom=s["custom"]["total_ms"])
            for s in rows
        ]
    )
    _require(case["timing"] == stats and case["timing"]["stable"] is stats["stable"], "timing")
    _require(case["valid"] is valid, "validity")
    _require(case["accepted"] is (valid and stats["stable"]), "acceptance")


def verify(report):
    """Recompute recorded decisions. Return False for a consistent rejection."""
    try:
        _require(report["mode"] == "qwen2_chat_pairs" and report["complete"] is True, "report")
        p, model, cases = report["protocol"], report["model"], report["cases"]
        fixed = dict(
            backend="model.generate",
            precision="bf16",
            batch=1,
            cache="dynamic",
            attention="sdpa",
            graph=False,
            compile=False,
            warmup=1,
            include_patch=True,
            include_text=True,
            greedy=True,
        )
        for key, value in fixed.items():
            _require(type(p[key]) is type(value) and p[key] == value, key)
        rev = p["revision"]
        _require(type(rev) is int and rev in (1, 2, 3, 4, 5, 6), "revision")
        variants = ("exact_mean",) if rev == 1 else _VARIANTS_V2
        if rev >= 4:
            variants += _MLP_V4
        if rev >= 5:
            variants += _GATEUP_V5
        if rev >= 6:
            variants += _PROJECTION_V6
        _require(p["variant"] in variants, "variant")
        _require(report["device"]["backend"] in ("cuda", "rocm"), "device")
        for key in ("weights_sha256", "config_sha256"):
            _require(re.fullmatch("[0-9a-f]{64}", model[key]), key)
        _require(type(model["layers"]) is int and model["layers"] > 0, "layers")
        if rev >= 2 and p["variant"] != "exact_mean":
            for key, value in _QWEN_7B.items():
                _require(type(model[key]) is type(value) and model[key] == value, key)
        _require(type(p["seed"]) is int, "seed")
        _require(type(p["new_tokens"]) is int and p["new_tokens"] >= 2, "new_tokens")
        _require(type(p["pairs"]) is int and p["pairs"] >= 10 and not p["pairs"] % 2, "pairs")
        _require([(c["task"], c["prompt"]) for c in cases] == list(requests()), "chat prompts")
        for i, case in enumerate(cases):
            _case(case, p, model["layers"], p["seed"] + i)
        accepted = all(c["accepted"] for c in cases)
        _require(report["all_accepted"] is accepted, "all_accepted")
        return accepted
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"malformed chat report ({exc})") from exc


def _same_environment(report, first, *, require_runtime=False):
    device, base = report["device"], first["device"]
    for current, reference, keys in (
        (report, first, ("transformers", "kernels")),
        (device, base, ("backend", "name", "arch", "torch", "triton", "runtime")),
    ):
        for key in keys:
            if (
                not require_runtime
                and key in ("torch", "triton", "runtime")
                and key not in current
                and key not in reference
            ):
                continue
            value = current.get(key)
            _require(isinstance(value, str) and value.strip() and value == reference.get(key), key)


def _target_7b(reports, *, threshold=20):
    """Compare verified replicas of one optimization at one generation length."""
    seeds = {r["protocol"]["seed"] for r in reports}
    _require(len(seeds) == len(reports) >= 2, "at least two runs with distinct seeds")
    first = reports[0]
    _require(first["protocol"]["variant"] in _TARGET_VARIANTS, "unsupported target variant")
    for report in reports:
        p = report["protocol"]
        _require(p["revision"] == first["protocol"]["revision"], "revision")
        _require(p["variant"] == first["protocol"]["variant"], "variant")
        _require(p["new_tokens"] == first["protocol"]["new_tokens"], "new_tokens")
        _same_environment(report, first, require_runtime=threshold >= 30)
        for key in ("weights_sha256", "config_sha256"):
            _require(report["model"][key] == first["model"][key], key)
        for case, base in zip(report["cases"], first["cases"]):
            for key in ("ids", "text", "input_length"):
                _require(case["reference"][key] == base["reference"][key], f"reference {key}")
            if p["variant"] in _MLP_VARIANTS:
                _require(case["logits_sha256"] == base["logits_sha256"], "reference logits SHA256")
    cases = [c for r in reports for c in r["cases"]]
    median = min(c["timing"]["median_gain_pct"] for c in cases)
    lower = min(c["timing"]["ci_low_pct"] for c in cases)
    gains = [
        _gain(s["native"]["total_ms"], s["custom"]["total_ms"]) for c in cases for s in c["samples"]
    ]
    print(
        f"minimum paired median={median:.4f}% minimum CI lower={lower:.4f}% "
        f"wins={sum(g > 0 for g in gains)}/{len(gains)} "
        f"pairs >={threshold}%={sum(g >= threshold for g in gains)}/{len(gains)}"
    )
    return median >= threshold and lower >= threshold and all(c["timing"]["stable"] for c in cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+")
    parser.add_argument(
        "--target-7b",
        action="store_true",
        help=f"require matching {'/'.join(_TARGET_VARIANTS)} replicas and >=20%% median and lower CI per case",
    )
    args = parser.parse_args(argv)
    reports = []
    failed = False
    for pattern in args.reports:
        for name in glob.glob(pattern) or [pattern]:
            try:
                report = json.loads(Path(name).read_bytes())
                ok = verify(report)
                print(name, "accepted" if ok else "rejected")
                failed |= not ok
                if args.target_7b:
                    reports.append(report)
            except (OSError, ValueError) as exc:
                print(name, "invalid", exc)
                failed = True
    if args.target_7b and not failed:
        try:
            failed = not _target_7b(reports)
            print("7B target", "rejected" if failed else "accepted")
        except ValueError as exc:
            print("7B target invalid", exc)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
