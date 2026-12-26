"""Recheck recorded eager comparisons from raw pairs without rerunning inference."""

import argparse
import glob
import json
import math
from pathlib import Path
import re

from .eager import analyze, schedule
from .qwen_ops import VARIANTS


def _require(ok, field):
    if not ok:
        raise ValueError(f"inconsistent or missing {field}")


def _ids(ids, count):
    _require(
        isinstance(ids, list) and len(ids) == count and all(type(i) is int and i >= 0 for i in ids),
        "token IDs",
    )


def _quality(q, native, count, limit):
    _ids(native, count)
    _ids(q["greedy_ids"], count)
    matches = sum(a == b for a, b in zip(native, q["greedy_ids"]))
    _require(
        q["greedy_matches"] == matches and q["greedy_agreement"] == matches / count, "agreement"
    )
    logits = q["logits"]
    _require(isinstance(logits, dict), "logits")
    if logits.get("reason") == "nonfinite logits":
        valid = False
    else:
        rel, peak, absolute = (logits[k] for k in ("max_relative_l2", "max_peak_ratio", "max_abs"))
        _require(
            all(
                type(x) in (int, float) and math.isfinite(x) and x >= 0
                for x in (rel, peak, absolute)
            ),
            "logit errors",
        )
        _require(absolute != 0 or (rel == peak == 0 and matches == count), "exact logits")
        valid = rel <= limit and peak <= 2 * limit
    _require(logits["valid"] is valid and q["valid"] is (valid and matches == count), "quality")


def _case(case, p, layers):
    size, count, variant = case["length"], p["new_tokens"], p["variant"]
    _require(case["restored"] is True, "restored state")
    inputs, refs, quality = case["input_ids"], case["native_ids"], case["quality"]
    _require(len(inputs) == len(refs) == len(quality) == 3, "prompt count")
    for prompt, native, q in zip(inputs, refs, quality):
        _ids(prompt, size)
        _quality(q, native, count, 0.016 if p["precision"] == "bf16" else 0.002)
    _require(len(set(map(tuple, inputs))) == 3, "distinct prompts")

    rows = case["samples"]
    _require(type(p["pairs"]) is int and len(rows) == p["pairs"], "pair count")
    order = [(row["prompt"], row["first"]) for row in rows]
    _require(order == schedule(len(rows), p["seed"] + size), "pair order")
    rope = layers * count if variant in ("rope", "both", "exact_mean") else 0
    norm = (2 * layers + 1) * count if variant != "rope" else 0
    for row in rows:
        for name, calls in (("native", (0, 0)), ("custom", (rope, norm))):
            run = row[name]
            observed = (run["rope_calls"], run["norm_calls"])
            _require(all(type(x) is int for x in observed) and observed == calls, "operator counts")
            _require(type(run["matched"]) is bool, "timed token check")
            total, first = run["total_ms"], run["ttft_ms"]
            _require(0 < first < total, "timing")
            _require(
                math.isclose(run["decode_tokens_s"], 1000 * (count - 1) / (total - first)),
                "decode rate",
            )
    for key, value in analyze(quality, rows).items():
        _require(case[key] == value and type(case[key]) is type(value), key)


def verify(report):
    """Raise ValueError for inconsistent records. Return False for a documented rejection."""
    try:
        _require(report["mode"] == "qwen2_eager_pairs" and report["complete"] is True, "report")
        p, cases, model = report["protocol"], report["cases"], report["model"]
        fixed = dict(
            revision=1,
            graph=False,
            compile=False,
            attention="sdpa",
            batch=1,
            cache="dynamic",
            prompts=3,
            warmup=1,
            synchronized_ttft=True,
        )
        for key, value in fixed.items():
            _require(p[key] == value and type(p[key]) is type(value), key)
        _require(p["precision"] in ("bf16", "fp16") and p["variant"] in VARIANTS, "variant")
        _require(report["device"]["backend"] in ("cuda", "rocm"), "device")
        _require(type(p["seed"]) is int, "seed")
        for key in ("weights_sha256", "config_sha256"):
            _require(re.fullmatch("[a-f0-9]{64}", model[key]), key)
        for key, n in (
            ("layers", model["layers"]),
            ("new_tokens", p["new_tokens"]),
            ("panel", p["panel"]),
        ):
            _require(type(n) is int and n >= (2 if key == "new_tokens" else 1), key)
        lengths = p["lengths"]
        _require(
            lengths
            and len(set(lengths)) == len(lengths)
            and all(type(n) is int and n >= 64 for n in lengths)
            and lengths == [c["length"] for c in cases],
            "input lengths",
        )
        for case in cases:
            _case(case, p, model["layers"])
        accepted = all(c["accepted"] for c in cases)
        _require(report["all_accepted"] is accepted, "all_accepted")
        return accepted
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"malformed eager report ({exc})") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+")
    failed = False
    for pattern in parser.parse_args().reports:
        for filename in glob.glob(pattern) or [pattern]:
            try:
                ok = verify(json.loads(Path(filename).read_bytes()))
                print(filename, "accepted" if ok else "rejected")
                failed |= not ok
            except (OSError, ValueError) as exc:
                print(filename, "invalid", exc)
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
