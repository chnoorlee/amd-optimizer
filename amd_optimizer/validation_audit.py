"""Recheck Qwen-7B equivalence, profiler and attribution reports offline."""

import argparse
import glob
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re

from .chat import requests
from .chat_audit import (
    _GATEUP_V5,
    _GATEUP_VARIANTS,
    _MLP_V4,
    _PROJECTION_V6,
    _QWEN_7B,
    _check_counts,
    _check_timed_outputs,
    _counts,
    _exact,
    _hashes_match,
    _same_environment,
    _target_7b,
)
from .chat_validation import extra_prompts
from .eager_audit import _ids, _require
from .paired import summarize

_CONTROLS = {
    "direct": ("dispatch",),
    "lean": ("lean_dispatch",),
    "mlp": ("lean",),
    "gemv": ("mlp", "lean", "lean_dispatch"),
    "decode": ("mlp", "lean", "lean_dispatch"),
    "qkv": ("mlp", "lean", "lean_dispatch"),
    "gateup": ("lean_dispatch", "qkv"),
    "fused": ("lean_dispatch", "qkv", "gateup"),
    "down": ("lean_dispatch", "fused"),
    "residual": ("lean_dispatch", "fused", "down"),
    "stream": ("lean_dispatch", "fused", "residual"),
}


def _request(row, r, custom, timed=False):
    variant = r["custom" if custom else "native"]
    p = dict(variant=variant, new_tokens=r["new_tokens"], revision=r.get("revision", 2))
    _check_counts(row, _counts(p, 28, variant != "original"))
    ms = row["total_ms"]
    _require(type(ms) in (float, int) and math.isfinite(ms) and ms > 0, "duration")
    if timed:
        _require(type(row["matched"]) is bool, "output match")
        return row["matched"]
    _ids(row["ids"], p["new_tokens"])
    _require(all(i < 152064 for i in row["ids"]), "vocabulary")
    _require(type(row["input_length"]) is int and row["input_length"] > 0, "input length")
    _require(isinstance(row["text"], str), "text")
    return row


def _equivalence(c, r):
    ref = _request(c["native"], r, False)
    _require(("direct" in c) != ("custom" in c), "equivalence schema")
    alt = _request(c["custom" if "revision" in r else "direct"], r, True)
    _require(c["shape"] == [64, 152064] and all(type(i) is int for i in c["shape"]), "shape")
    _require(c["dtype"] == "torch.float32", "logit dtype")
    same_hash = _hashes_match(c)
    # No comparison is recorded for divergent outputs or tensor formats.
    exact = c["logits"] is not None and _exact(ref, alt, c["logits"]) and same_hash
    _require(c["exact"] is exact, "equivalence")
    return exact


def _profile(c, r, custom):
    _require(c["custom"] is custom and c["prompt"] == next(requests())[1], "profile case")
    row = _request(c["request"], r, custom)
    for key in ("launches", "graph", "ours"):
        _require(isinstance(c[key], dict), key)
        _require(all(type(n) is int and n > 0 for n in c[key].values()), key)
    _require(all(k.startswith("cu") and "launch" in k.lower() for k in c["launches"]), "launches")
    events = c["cuda_events"]
    _require(type(events) is int and events >= 0, "CUDA events")
    if r.get("revision", 2) >= 5:
        _require(events >= sum(c["ours"].values()), "CUDA events below custom kernel count")
    ref = r["cases"][0]["request"]
    same = all(row[k] == ref[k] for k in ("ids", "text", "input_length"))
    graph = c["graph"] or any("graph" in k.lower() for k in c["launches"])
    kernels = dict(
        _rotate="rope_calls",
        _norm7="norm7_calls",
        _swiglu="swiglu_calls",
        _gateup="gateup_calls",
    )
    variant = r["custom"]
    qkv = variant in ("qkv", *_GATEUP_VARIANTS)
    kernels["_qkv" if qkv else "_gemv"] = "gemv_calls"
    expected = {kernel: row[key] for kernel, key in kernels.items() if row.get(key)}
    if custom and variant in _PROJECTION_V6:
        expected["_project"] = row["down_calls"] + row["out_calls"]
        if variant == "stream":
            expected["_stream"] = expected.pop("_gateup")
    standard_norms = row["norm_calls"] - row.get("norm7_calls", 0)
    if standard_norms:
        expected["_norm"] = standard_norms
    passed = bool(same and c["launches"] and events and not graph and c["ours"] == expected)
    _require(c["passed"] is passed, "profile decision")
    return passed


def _attribution(c, r, index):
    ref = _request(c["reference"], r, False)
    alt = _request(c["replacement"], r, True)
    valid = _exact(ref, alt, c["logits"])
    rows = c["samples"]
    order = ["native", "custom"] * 6
    random.Random(r["seed"] + index).shuffle(order)
    _require([s["first"] for s in rows] == order, "pair order")
    raw = []
    for s in rows:
        pair = dict(first=s["first"])
        for name in ("native", "custom"):
            valid &= _request(s[name], r, name == "custom", timed=True)
            pair[name] = s[name]["total_ms"]
        raw.append(pair)
    _check_timed_outputs(c, r["custom"], valid)
    stats = summarize(raw)
    _require(c["timing"] == stats and c["timing"]["stable"] is stats["stable"], "timing")
    _require(c["valid"] is valid and c["accepted"] is (valid and stats["stable"]), "attribution")
    return c["accepted"]


def verify(report):
    """Return False for a consistent rejection or raise ValueError for invalid records."""
    try:
        mode, cases, model = report["mode"], report["cases"], report["model"]
        _require(report["complete"] is True and isinstance(cases, list), "complete report")
        _require(mode in ("equivalence", "profile", "attribution"), "mode")
        _require(report["graph"] is False and report["compile"] is False, "eager mode")
        _require(report["cache"] == "dynamic" and report["precision"] == "bf16", "settings")
        backend = report["device"]["backend"]
        _require(backend == "cuda" or (mode != "profile" and backend == "rocm"), "backend")
        for k, v in _QWEN_7B.items():
            _require(type(model[k]) is type(v) and model[k] == v, k)
        for k in ("weights_sha256", "config_sha256"):
            _require(re.fullmatch("[0-9a-f]{64}", model[k]), k)
        revision = report.get("revision", 2)
        if "revision" in report:
            _require(type(revision) is int and revision in (3, 4, 5, 6), "revision")
        variants = ("direct", "lean")
        if revision >= 4:
            variants += _MLP_V4
        if revision >= 5:
            variants += _GATEUP_V5
        if revision >= 6:
            variants += _PROJECTION_V6
        _require(report["custom"] in variants, "variant")
        controls = _CONTROLS[report["custom"]] if mode == "attribution" else ("original",)
        _require(report["native"] in controls, "native")
        n = report["new_tokens"]
        lengths = (64,) if mode == "equivalence" else (24,)
        if revision >= 4 and mode == "attribution":
            lengths = (24, 48)
        _require(type(n) is int and n in lengths, "new_tokens")
        if mode == "profile":
            _require(len(cases) == 2, "profile count")
            decisions = [_profile(c, report, bool(i)) for i, c in enumerate(cases)]
        else:
            prompts = extra_prompts() if mode == "equivalence" else requests()
            _require([(c["task"], c["prompt"]) for c in cases] == list(prompts), "prompts")
            if mode == "equivalence":
                decisions = [_equivalence(c, report) for c in cases]
            else:
                _require(type(report["pairs"]) is int and report["pairs"] == 12, "pairs")
                _require(type(report["seed"]) is int, "seed")
                decisions = [_attribution(c, report, i) for i, c in enumerate(cases)]
        _require(report["passed"] is all(decisions), "overall decision")
        return report["passed"]
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"malformed validation report ({exc})") from exc


def _attribution_target(reports, *, threshold=20):
    """Apply the same paired rule to verified, matched attribution reports."""
    _require(threshold in (20, 30, 40), "unsupported target")
    series = []
    for r in reports:
        _require(r["mode"] == "attribution" and r.get("revision") in (4, 5, 6), "attribution")
        _require(r["native"] == reports[0]["native"], "different controls")
        if threshold == 30:
            _require(r["revision"] == 5 and r["custom"] in _GATEUP_V5, "rev5 Gate-Up")
        if threshold == 40:
            _require(r["revision"] == 6 and r["custom"] in _PROJECTION_V6, "rev6 Down GEMV")
        if threshold >= 30:
            _require(r["native"] == "lean_dispatch", "expected lean_dispatch control")
            source = r.get("source_sha256")
            _require(
                isinstance(source, str) and re.fullmatch("[0-9a-f]{64}", source),
                "source_sha256",
            )
            _require(source == reports[0]["source_sha256"], "matching source_sha256")
        protocol = dict(
            variant=r["custom"], seed=r["seed"], new_tokens=r["new_tokens"], revision=r["revision"]
        )
        series.append(dict(r, protocol=protocol))
    return _target_7b(series, threshold=threshold)


def _suite_target(reports, *, threshold=30):
    """Require two lengths, independent stock equivalence and a graph-free CUDA profile."""
    _require(threshold in (30, 40), "unsupported suite target")
    revision = 6 if threshold == 40 else 5
    first = reports[0]
    for r in reports:
        _require(r.get("revision") == revision, f"rev{revision} suite")
        _require(r["custom"] == first["custom"], "different variants")
        _require(r.get("source_sha256") == first.get("source_sha256"), "matching source_sha256")
        _same_environment(r, first, require_runtime=True)
        for key in ("weights_sha256", "config_sha256"):
            _require(r["model"][key] == first["model"][key], key)
    profiles = [r for r in reports if r["mode"] == "profile"]
    exact = [r for r in reports if r["mode"] == "equivalence"]
    _require(len(profiles) == len(exact) == 1, "one profile and one equivalence report")
    passed = profiles[0]["passed"] and exact[0]["passed"]
    series = {}
    for length in (24, 48):
        group = [r for r in reports if r["mode"] == "attribution" and r["new_tokens"] == length]
        _require(len(group) >= 2, f"missing {length}-token replicas")
        print(f"{length}-token cases")
        passed &= _attribution_target(group, threshold=threshold)
        series[length] = [c["reference"] for c in group[0]["cases"]]
    profiled = profiles[0]["cases"][0]["request"]
    for key in ("ids", "text", "input_length"):
        _require(profiled[key] == series[24][0][key], f"profile {key}")
    for short, long in zip(series[24], series[48], strict=True):
        _require(short["input_length"] == long["input_length"], "prompt length")
        _require(short["ids"] == long["ids"][:24], "generation prefix")
    return passed


def _historical_source(path, raw):
    """Bind an older report to its source by exact file bytes, never by filename."""
    manifest = path.with_name("fusion_sources.json")
    try:
        records = json.loads(manifest.read_bytes())["reports"]
        return records[sha256(raw).hexdigest()]["source_sha256"]
    except (FileNotFoundError, KeyError, TypeError) as exc:
        raise ValueError(f"missing source_sha256 in {manifest} for this report") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+")
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--target-7b", action="store_true", help="check matched rev4/5/6 attribution runs at 20%%"
    )
    target.add_argument(
        "--target-30",
        action="store_true",
        help="require matching rev5 Gate-Up vs lean_dispatch runs, source_sha256 (inline or via "
        "adjacent fusion_sources.json), runtime tags and >=30%% median and lower CI per case",
    )
    target.add_argument(
        "--suite-30",
        action="store_true",
        help="check both generation lengths, one stock equivalence and one CUDA profile together",
    )
    target.add_argument(
        "--target-40",
        action="store_true",
        help="require matching rev6 Down GEMV vs lean_dispatch runs, source_sha256, "
        "runtime tags and >=40%% median and lower CI per case",
    )
    target.add_argument(
        "--suite-40",
        action="store_true",
        help="apply --target-40 at both lengths, checking stock equivalence and CUDA profile",
    )
    args = parser.parse_args(argv)
    invalid = False
    reports = []
    for pattern in args.reports:
        for name in glob.glob(pattern) or [pattern]:
            try:
                path = Path(name)
                raw = path.read_bytes()
                report = json.loads(raw)
                ok = verify(report)
                if (
                    (args.suite_30 or args.target_30)
                    and report.get("revision") == 5
                    and (args.suite_30 or report["mode"] == "attribution")
                    and "source_sha256" not in report
                ):
                    report["source_sha256"] = _historical_source(path, raw)
                reports.append(report)
                print(
                    name,
                    f"rev{report['revision']}" if "revision" in report else "legacy",
                    "accepted" if ok else "rejected",
                )
            except (OSError, ValueError) as exc:
                print(name, "invalid", exc)
                invalid = True
    failed = invalid or any(not r["passed"] for r in reports)
    # An unstable, well-formed run still contributes its pair counts.
    if (args.suite_30 or args.suite_40) and not invalid:
        try:
            failed |= not _suite_target(reports, threshold=40 if args.suite_40 else 30)
            print("7B suite target", "rejected" if failed else "accepted")
        except ValueError as exc:
            print("7B suite target invalid", exc)
            failed = True
    elif (args.target_7b and not failed) or ((args.target_30 or args.target_40) and not invalid):
        try:
            threshold = 40 if args.target_40 else 30 if args.target_30 else 20
            failed |= not _attribution_target(reports, threshold=threshold)
            print("7B attribution target", "rejected" if failed else "accepted")
        except ValueError as exc:
            print("7B attribution target invalid", exc)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
