"""Reconcile trace bytes, hashes, fallback decisions and raw samples without torch."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

from .run import CONFIG, WEIGHTS


def require(value, label):
    if not value:
        raise ValueError(label)


def first(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                None if len(a) == len(b) else min(len(a), len(b)))


def positive(n):
    return type(n) in (int, float) and math.isfinite(n) and n > 0


def audit_arm(m, a, prompt_len, new, hit, trace):
    ids, hashes = a["ids"], a["logits_sha256"]
    require(0 < len(ids) <= new and len(ids) == len(hashes)
            and all(type(i) is int and 0 <= i < m["vocab"] for i in ids)
            and not set(ids[:-1]).intersection(m["eos"])
            and (len(ids) == new or ids[-1] in m["eos"]), "tokens or EOS")
    require(all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes)
            and a["logits_shape"] == [len(ids), m["vocab"]]
            and a["logits_dtype"] == "torch.bfloat16" and isinstance(a["text"], str),
            "logits metadata or text")
    if m["device"] == "cpu":
        require(a["text"] == "".join(chr(0x4E00+i) for i in ids), "fixture text mismatch")
    require(a["reused"] == hit and a["prefill"] == prompt_len - hit > 0
            and prompt_len + new <= m["max_length"], "prefix length")
    require(len(a["decode_ms"]) == len(ids)-1 and all(map(positive, a["decode_ms"]))
            and positive(a["ttft_ms"]) and positive(a["turn_ms"])
            and a["turn_ms"] >= a["ttft_ms"] + sum(a["decode_ms"]), "timing")
    length = prompt_len + len(ids) - 1
    peak = audit_bank(m, a, length, hit)
    d = a["dynamic"]
    if not trace:
        require(not d["events"] and a["peak_kv_sampled_bytes"] is None
                and all(d[k] is None for k in ("live_bytes", "peak_bytes",
                                               "reallocations", "copied_bytes")), "trace off")
        return
    layers, heads, width = m["layers"], m["heads"], m["head_dim"]
    unit = heads * width * 4
    live = copied = replaced = 0
    require(len(d["events"]) == layers * len(ids), "missing events")
    for i, e in enumerate(d["events"]):
        step, layer = divmod(i, layers)
        end = prompt_len + step
        start = hit if not step else end - 1
        old = start * unit
        live += (end if not step else 1) * unit
        require(e["layer"] == layer and e["borrowed"] == bool(hit and not step)
                and e["live_bytes"] == live and e["copied_bytes"] == end * unit
                and e["old_copied_bytes"] == old and e["added_bytes"] == end * unit - old
                and e["reallocations"] == (2 if start else 0), "layer accounting")
        for k in ("key", "value"):
            require(e["changed"][k] is (True if start else None), "storage replacement")
            for field, n in (("old", start), ("added", end-start), ("new", end)):
                if not n:
                    require(e[field] is None, "empty cache")
                    continue
                t = e[field][k]
                require(t["shape"] == [1, heads, n, width]
                        and t["valid_bytes"] == n*unit//2
                        and t["storage_bytes"] >= t["valid_bytes"], "KV geometry")
                if field == "new":
                    require(t["storage_bytes"] == t["valid_bytes"], "dynamic storage")
        copied += e["copied_bytes"]
        replaced += e["reallocations"]
    require(d["live_bytes"] == d["peak_bytes"] == live and d["copied_bytes"] == copied
            and d["reallocations"] == replaced, "dynamic totals")
    require(a["peak_kv_sampled_bytes"] == peak, "sampled KV peak")


def audit_bank(m, a, length, hit):
    layers = m["layers"]
    unit = m["heads"] * m["head_dim"] * 4
    live = length * layers * unit
    peak = live
    if a["reason"] != "disabled":
        entry, before, after = (a["bank_" + k] for k in ("entry", "before", "after"))
        for bank in (entry, before, after):
            capacity = min(m["max_length"], math.ceil(bank["length"]/m["block_size"])*m["block_size"])
            require(bank["allocated_tokens"] == capacity
                    and bank["live_bytes"] == capacity * layers * unit
                    and bank["live_bytes"] <= bank["peak_bytes"] <= m["max_bytes"], "bank storage")
        grew = bool(hit and after["allocated_tokens"] > before["allocated_tokens"])
        require(before["peak_bytes"] == entry["peak_bytes"]
                and before["copied_bytes"] == entry["copied_bytes"]
                and before["reallocations"] == entry["reallocations"]
                and after["peak_bytes"] == max(entry["peak_bytes"], after["live_bytes"]
                                              + (before["live_bytes"] if grew else 0)),
                "bank history")
        require(before["length"] == hit and after["length"] == length
                and after["reallocations"] - before["reallocations"] == int(grew)
                and after["copied_bytes"] - before["copied_bytes"] ==
                live - (0 if grew else hit * layers * unit), "bank growth")
        peak = max(entry["live_bytes"], live + after["live_bytes"]
                   + (before["live_bytes"] if grew else 0))
    return peak


def audit_turn(m, r, prompt, new, group, trace):
    a, b, c = r["full"], r["reuse"], r["comparison"]
    require(r["prompt"] == prompt and a["reason"] == "disabled", "prompt or reference")
    audit_arm(m, a, len(prompt), new, 0, trace)
    if b is None:
        require(c is None and r["selected"] == "full"
                and r["fallback"] in ("capacity", "nonfinite"), "unavailable candidate")
        return False
    n = len(m["seed"])
    common = {"extension": n, "partial": n-1, "miss": 0, "cold": 0}[group]
    hit = n if group == "extension" else 0
    require(b["reason"] == group and b["common"] == common
            and b["bank_entry"]["length"] == (0 if group == "cold" else n), "group")
    audit_arm(m, b, len(prompt), new, hit, trace)
    step = first(a["logits_sha256"], b["logits_sha256"])
    token, char = first(a["ids"], b["ids"]), first(a["text"], b["text"])
    exact = step is None and token is None and char is None
    require(c["exact"] is exact and c["first_token"] == token and c["first_character"] == char
            and r["fallback"] == (None if exact else "divergence")
            and r["selected"] == ("reuse" if exact else "full"), "unsafe selection")
    loc = c["first_logit"]
    count = c["differing_logits_in_common_steps"]
    changed = sum(x != y for x, y in zip(a["logits_sha256"], b["logits_sha256"]))
    require(changed <= count <= changed*m["vocab"], "differing logit count")
    if step is None:
        require(loc is None, "spurious difference")
    elif changed:
        require(loc["step"] == step and 0 <= loc["vocab_index"] < m["vocab"]
                and loc["full_bits"] != loc["reuse_bits"]
                and len(bytes(loc["full_bits"])) == len(bytes(loc["reuse_bits"])) == 2,
                "first divergent logit")
    else:
        require(loc == dict(step=step, reason="missing_step"), "missing step")
    return exact


def timings(runs):
    result = {}
    for field in ("ttft_ms", "decode_ms", "turn_ms"):
        vals = ([t for r in runs for t in r[field]] if field == "decode_ms"
                else [r[field] for r in runs])
        result[field] = median(vals) if vals else None
    return result


def verify(data):
    m, rows = data["meta"], data["trials"]
    groups = ("cold", "extension", "partial", "miss")
    require(data["schema"] == "kvcache-checked-v1" and m["threads"] == 1
            and m["repeats"] >= 1 and m["new_tokens"] == 3 and len(m["seed"]) > 1
            and len(rows) == 4*(1+m["repeats"]), "study design")
    require(all(re.fullmatch("[a-f0-9]{64}", m[k]) for k in ("weights", "config_sha256")),
            "model identity")
    geometry = (m["layers"], m["heads"], m["head_dim"], m["max_length"], m["vocab"])
    if m["device"] == "cpu":
        require(m["model"] == "tiny-qwen2-seed13" and geometry == (2, 2, 8, 128, 128)
                and m["seed"] == [3, 4, 5, 7] and m["extra"] in ([], [9])
                and m["eos"] == [], "CPU fixture")
    else:
        require(m["device"] == "cuda:0" and m["model"] == "Qwen2.5-7B-Instruct"
                and m["weights"] == WEIGHTS and m["config_sha256"] == CONFIG
                and geometry == (28, 4, 128, 32768, 152064), "GPU identity")
    require(all(type(i) is int and 0 <= i < m["vocab"]
                for i in m["seed"] + m["extra"] + m["eos"]), "invalid prompt or EOS ID")
    results = {}
    references = {}
    for index, group in enumerate(groups):
        samples = rows[index::4]
        passed = 0
        for i, row in enumerate(samples):
            require(row["group"] == group and row["trace"] is (i == 0)
                    and positive(row["checked_ms"]), "row identity")
            prompt, prime = list(m["seed"]), row["prime"]
            if group == "cold":
                require(prime is None, "unexpected priming")
            else:
                require(audit_turn(m, prime, prompt, 1, "cold", i == 0), "prime failed")
                if group in ("partial", "miss"):
                    j = -1 if group == "partial" else 0
                    prompt[j] = (prompt[j]+1) % m["vocab"]
                prompt += prime["full"]["ids"] + m["extra"]
            passed += audit_turn(m, row["turn"], prompt, m["new_tokens"], group, i == 0)
            if prime and row["turn"]["reuse"]:
                require(prime["reuse"]["bank_after"] == row["turn"]["reuse"]["bank_entry"],
                        "lost bank between turns")
            for turn, limit in ((prime, 1), (row["turn"], m["new_tokens"])):
                if turn:
                    key = (tuple(turn["prompt"]), limit)
                    sig = [turn["full"][k] for k in ("ids", "text", "logits_sha256")]
                    require(references.setdefault(key, sig) == sig, "unstable reference")
            require(row["checked_ms"] >= sum(row["turn"][k]["turn_ms"]
                    for k in ("full", "reuse") if row["turn"][k]), "checked timing")
        result = dict(exact=passed, total=len(samples),
                      checked_ms=median(r["checked_ms"] for r in samples[1:]))
        accepted = [r["turn"] for r in samples[1:] if r["turn"]["selected"] == "reuse"]
        result["exact_timing_pairs"] = len(accepted)
        for arm in ("full", "reuse"):
            trace = samples[0]["turn"][arm]
            runs = [r["turn"][arm] for r in samples[1:] if r["turn"][arm] is not None]
            result[arm] = dict(observed_timings=len(runs), observed=timings(runs),
                               exact_pairs=timings([turn[arm] for turn in accepted]))
            if trace:
                bank = (trace["bank_after"] or {}).get("live_bytes", 0)
                result[arm].update(dynamic_bytes=trace["dynamic"]["live_bytes"],
                                   peak_bytes=trace["peak_kv_sampled_bytes"],
                                   bank_at_append_bytes=bank,
                                   kept_after_check_bytes=bank if samples[0]["turn"]["selected"] == arm else 0)
        traced = samples[0]["turn"]
        if traced["reuse"]:
            result["checked_peak_bytes"] = max(
                traced["full"]["peak_kv_sampled_bytes"] + traced["reuse"]["bank_entry"]["live_bytes"],
                traced["reuse"]["peak_kv_sampled_bytes"])
        results[group] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--require-exact", action="store_true")
    args = parser.parse_args()
    results = verify(json.loads(args.report.read_text(encoding="utf-8")))
    print(json.dumps(results, indent=2, allow_nan=False))
    if args.require_exact and any(g["exact"] != g["total"] for g in results.values()):
        raise SystemExit("candidate rejected: divergence or fallback")


if __name__ == "__main__":
    main()
