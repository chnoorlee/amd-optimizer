"""Print a Markdown table of every paired comparison, from the raw request samples."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from amd_optimizer.paired import summarize


def rows(folder):
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("pairs", 0) <= 0:
            continue
        if not data["complete"] or len(data["cases"]) != 3:
            raise ValueError(f"incomplete report {path}")
        for case in data["cases"]:
            if (not case["valid"] or len(case["samples"]) != data["pairs"]
                    or not all(s[arm]["matched"] for s in case["samples"] for arm in ("native", "custom"))):
                raise ValueError(f"failed checks {path}")
            stats = summarize([
                dict(first=s["first"], native=s["native"]["total_ms"], custom=s["custom"]["total_ms"])
                for s in case["samples"]
            ])
            if stats != case["timing"]:
                raise ValueError(f"timing mismatch {path}")
            yield path.stem, data, case["task"], stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="results/packed, results/prefill or your runs folder")
    folder = parser.parse_args().folder
    print("| Report | GPU | Task | Output | Control | Candidate | Control ms | Candidate ms | Gain | 95% CI | Wins |")
    print("|---|---|---|---:|---|---|---:|---:|---:|---:|---:|")
    found = False
    for name, d, task, s in rows(folder):
        found = True
        print(f"| {name} | {d['card']} | {task} | {d['new_tokens']} | {d['native']} | {d['custom']} "
              f"| {s['native_ms']:.2f} | {s['custom_ms']:.2f} | {s['median_gain_pct']:.2f}% "
              f"| [{s['ci_low_pct']:.2f}, {s['ci_high_pct']:.2f}] | {s['wins']}/{s['count']} |")
    if not found:
        parser.error("no paired data in this directory")
