import json
from pathlib import Path
import tempfile
import unittest

from tools.kvcache.aligned_report import ROOT, paired, report


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.rows = [json.loads(line) for line in
                     (ROOT / "timing-cpu/paired.jsonl").read_bytes().splitlines()]

    def rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
            return report(path)

    def test_warmup_checked_but_excluded(self):
        reference = report()
        self.assertEqual(reference["cases"]["single"]["pairs"], 6)
        self.rows[1]["emitted_ns"][1] *= 100
        self.assertEqual(self.rerun(), reference)
        self.rows[1]["kv"][1][-1] = "0" * 64
        with self.assertRaisesRegex(ValueError, "output drift"):
            self.rerun()

    def test_require_every_pair(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.rerun()

    def test_pair_ratios_before_median(self):
        pairs = []
        for a, b in [(10, 5), (30, 60), (20, 5), (10, 5), (20, 5), (30, 60)]:
            items = [("full", {"ns": a}), ("aligned", {"ns": b})]
            pairs.append(dict(reversed(items) if len(pairs) % 2 else items))
        summary = paired(pairs, "ns")
        self.assertEqual(summary["faster"], 4)
        self.assertEqual(summary["median_reduction_pct"], 50)
        self.assertEqual(summary["by_start"]["full"],
                         dict(pairs=3, faster=3, median_reduction_pct=75))
        self.assertEqual(summary["by_start"]["aligned"],
                         dict(pairs=3, faster=1, median_reduction_pct=-100))

    def test_pair_order(self):
        self.rows[-1], self.rows[-2] = self.rows[-2], self.rows[-1]
        with self.assertRaisesRegex(ValueError, "pair order"):
            self.rerun()

    def test_second_step_and_clock(self):
        self.rows[-1]["emitted_ns"].reverse()
        with self.assertRaisesRegex(ValueError, "clock"):
            self.rerun()
        self.rows[-1]["emitted_ns"].reverse()
        self.rows[-1]["logits"][1] = "1" * 64
        with self.assertRaisesRegex(ValueError, "output drift"):
            self.rerun()

    def test_memory_and_source(self):
        self.rows[-1]["logical_kv_bytes"][-1] += 1
        with self.assertRaisesRegex(ValueError, "logical KV"):
            self.rerun()
        self.rows[0]["native_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source"):
            self.rerun()
