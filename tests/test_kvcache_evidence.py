"""Corrupt an observation after loading to test checks beyond file digests."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from tools.kvcache.check_evidence import check_aligned, check_cross, check_layer, check_pack, validate


ROOT = Path(__file__).resolve().parents[1] / "tools/kvcache/evidence"


def read(group, name):
    return json.loads((ROOT / group / f"{name}.json").read_bytes())


@unittest.skipUnless((ROOT / "aligned-cpu").is_dir(), "requires published CPU evidence")
class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.raw = read("qwen7b-cpu", "native")

    def test_reports(self):
        summary = validate(ROOT)
        self.assertEqual(summary["qwen7b-cpu"]["native"]["strict_hit_pairs"], 0)

    def test_reject_changed_resume(self):
        doc = read("pack-cpu", "pack")
        doc["cases"]["seed"]["continuation"]["kv"][-1] = "0" * 64
        with self.assertRaisesRegex(ValueError, "continuation"):
            check_pack(self.raw, doc)

    def test_reject_unverified_decision(self):
        doc = read("aligned-cpu", "aligned")
        row = doc["cases"]["multi"]["aligned"]
        row["selected"] = "full" if row["selected"] == "candidate" else "candidate"
        with self.assertRaisesRegex(ValueError, "decision"):
            check_aligned(self.raw, doc)

    def test_missing_layer_control(self):
        doc = read("layer-cpu", "native")
        del doc["changed_elements_by_token"]["multi"]["one_less"]
        with self.assertRaisesRegex(ValueError, "groups"):
            check_layer(doc, self.raw)

    def test_reject_later_drift(self):
        raw = deepcopy(self.raw)
        raw["cases"][0]["trials"][1]["reuse"]["logits"][0] = "0" * 64
        with self.assertRaisesRegex(ValueError, "comparison"):
            check_cross(raw, read("cross-cpu", "cross"))
