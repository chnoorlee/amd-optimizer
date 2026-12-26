"""Negative controls. Adapt v11 rows in memory only, never write benchmark files."""

import copy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from direct12 import verify as v


def fixture(name):
    return v.read(v.v11.ROOT / "single" / f"main_{name}.json")


def use_direct(row):
    row.update(restores=0, prefill_down_calls=28)


class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = v.v11.reference()

    def test_manifest_distinguishes_native_and_single(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            jobs = list(v.manifest(root, root, ("main", "replica"), True))
            self.assertEqual(len(jobs), 23)
            one = list(v.manifest(root, None, ("main",), False))
            self.assertEqual(len(one), 9)
            self.assertIn(root / "main_24a.json", [path for path, _, _ in one])
            with patch.object(v, "sources", return_value={}):
                with self.assertRaises(FileNotFoundError):
                    v.verify(root, suite="main", with_memory=False)
            self.assertEqual({p.name for p, group, _ in jobs if group[0] == "single"},
                             {"main_inc1.json", "main_inc24.json", "main_inc48.json"})

    def test_source_and_graph_checks(self):
        prior = fixture("stock1")
        hashes = {"test": "a" * 64}
        lookup = dict(checked=152064, checked_bytes=152064 * 3584 * 2, side_rows=8, bytes=886286336)
        report = dict(prior, revision=12, sources=hashes, custom="direct", embedding=lookup)
        v.identity(report, hashes, prior)
        for key, value in (("graph", True), ("compile", True), ("sources", {}),
                           ("checked", 84), ("long_down", False), ("visible", ""),
                           ("embedding", dict(lookup, checked=152063)),
                           ("embedding", dict(lookup, side_rows=9))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.identity(dict(report, **{key: value}), hashes, prior)

    def test_native_ci_and_all_timed_rows(self):
        report = fixture("24a")
        report.update(custom="direct")
        case = report["cases"][0]
        use_direct(case["replacement"])
        for pair in case["samples"]:
            use_direct(pair["custom"])
        seen = set()
        v.check_case(report, case, "zh", 0, self.stock, seen)
        with self.assertRaisesRegex(ValueError, "copied"):
            v.check_case(report, case, "zh", 0, self.stock, seen)
        with self.assertRaisesRegex(ValueError, "copied"):
            v.check_case(report, case, "zh", 0, self.stock, v.previous_timings())
        for path, value in (
            (("replacement", "restores"), 84),
            (("samples", 11, "custom", "restores"), 1),
            (("samples", 4, "custom", "prefill_gate_calls"), 27),
            (("samples", 5, "custom", "prefill_down_calls"), 0),
            (("samples", 0, "native", "matched"), False),
            (("logits_sha256", 0), "a" * 64),
            (("timing", "ci_low_pct"), 99.99),
            (("meets_60",), not case["meets_60"]),
        ):
            changed = copy.deepcopy(case)
            obj = changed
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                v.check_case(report, changed, "zh", 0, self.stock, set())

    def test_single_baseline_requires_all_restores(self):
        report = fixture("48b")
        report.update(native="single", custom="direct")
        for index, task in enumerate(v.base.TASKS):
            case = report["cases"][index]
            case["reference"] = case["replacement"].copy()
            use_direct(case["replacement"])
            for pair in case["samples"]:
                pair["native"] = dict(pair["custom"], total_ms=pair["native"]["total_ms"])
                use_direct(pair["custom"])
            case["meets_60"] = False
            v.check_case(report, case, task, index, self.stock, set())
            case["samples"][0]["native"]["restores"] = 0
            with self.assertRaisesRegex(ValueError, "restores"):
                v.check_case(report, case, task, index, self.stock, set())

    def test_fallback_on_other_lengths(self):
        report = fixture("extra")
        report.update(custom="direct")
        for index, task in enumerate(v.base.EXTRA):
            case = report["cases"][index]
            v.check_case(report, case, task, index, self.stock, set())
            case["custom"]["restores"] = 0
            with self.assertRaisesRegex(ValueError, "restores"):
                v.check_case(report, case, task, index, self.stock, set())

    def test_memory_probes_check_all_nine_outputs(self):
        report = fixture("single_memory")
        trials = report["memory"]["trials"]
        for trial in trials:
            use_direct(trial["row"])
        v.memory(report, self.stock)
        for trial in trials:
            row = trial["row"]
            old = row["text"]
            row["text"] += "!"
            with self.assertRaisesRegex(ValueError, "stock"):
                v.memory(report, self.stock)
            row["text"] = old
        trials[-1]["after"]["peak_reserved"] = 1
        with self.assertRaisesRegex(ValueError, "snapshot"):
            v.memory(report, self.stock)

    def test_gpu_trace_is_independent_of_counters(self):
        names = {"_direct_gate12": 28, "_direct_down12": 28, "_lookup12": 8}
        row = dict(kernels=names, gpu_us={k: 10.0 for k in names}, runtime={"cuLaunchKernel": 56})
        v.trace(row, "direct", 2033)
        with self.assertRaisesRegex(ValueError, "_down9_merge"):
            v.trace(row, "direct", 52)
        names["_materialize"] = 84
        row["gpu_us"]["_materialize"] = 1.0
        with self.assertRaisesRegex(ValueError, "_materialize"):
            v.trace(row, "direct", 2033)
        row["runtime"]["cuGraphLaunch"] = 1
        with self.assertRaisesRegex(ValueError, "runtime"):
            v.trace(row, "direct", 2033)


if __name__ == "__main__":
    unittest.main()
