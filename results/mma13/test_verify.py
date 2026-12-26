"""Negative controls. Adapt v12 rows in memory only, never write benchmark files."""

import copy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mma13 import verify as v


def fixture(name):
    return v.v12.read(v.v12.ROOT / "native" / f"main_{name}.json")


def use_mma(row):
    row.update(attention_restores=56, attention_mv_calls=2 * row["out_calls"])


def projections():
    # One exception pair in each QKV block, no exceptional rows in O.
    return [dict(kind=kind, side_rows=side, checked=matrices,
                 checked_bytes=rows * 3584 * 2,
                 bytes=rows * (3584 * 13 // 8 + 4) + max(1, side * 3584) * 2)
            for _ in range(28)
            for kind, rows, matrices, side in (("qkv", 4608, 3, 2), ("o", 3584, 1, 0))]


class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = v.v11.reference()

    def test_manifest_distinguishes_native_and_direct(self):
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
            self.assertEqual({p.name for p, group, _ in jobs if group[0] == "direct"},
                             {"main_inc1.json", "main_inc24.json", "main_inc48.json"})

    def test_source_and_graph_checks(self):
        prior = fixture("stock1")
        hashes = {"test": "a" * 64}
        report = dict(prior, revision=13, sources=hashes, custom="mma", attention_storage=projections())
        lookup = prior["embedding"]
        v.identity(report, hashes, prior)
        for key, value in (("graph", True), ("compile", True), ("sources", {}),
                           ("checked", 84), ("long_down", False), ("visible", ""),
                           ("embedding", dict(lookup, checked=152063)),
                           ("embedding", dict(lookup, bytes=1))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.identity(dict(report, **{key: value}), hashes, prior)

    def test_projection_layout_and_checked_bytes(self):
        entries = projections()
        v.attention_storage(entries)
        with self.assertRaises(ValueError):
            v.attention_storage(entries[:-1])
        for index, key, bad in ((0, "kind", "o"), (1, "bytes", 0), (1, "checked", 3),
                                (0, "checked_bytes", 0), (55, "side_rows", 3586),
                                (54, "side_rows", 3), (53, "side_rows", False)):
            changed = copy.deepcopy(entries)
            changed[index][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.attention_storage(changed)

    def test_native_ci_and_all_timed_rows(self):
        report = fixture("24a")
        report.update(custom="mma")
        case = report["cases"][0]
        use_mma(case["replacement"])
        for pair in case["samples"]:
            use_mma(pair["custom"])
        seen = set()
        v.check_case(report, case, "zh", 0, self.stock, seen)
        with self.assertRaisesRegex(ValueError, "copied"):
            v.check_case(report, case, "zh", 0, self.stock, seen)
        with self.assertRaisesRegex(ValueError, "copied"):
            v.check_case(report, case, "zh", 0, self.stock, v.previous_timings())
        for path, value in (
            (("replacement", "restores"), 84),
            (("samples", 11, "custom", "restores"), 1),
            (("samples", 9, "custom", "attention_restores"), 55),
            (("samples", 6, "custom", "attention_mv_calls"), 0),
            (("replacement", "attention_restores"), 0),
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

    def test_direct_baseline_forbids_mlp_restores(self):
        report = fixture("48b")
        report.update(native="direct", custom="mma")
        for index, task in enumerate(v.base.TASKS):
            case = report["cases"][index]
            case["reference"] = case["replacement"].copy()
            use_mma(case["replacement"])
            for pair in case["samples"]:
                pair["native"] = dict(pair["custom"], total_ms=pair["native"]["total_ms"])
                use_mma(pair["custom"])
            case["meets_60"] = False
            v.check_case(report, case, task, index, self.stock, set())
            case["samples"][0]["native"]["restores"] = 84
            with self.assertRaisesRegex(ValueError, "restores"):
                v.check_case(report, case, task, index, self.stock, set())

    def test_fallback_on_other_lengths(self):
        report = fixture("extra")
        report.update(custom="mma")
        for index, task in enumerate(v.base.EXTRA):
            case = report["cases"][index]
            use_mma(case["custom"])
            v.check_case(report, case, task, index, self.stock, set())
            case["custom"]["restores"] = 0
            with self.assertRaisesRegex(ValueError, "restores"):
                v.check_case(report, case, task, index, self.stock, set())

    def test_memory_probes_check_all_nine_outputs(self):
        report = fixture("direct_memory")
        trials = report["memory"]["trials"]
        for trial in trials:
            use_mma(trial["row"])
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
        names = dict(_mma_gate13=28, _mma_down13=28, _lookup12=8, _materialize=56,
                     _stripe_gate13=196, _stripe_down13=196, _attention_mv13=392,
                     _head_merge=8, _sparse_head=8, _gqa=196)
        row = dict(kernels=names, gpu_us={k: 10.0 for k in names}, runtime={"cuLaunchKernel": 56})
        v.trace(row, "mma", 2033)
        with self.assertRaisesRegex(ValueError, "_down9_merge"):
            v.trace(row, "mma", 52)
        for key, count in list(names.items()):
            names[key] -= 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                v.trace(row, "mma", 2033)
            names[key] = count
        row["runtime"]["cuGraphLaunch"] = 1
        with self.assertRaisesRegex(ValueError, "runtime"):
            v.trace(row, "mma", 2033)

    def test_v12_control_trace(self):
        report = v.v12.read(v.v12.ROOT / "single/main_profile.json")
        for row in report["cases"]:
            if row["custom"]:
                v.trace(row, "direct", row["output"]["input_length"])
                with self.assertRaises(ValueError):
                    v.trace(row, "mma", row["output"]["input_length"])


if __name__ == "__main__":
    unittest.main()
