"""Negative controls built in memory from existing v14 reports. No GPU needed."""

import copy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from register15 import verify as v


def fixture(name, group="native"):
    return v.v12.read(v.v14.ROOT / group / f"main_{name}.json")


def paired(name, group="native"):
    """Adapt a v14 fixture in memory without writing any new evidence."""
    report = fixture(name, "native" if group == "native" else "direct")
    report["custom"] = "tile"
    if group == "register":
        report["native"] = "register"
        for case in report["cases"]:
            case["reference"] = case["replacement"].copy()
            for sample in case["samples"]:
                sample["native"] = dict(sample["custom"], total_ms=sample["native"]["total_ms"])
    return report


class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = v.v11.reference()

    def test_manifest_keeps_independent_controls(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            jobs = list(v.manifest(root, root / "direct", root / "register", ("main", "replica"), True))
            self.assertEqual(len(jobs), 26)
            self.assertEqual(len(list(v.manifest(root, None, None, ("main",), False))), 9)
            timed_seeds = [job["seed"] + i for _, _, job in jobs if job and job["pairs"] > 0
                           for i in range(len(v.base.TASKS))]
            self.assertEqual(len(timed_seeds), len(set(timed_seeds)))
            for control, start in (("direct", 15001), ("register", 15101)):
                self.assertEqual(
                    [(path, job["native"], job["seed"]) for path, group, job in jobs
                     if group[0] == control],
                    [(root / control / f"main_inc{n}.json", control, seed)
                     for n, seed in ((1, start), (24, start + 10), (48, start + 20))])
            self.assertEqual([p.name for p, _, job in jobs if job is None],
                             ["main_tile_memory.json", "replica_tile_memory.json"])

    def test_repeats_have_separate_seeds_and_profiles(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for arm in ("direct", "register"):
                (root / arm).mkdir()
                (root / arm / "main_repeatprofile.json").touch()
            jobs = list(v.manifest(root, root / "direct", root / "register",
                                   ("main", "replica"), True, repeats=True))
            seeds = [job["seed"] + i for _, _, job in jobs if job and job["pairs"] > 0
                     for i in range(len(v.base.TASKS))]
            self.assertEqual(len(seeds), len(set(seeds)))
            for arm, start in (("direct", 15201), ("register", 15301)):
                runs = [(p.name, job["seed"]) for p, group, job in jobs if group == (arm, "repeat")]
                self.assertEqual(runs, [("main_repeat1.json", start), ("main_repeat24.json", start + 10),
                                        ("main_repeat48.json", start + 20), ("main_repeatprofile.json", 0)])

    def test_repeat_guards(self):
        first, repeat = ("direct", "inc"), ("direct", "repeat")
        devices = {first: ("3", "a"), repeat: ("4", "b")}
        v.check_devices(devices, set(devices), {"direct"}, True, True)
        with self.assertRaisesRegex(ValueError, "requires"):
            v.check_devices({}, set(), set(), True, True)
        with self.assertRaisesRegex(ValueError, "missing profiler"):
            v.check_devices(devices, {first}, {"direct"}, True, True)
        for duplicate in (("3", "b"), ("4", "a")):
            devices[repeat] = duplicate
            with self.assertRaisesRegex(ValueError, "another GPU"):
                v.check_devices(devices, set(devices), {"direct"}, True, True)

    def test_identity_and_storage_match_v14(self):
        prior = fixture("stock1")
        hashes = {"test": "a" * 64}
        report = dict(prior, revision=15, sources=hashes, custom="tile")
        v.identity(report, hashes, prior)
        storage = copy.deepcopy(prior["attention_storage"])
        storage[0]["side_rows"] += 2
        storage[0]["bytes"] += 2 * 3584 * 2
        for key, value in (("revision", 14), ("custom", "register"), ("graph", True),
                           ("compile", True), ("sources", {}), ("checked", 84),
                           ("long_down", False), ("visible", ""), ("attention_storage", storage),
                           ("embedding", dict(prior["embedding"], checked=152063))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.identity(dict(report, **{key: value}), hashes, prior)

    def test_native_ci_and_all_timed_rows(self):
        report = paired("24a")
        case = report["cases"][0]
        seen = set()
        v.check_case(report, case, "zh", 0, self.stock, seen)
        for history in (seen, v.previous_timings()):
            with self.assertRaisesRegex(ValueError, "copied"):
                v.check_case(report, case, "zh", 0, self.stock, history)
        for path, value in (
            (("replacement", "restores"), 84),
            (("samples", 11, "custom", "restores"), 1),
            (("samples", 9, "custom", "attention_restores"), 56),
            (("samples", 11, "custom", "attention_gemm_calls"), 55),
            (("samples", 6, "custom", "attention_mv_calls"), 0),
            (("replacement", "attention_restores"), 1),
            (("replacement", "attention_gemm_calls"), 0),
            (("samples", 4, "custom", "prefill_gate_calls"), 27),
            (("samples", 5, "custom", "prefill_down_calls"), 0),
            (("samples", 0, "native", "matched"), False),
            (("samples", 1, "native", "attention_gemm_calls"), 56),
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

    def test_v12_and_v14_control_rows(self):
        for arm, name in (("direct", "inc1"), ("register", "inc48")):
            report = paired(name, arm)
            for index, task in enumerate(v.base.TASKS):
                case = report["cases"][index]
                v.check_case(report, case, task, index, self.stock, set())
                for row in (case["reference"], case["samples"][-1]["native"]):
                    saved = row.copy()
                    for key, wrong in (("attention_restores", 56), ("attention_gemm_calls", 0),
                                       ("restores", 84), ("attention_mv_calls", 1)):
                        row[key] = wrong
                        with self.subTest(arm=arm, key=key), self.assertRaises(ValueError):
                            v.check_case(report, case, task, index, self.stock, set())
                        row.clear()
                        row.update(saved)

    def test_extra_prompt_projections(self):
        report = fixture("extra")
        report["custom"] = "tile"
        for index, task in enumerate(v.base.EXTRA):
            case = report["cases"][index]
            v.check_case(report, case, task, index, self.stock, set())
            for key, wrong in (("attention_restores", 0), ("attention_gemm_calls", 56),
                               ("restores", 0)):
                changed = copy.deepcopy(case)
                changed["custom"][key] = wrong
                with self.subTest(task=task, key=key), self.assertRaisesRegex(ValueError, key):
                    v.check_case(report, changed, task, index, self.stock, set())

    def test_memory_probes_check_all_nine_outputs(self):
        report = fixture("register_memory")
        trials = report["memory"]["trials"]
        v.v14.memory(report, self.stock)
        for trial in trials:
            row = trial["row"]
            for key, wrong in (("text", row["text"] + "!"), ("attention_restores", 1),
                               ("attention_gemm_calls", 0)):
                old = row[key]
                row[key] = wrong
                with self.subTest(key=key), self.assertRaises(ValueError):
                    v.v14.memory(report, self.stock)
                row[key] = old
        trials[-1]["after"]["peak_reserved"] = 1
        with self.assertRaisesRegex(ValueError, "snapshot"):
            v.v14.memory(report, self.stock)

    def test_gpu_trace_independent_of_counters(self):
        report = fixture("profile", "direct")
        report["custom"] = "tile"
        for row in report["cases"]:
            arm = "register" if row["custom"] else "direct"
            m = row["output"]["input_length"]
            v.trace(row, arm, m)
            with self.assertRaises(ValueError):
                v.trace(row, "tile", m)
            if row["custom"]:
                for field in ("kernels", "gpu_us"):
                    data = row[field]
                    data["_attention_mm15"] = data.pop("_attention_mm14")
                with self.assertRaises(ValueError):
                    v.trace(row, "register", m)
        v.profile(report, self.stock)
        row = report["cases"][-1]
        names = row["kernels"]
        for key, count in list(names.items()):
            if key.startswith("_"):
                names[key] -= 1
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    v.trace(row, "tile", 2033)
                names[key] = count
        names["_materialize"] = 56
        row["gpu_us"]["_materialize"] = 2.0
        with self.assertRaisesRegex(ValueError, "_materialize"):
            v.profile(report, self.stock)
        row["runtime"]["cuGraphLaunch"] = 1
        with self.assertRaisesRegex(ValueError, "runtime"):
            v.trace(row, "tile", 2033)


if __name__ == "__main__":
    unittest.main()
