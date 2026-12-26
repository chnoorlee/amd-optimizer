"""Negative controls built in memory from existing v13 reports. No GPU needed."""

import copy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from register14 import verify as v


def fixture(name, group="native"):
    return v.v12.read(v.v13.ROOT / group / f"main_{name}.json")


def as_register(row, *, fallback=False):
    row.update(attention_restores=56 if fallback else 0,
               attention_gemm_calls=0 if fallback else 56)


def paired(name, group="native"):
    report = fixture(name, "direct" if group == "direct" else "native")
    report["custom"] = "register"
    if group == "mma":
        report["native"] = "mma"
    for case in report["cases"]:
        if group == "mma":
            case["reference"] = case["replacement"].copy()
            case["meets_60"] = False
            for sample in case["samples"]:
                sample["native"] = dict(sample["custom"], total_ms=sample["native"]["total_ms"])
        as_register(case["replacement"])
        for sample in case["samples"]:
            as_register(sample["custom"])
    return report


class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = v.v11.reference()

    def test_manifest_keeps_independent_controls(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            jobs = list(v.manifest(root, root / "direct", root / "mma", ("main", "replica"), True))
            self.assertEqual(len(jobs), 26)
            self.assertEqual(len(list(v.manifest(root, None, None, ("main",), False))), 9)
            for control in ("direct", "mma"):
                self.assertEqual(
                    [(path, job["native"], job["seed"]) for path, group, job in jobs
                     if group[0] == control],
                    [(root / control / f"main_inc{n}.json", control, seed)
                     for n, seed in ((1, 12001), (24, 12011), (48, 12021))])
            self.assertEqual([p.name for p, _, job in jobs if job is None],
                             ["main_register_memory.json", "replica_register_memory.json"])

    def test_identity_and_storage_match_v13(self):
        prior = fixture("stock1")
        hashes = {"test": "a" * 64}
        report = dict(prior, revision=14, sources=hashes, custom="register")
        v.identity(report, hashes, prior)
        storage = copy.deepcopy(prior["attention_storage"])
        storage[0]["side_rows"] += 2
        storage[0]["bytes"] += 2 * 3584 * 2
        for key, value in (("revision", 13), ("custom", "mma"), ("graph", True),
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

    def test_v12_and_v13_control_rows(self):
        for arm, name in (("direct", "inc1"), ("mma", "48b")):
            report = paired(name, arm)
            for index, task in enumerate(v.base.TASKS):
                case = report["cases"][index]
                v.check_case(report, case, task, index, self.stock, set())
                for row in (case["reference"], case["samples"][-1]["native"]):
                    saved = row.copy()
                    for key, wrong in (("attention_restores", 0), ("attention_gemm_calls", 56),
                                       ("restores", 84), ("attention_mv_calls", 1)):
                        row[key] = wrong
                        with self.subTest(arm=arm, key=key), self.assertRaises(ValueError):
                            v.check_case(report, case, task, index, self.stock, set())
                        row.clear()
                        row.update(saved)

    def test_extra_prompt_projections(self):
        report = fixture("extra")
        report["custom"] = "register"
        for index, task in enumerate(v.base.EXTRA):
            case = report["cases"][index]
            as_register(case["custom"], fallback=True)
            v.check_case(report, case, task, index, self.stock, set())
            for key, wrong in (("attention_restores", 0), ("attention_gemm_calls", 56),
                               ("restores", 0)):
                changed = copy.deepcopy(case)
                changed["custom"][key] = wrong
                with self.subTest(task=task, key=key), self.assertRaisesRegex(ValueError, key):
                    v.check_case(report, changed, task, index, self.stock, set())

    def test_memory_probes_check_all_nine_outputs(self):
        report = fixture("mma_memory")
        trials = report["memory"]["trials"]
        for trial in trials:
            as_register(trial["row"])
        v.memory(report, self.stock)
        for trial in trials:
            row = trial["row"]
            for key, wrong in (("text", row["text"] + "!"), ("attention_restores", 1),
                               ("attention_gemm_calls", 0)):
                old = row[key]
                row[key] = wrong
                with self.subTest(key=key), self.assertRaises(ValueError):
                    v.memory(report, self.stock)
                row[key] = old
        trials[-1]["after"]["peak_reserved"] = 1
        with self.assertRaisesRegex(ValueError, "snapshot"):
            v.memory(report, self.stock)

    def test_gpu_trace_independent_of_counters(self):
        report = fixture("profile", "direct")
        report["custom"] = "register"
        for row in report["cases"]:
            arm = "mma" if row["custom"] else "direct"
            m = row["output"]["input_length"]
            v.trace(row, arm, m)
            with self.assertRaises(ValueError):
                v.trace(row, "register", m)
            if row["custom"]:
                as_register(row["output"])
                for field in ("kernels", "gpu_us"):
                    data = row[field]
                    data["_attention_mm14"] = data.pop("_materialize")
                    data["_mma_gate14"] = data.pop("_mma_gate13")
                    data["_mma_down14"] = data.pop("_mma_down13")
                    data["_pair_gate14"] = data.pop("_stripe_gate13")
                    data["_pair_down14"] = data.pop("_stripe_down13")
        v.profile(report, self.stock)
        row = report["cases"][-1]
        names = row["kernels"]
        for key, count in list(names.items()):
            if key.startswith("_"):
                names[key] -= 1
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    v.trace(row, "register", 2033)
                names[key] = count
        names["_materialize"] = 56
        row["gpu_us"]["_materialize"] = 2.0
        with self.assertRaisesRegex(ValueError, "_materialize"):
            v.profile(report, self.stock)
        row["runtime"]["cuGraphLaunch"] = 1
        with self.assertRaisesRegex(ValueError, "runtime"):
            v.trace(row, "register", 2033)


if __name__ == "__main__":
    unittest.main()
