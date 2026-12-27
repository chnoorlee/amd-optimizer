"""Dry runs of the v17 and v18 two-card guards and report checks."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onchip17 import resume as r


class ResumeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_v16_failure_stops_before_probe(self):
        args = ["resume", "--after-v16", "incomplete", "2", "3"]
        (self.root / "config.json").write_text("{}")
        with (patch.dict(r.os.environ, QWEN7=str(self.root)), patch.object(sys, "argv", args),
              patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "v16")),
              patch.object(r.runner, "probe") as probe, self.assertRaises(subprocess.CalledProcessError)):
            r.main()
        probe.assert_not_called()

    def test_no_skips_and_distinct_idle_devices(self):
        tests = "".join(f"{name.split('.')[-1]} ({name}) ... ok\n" for name in sorted(r.GPU_TESTS))
        for i, suite in enumerate(r.SUITES):
            log = self.root / f"{suite}_tests.log"
            log.write_text(tests + "Ran 5 tests in 1s\nOK\n")
            for group in ("tests", *r.FLAGS):
                path = self.root / f"{suite}_{group}.launch.json"
                data = dict(card=i, visible=str(i) * 64, samples=[[15, 40000, 130]] * 4, exit_code=0)
                path.write_text(json.dumps(data))
        self.assertEqual(r.devices(self.root, 48000)["replica"][0], "1")
        for changes in (dict(card=0), dict(visible="0" * 64), dict(exit_code=1),
                        dict(samples=[[16, 40000, 130]] * 4), dict(samples=data["samples"][:3])):
            path.write_text(json.dumps({**data, **changes}))
            with self.assertRaises(ValueError):
                r.devices(self.root, 48000)
        for message in (tests + "Ran 5 tests in 1s\nOK (skipped=1)", "Ran 5 tests in 1s\nOK"):
            log.write_text(message)
            with self.assertRaisesRegex(ValueError, "without skips"):
                r.check_tests(log)

    def test_wide_verification_requires_both_prior_runs(self):
        args = ["resume", "--after-v16", "v16", "--verify", "v18"]
        for extra in (["--wide"], ["--after-v17", "v17"]):
            with (patch.object(sys, "argv", args + extra), patch.object(sys, "stderr"),
                  patch.object(subprocess, "run") as previous, self.assertRaises(SystemExit)):
                r.main()
            previous.assert_not_called()
        args.extend(("--wide", "--after-v17", "v17"))
        with (patch.object(sys, "argv", args), patch.object(subprocess, "run") as previous,
              patch.object(r, "verify_saved", return_value={"verdict": {}}) as verify,
              patch.object(r.runner, "probe") as probe, patch("builtins.print")):
            r.main()
        previous.assert_called_once_with([sys.executable, "-S", r.runner.ROOT / "resume.py",
                                          "--verify", Path("v16")], check=True)
        self.assertEqual(verify.call_args_list, [call(Path("v17"), Path("v16")),
                                                call(Path("v18"), Path("v16"), Path("v17"))])
        probe.assert_not_called()

    def test_v17_failure_stops_before_wide_probe(self):
        args = ["resume", "--after-v16", "v16", "--wide", "--after-v17", str(self.root), "2", "3"]
        (self.root / "config.json").write_text("{}")
        (self.root / "summary.json").write_text('{"invalid":true}')
        with (patch.dict(r.os.environ, QWEN7=str(self.root)), patch.object(sys, "argv", args),
              patch.object(subprocess, "run"), patch.object(r, "verify", return_value={}),
              patch.object(r.runner, "probe") as probe, self.assertRaisesRegex(ValueError, "summary")):
            r.main()
        probe.assert_not_called()

    def test_require_exact_gpu_test_names(self):
        log = self.root / "tests.log"
        for wide, required in ((False, r.GPU_TESTS), (True, r.WIDE_TESTS)):
            tests = "".join(f"{name.split('.')[-1]} ({name}) ... ok\n" for name in sorted(required))
            content = tests + f"Ran {len(required)} tests in 1s\nOK\n"
            log.write_text(content)
            r.check_tests(log, wide)
            short = "".join(f"{n.split('.')[-1]} ({n.rsplit('.', 1)[0]}) ... ok\n" for n in sorted(required))
            log.write_text(short + f"Ran {len(required)} tests in 1s\nOK\n")
            r.check_tests(log, wide)
            for wrong in (content.replace("test_gemm", "test_other", 1),
                          content.replace(".TestOnChip", ".Unrelated", 1)):
                log.write_text(wrong)
                with self.assertRaisesRegex(ValueError, "without skips"):
                    r.check_tests(log, wide)

    def test_launch_wide_and_v17_control(self):
        with (patch.dict(r.os.environ, QWEN7=str(self.root)), patch.object(r.time, "sleep"),
              patch.object(r.runner, "sample", return_value=("gpu", [0, 48000, 25])),
              patch.object(r.runner, "run_gpu", return_value=0) as run, patch("builtins.print")):
            r.launch(self.root, "main", "onchip", 1, "gpu", wide=True)
        cmd, env, _ = run.call_args.args
        self.assertIn("--wide", cmd)
        self.assertIn("--compare-onchip", cmd)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "gpu")

    def test_identity_drift_stops_before_launch(self):
        with (patch.object(r.time, "sleep"), patch.object(r.runner, "sample", return_value=("new", [])),
              patch.object(r.runner, "run_gpu") as launch, self.assertRaisesRegex(ValueError, "identity")):
            r.launch(self.root, "main", "tests", 3, "old")
        launch.assert_not_called()

    def test_full_manifest_and_per_control_verdict(self):
        jobs = list(r.manifest(self.root))
        self.assertEqual(len(set(p for p, _, _ in jobs)), 38)
        self.assertEqual(sum(job is None for _, _, job in jobs), 2)
        self.assertEqual(sum(bool(job and job["pairs"] == -2) for _, _, job in jobs), 6)
        rows, seeds = [], set()
        for _, suite, job in jobs:
            if not job or job["pairs"] <= 0:
                continue
            for i, task in enumerate(r.TASKS):
                self.assertNotIn(job["seed"] + i, seeds)
                seeds.add(job["seed"] + i)
                rows.append(dict(control=job["native"], suite=suite, task=task, wins=12, count=12,
                                 stable=True, meets_60=job["native"] == "lean_dispatch"))
        memory = {suite: dict(within_v15=True) for suite in r.SUITES}
        verdict = r.summary(rows, memory)["verdict"]
        self.assertTrue(verdict["native_meets_60"] and verdict["stable_vs_v12"])
        self.assertEqual(verdict["direct_pairs"], 216)
        self.assertEqual(verdict["lean_dispatch_wins"], 360)
        rows[0]["meets_60"] = False
        next(row for row in rows if row["control"] == "direct")["stable"] = False
        memory["replica"]["within_v15"] = False
        verdict = r.summary(rows, memory)["verdict"]
        self.assertFalse(verdict["native_meets_60"])
        self.assertFalse(verdict["stable_vs_v12"])
        self.assertFalse(verdict["memory_within_v15"])
        self.assertTrue(verdict["stable_vs_v16"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            r.summary(rows[:-1], memory)

    def test_trace_rejects_stage16_missing_fusion_or_graph(self):
        for long in (False, True):
            counts = dict(_lookup12=8, _norm=57, _rotate=28, _sparse_head=8, _head_merge=8,
                          _norm7=399, _gqa=196, _pair_gate14=196, _pair_down14=196,
                          _attention_mv13=392, _mma_gate17=28, _mma_down17=28)
            if long:
                counts.update(_merge=196, _attention_mm15=56)
            else:
                counts.update(_attention_o17=28, _attention_mm15=28, _down9_merge=28)
            row = dict(runtime={"cudaLaunchKernel": 100}, kernels=counts, gpu_us=dict.fromkeys(counts, 1.0))
            r.check_onchip(row, long)
            with self.assertRaises(ValueError):
                r.check_onchip(row, not long)
            with self.assertRaises(ValueError):
                r.check_onchip(dict(row, runtime={"cudaGraphLaunch": 1, "cudaLaunchKernel": 100}), long)
            if not long:
                with self.assertRaisesRegex(ValueError, "unexpected v18"):
                    r.check_onchip(row, long, wide=True)
                changed = dict(counts, _fused_down18=28)
                del changed["_down9_merge"], changed["_mma_down17"]
                fused = dict(row, kernels=changed, gpu_us=dict.fromkeys(changed, 1.0))
                r.check_onchip(fused, long, wide=True)
                with self.assertRaisesRegex(ValueError, "unexpected v17"):
                    r.check_onchip(fused, long)
            else:
                r.check_onchip(row, long, wide=True)
            counts["_stage16"] = 336
            row["gpu_us"]["_stage16"] = 1.0
            with self.assertRaisesRegex(ValueError, "unexpected v17"):
                r.check_onchip(row, long)

    def test_wide_manifest_and_verdict(self):
        jobs = list(r.manifest(self.root, wide=True))
        self.assertEqual(len(set(p for p, _, _ in jobs)), 46)
        self.assertEqual([p.name for p, _, job in jobs if job is None],
                         ["main_wide_memory.json", "replica_wide_memory.json"])
        self.assertEqual(sum(bool(job and job["pairs"] == -2) for _, _, job in jobs), 8)
        rows, seeds = [], set()
        for _, suite, job in jobs:
            if not job or job["pairs"] <= 0:
                continue
            if job["native"] == "onchip":
                self.assertEqual(job["seed"], 18401 + (200 if suite == "replica" else 0)
                                 + 10 * (1, 24, 48).index(job["new_tokens"]))
            for i, task in enumerate(r.TASKS):
                self.assertNotIn(job["seed"] + i, seeds)
                seeds.add(job["seed"] + i)
                rows.append(dict(control=job["native"], suite=suite, task=task, wins=12, count=12,
                                 stable=job["native"] != "onchip", meets_60=job["native"] == "lean_dispatch"))
        memory = {suite: dict(within_v15=True) for suite in r.SUITES}
        verdict = r.summary(rows, memory, wide=True)["verdict"]
        self.assertTrue(verdict["native_meets_60"] and verdict["stable_vs_v12"])
        self.assertFalse(verdict["stable_vs_v17"])
        self.assertEqual(verdict["onchip_pairs"], 216)
        with self.assertRaisesRegex(ValueError, "incomplete onchip"):
            r.summary([row for row in rows if row["control"] != "onchip"], memory, wide=True)

    def test_archived_v16_pair_checks_reject_changed_output_or_gain(self):
        # v16 and v17 share the timed row schema. Exercise the delegated
        # verifier on an actual historical pair without claiming a new run.
        report = r.read(r.v16.ROOT / "direct/main_inc1.json")
        case = report["cases"][0]
        stock = r.v16.v11.reference()
        r.v16.check_case(report, case, "zh", 0, stock, set())
        for row, field, value in ((case["replacement"], "ids", []), (case, "meets_60", True),
                                  (case["timing"], "wins", -1), (case["logits"], "max_abs", 1.0)):
            with patch.dict(row, {field: value}), self.assertRaises(ValueError):
                r.v16.check_case(report, case, "zh", 0, stock, set())


if __name__ == "__main__":
    unittest.main()
