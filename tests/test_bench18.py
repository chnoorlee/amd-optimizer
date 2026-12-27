"""Exercise v18 plan selection, version labels, paired controls and trace rejection."""
from functools import partial
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from amd_optimizer import attention18, bench17, gemm17, gemm18, plan17


class TestWide18(unittest.TestCase):
    def test_bindings_and_dispatch(self):
        for wide, module in ((False, gemm17), (True, gemm18)):
            ops = [NS(prefill=object()) for _ in range(28)]
            projections = [partial(attention18.prefill, op=op) if wide else op.prefill for op in ops]
            bindings = [(None, NS(project_qkv=p)) for p in projections]
            prefill = plan17.OnchipPrefill()
            if wide:
                prefill.mlp = module
            plan = NS(prefill=prefill, gemvs=ops, bindings=[*bindings, ("final_norm", object())])
            plan17.validate_bindings(plan, wide)
            with self.assertRaisesRegex(RuntimeError, "MLP"):
                plan17.validate_bindings(plan, not wide)
            bindings[-1][1].project_qkv = projections[0]
            with self.assertRaisesRegex(RuntimeError, "QKV"):
                plan17.validate_bindings(plan, wide)
            with (patch.object(module, "gate_up") as gate, patch.object(module, "down_residual") as down,
                  patch.object(plan17.MatrixPrefill, "bind") as parent):
                run = prefill.bind("joint", "down")
                for m in (52, 64, 2033):
                    x = NS(size=lambda dim: m)
                    self.assertIs(run(x, "residual", None), down.return_value)
                    gate.assert_called_with(x, "joint")
                    down.assert_called_with(gate.return_value, "down", "residual")
                m = 56
                self.assertIs(run(x, "residual", None), parent.return_value.return_value)
                self.assertEqual((prefill.calls, prefill.down_calls), (3, 3))

    def test_source_labels_and_control_seeds(self):
        self.assertEqual(set(bench17.sources(True)) - set(bench17.sources()),
                         {"gemm18.py", "attention18.py"})
        seeds = set()
        for control in ("direct", "reuse", "onchip"):
            for suite in ("main", "replica"):
                jobs = list(bench17._comparison_jobs(control, suite, True))
                self.assertEqual(jobs[-1], f"{control},8,-2,0,profile")
                for job in jobs[:-1]:
                    arm, n, k, seed, label = job.split(",")
                    self.assertEqual((arm, k, label), (control, "12", "inc" + n))
                    current = set(range(int(seed), int(seed) + 3))
                    self.assertTrue(current.isdisjoint(seeds))
                    seeds.update(current)
        self.assertEqual(len(seeds), 54)

    def test_onchip_control_loads_v17(self):
        plan = NS(storage={}, embedding={}, checked=85, attention_storage=["a"])
        with patch.object(plan17, "load_plan", return_value=(plan, None, 1)) as loader:
            args = NS(wide=True, compare="onchip")
            self.assertIs(bench17._control(args, plan, [1]), plan)
            loader.assert_called_once_with(args)

    def test_short_rejects_old_down_trace(self):
        actual = bench17._expected("wide", False)
        self.assertEqual(actual["_fused_down18"], 28)
        self.assertTrue({"_down9_merge", "_mma_down17"}.isdisjoint(actual))
        self.assertEqual(bench17._expected("wide", True), bench17._expected("onchip", True))
        rows = [dict(task="zh", output={"input_length": 52}, custom=c, valid=True,
                     kernels=bench17._expected(arm, False))
                for c, arm in ((False, "onchip"), (True, "wide"), (True, "onchip"), (False, "wide"))]
        with patch.object(bench17, "_profile", return_value=rows), patch("builtins.print"):
            valid = [r["valid"] for r in bench17._trials(None, "onchip", -2, 0, False, "wide")]
        self.assertEqual(valid, [True, True, False, False])
