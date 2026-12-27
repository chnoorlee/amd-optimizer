"""CPU-only checks for v17's comparison labels, acceptance gates and device traces."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from amd_optimizer import bench17 as bench


class Comparisons(unittest.TestCase):
    def test_job_order_and_distinct_prompt_seeds(self):
        seen = set()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, base in (("direct", 17001), ("reuse", 17101)):
            for suite, offset in (("main", 0), ("replica", 200)):
                args = NS(jobs=list(bench._comparison_jobs(name, suite)), suite=suite,
                          compare=name, out=Path(tmp.name))
                jobs = list(bench.bench14._jobs(args))
                order = (1, 24, 48) if suite == "main" else (48, 24, 1)
                self.assertEqual([j[1] for j in jobs], [*order, 8])
                self.assertEqual(jobs[-1][:4], (name, 8, -2, 0))
                for control, length, pairs, seed, path in jobs[:-1]:
                    self.assertEqual((control, pairs), (name, 12))
                    self.assertEqual(path.name, f"{suite}_inc{length}.json")
                    self.assertEqual(seed, base + offset + {1: 0, 24: 10, 48: 20}[length])
                    prompt_seeds = set(range(seed, seed + 3))
                    self.assertTrue(seen.isdisjoint(prompt_seeds))
                    seen.update(prompt_seeds)

    def test_reject_mismatched_controls(self):
        plan = NS(checked=85, storage="mlp", embedding="embedding", attention_storage="packed")
        identity = ["device", "weights", "transformers"]
        for name, module in (("direct", bench.bench12), ("reuse", bench.bench16)):
            args = NS(compare=name)
            other = NS(**vars(plan))
            with patch.object(module, "load_plan", return_value=(other, None, *identity)):
                self.assertIs(bench._control(args, plan, identity), other)
                with self.assertRaisesRegex(RuntimeError, "checkpoint"):
                    bench._control(args, plan, ["device", "different", "transformers"])
                for key in ("storage", "checked", "embedding"):
                    with patch.object(other, key, None), self.assertRaisesRegex(RuntimeError, "storage"):
                        bench._control(args, plan, identity)
                if name == "reuse":
                    with patch.object(other, "attention_storage", None), self.assertRaisesRegex(
                            RuntimeError, "attention"):
                        bench._control(args, plan, identity)

    def test_stock_and_extra_prompts(self):
        request = object()
        with patch.object(bench.chat_validation, "_equivalence", return_value=[]) as check:
            list(bench._trials(request, "stock", -1, 0, False))
            self.assertEqual(list(check.call_args.args[1]), list(bench.chat.requests()))
            list(bench._trials(request, "stock", 0, 0, False))
            check.assert_called_with(request, None)
            for job, task, width in ((-1, "zh", 52), (0, "rewrite", 56)):
                check.return_value = [{"task": task, "native": {"input_length": width + 1}}]
                with self.assertRaisesRegex(RuntimeError, f"expected {width} input tokens"):
                    list(bench._trials(request, "stock", job, 0, False))

    def test_reject_prompt_length_drift_before_scoring(self):
        for task, n in (("zh", 52), ("en", 64), ("logs", 2033)):
            row = {"input_length": n + 1}
            with (patch.object(bench.chat, "requests", return_value=[(task, "prompt")]),
                  patch.object(bench.chat, "_case", return_value={"reference": row}),
                  self.assertRaisesRegex(RuntimeError, f"expected {n} input tokens")):
                list(bench._trials(None, "lean_dispatch", 12, 100, False))

    def test_only_stable_native_comparisons_can_meet_target(self):
        request = object()
        prompt = dict(bench.chat.requests())["logs"]
        fields = ("median_gain_pct", "median_ratio_gain_pct", "ci_low_pct",
                  "native_first_gain_pct", "custom_first_gain_pct")

        def meets(control, accepted=True, **changes):
            timing = dict.fromkeys(fields, 60.0)
            timing.update(changes)
            with patch.object(bench.chat, "_case", return_value=dict(
                    reference={"input_length": 2033}, accepted=accepted, timing=timing)) as case:
                row, = bench._trials(request, control, 12, 100, True)
                case.assert_called_once_with(request, "logs", prompt, 12, 102, require_exact=True)
                self.assertIs(row["stable_positive"], accepted)
                return row["meets_60"]

        self.assertTrue(meets("lean_dispatch"))
        self.assertFalse(meets("lean_dispatch", accepted=False))
        for name in ("direct", "reuse"):
            self.assertFalse(meets(name))
        for field in fields:
            self.assertFalse(meets("lean_dispatch", **{field: 59.99}))


class Profile(unittest.TestCase):
    def test_arm_specific_launches(self):
        for long in (False, True):
            self.assertEqual(bench._expected("lean_dispatch", long), {})
            v12 = bench._expected("direct", long)
            self.assertEqual(v12["_direct_gate12"], 28)
            self.assertEqual(v12["_sparse_down"], 196)
            v16 = bench._expected("reuse", long)
            self.assertEqual(v16["_attention_mm15"], 56)
            if long:
                self.assertEqual((v16["_stage16"], v16["_mma_gate16"], v16["_mma_down16"]),
                                 (336, 224, 112))
            else:
                self.assertEqual((v16["_mma_gate14"], v16["_mma_down14"]), (28, 28))
            v17 = bench._expected("onchip", long)
            self.assertEqual((v17["_mma_gate17"], v17["_mma_down17"]), (28, 28))
            self.assertNotIn("_stage16", v17)
            self.assertEqual(v17["_attention_mm15"], 56 if long else 28)
            self.assertEqual(v17.get("_attention_o17", 0), 0 if long else 28)
            self.assertEqual(v17.get("_down9_merge", 0), 0 if long else 28)
            self.assertEqual(v17.get("_merge", 0), 196 if long else 0)
        with self.assertRaises(ValueError):
            bench._expected("unknown", False)

    def test_profile_rejects_missing_extra_or_cross_arm_launches(self):
        def trace(arm, custom=True, valid=True):
            return dict(task="logs", custom=custom, output=dict(input_length=2033), valid=valid,
                        kernels={"vendor_kernel": 1, **bench._expected(arm, True)})

        rows = [trace("reuse", False), trace("onchip"), trace("reuse"), trace("onchip", False),
                trace("onchip"), trace("onchip"), trace("onchip"), trace("onchip", valid=False)]
        del rows[4]["kernels"]["_mma_gate17"]
        rows[5]["kernels"]["_stage16"] = 336
        rows[6]["kernels"]["_attention_mm15"] = 55
        with patch.object(bench, "_profile", return_value=rows), patch("builtins.print"):
            actual = [r["valid"] for r in bench._trials(None, "reuse", -2, 0, False)]
        self.assertEqual(actual, [True, True] + [False] * 6)

    def test_failed_profile_cannot_publish_complete_report(self):
        ops = [dict(kind="qkv", checked=3), dict(kind="o", checked=1)] * 28
        plan = NS(prefill=NS(single=True), checked=85, checked_bytes=1, storage={}, embedding={},
                  attention_storage=ops, model=NS(config=NS(_attn_implementation="sdpa")))
        row = dict(task="zh", custom=True, valid=True, output=dict(input_length=52), kernels={})
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(bench.torch.cuda, "device_count", return_value=1),
            patch.object(bench.torch.cuda, "reset_peak_memory_stats"),
            patch.object(bench.torch.cuda, "synchronize"),
            patch.object(bench.torch.cuda, "memory_allocated", return_value=1),
            patch.object(bench.plan17, "load_plan", return_value=(plan, None, {}, {}, "mock")),
            patch.object(bench, "sources", return_value={}),
            patch.object(bench, "version", return_value="mock"),
            patch.object(bench, "_control"),
            patch.object(bench, "_config"),
            patch.object(bench, "_profile", return_value=[row]),
            patch("builtins.print"),
        ):
            args = NS(out=Path(tmp), jobs=["reuse,8,-2,0,profile"], compare="reuse", suite="main",
                      backend="cuda", memory=False, memory_only=False, only_long=False)
            with self.assertRaisesRegex(RuntimeError, "validation failed"):
                bench.run(args)
            report = json.loads((args.out / "main_profile.json").read_text(encoding="utf-8"))
            self.assertFalse(report["complete"])
            self.assertFalse(report["cases"][0]["valid"])
