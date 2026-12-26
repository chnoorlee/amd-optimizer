import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from amd_optimizer.chat import _case, requests
from amd_optimizer.chat_audit import main, verify


def example(variant="direct", revision=2, seed=1, tokens=2, custom_times=()):
    times = iter(custom_times)
    projection = variant in ("down", "residual", "stream")

    def run(prompt, custom, *, inspect=False):
        fused = custom and variant not in ("dispatch", "lean_dispatch")
        row = dict(
            ids=list(range(8, 8 + tokens)),
            text="ok",
            input_length=4,
            total_ms=(80 if inspect else next(times, 80)) if custom else 100,
            rope_calls=28 * tokens if fused else 0,
            norm_calls=57 * tokens if fused else 0,
        )
        if revision >= 2:
            row.update(
                layer_calls=28 * tokens if custom and variant != "exact_mean" else 0,
                square_calls=28 * tokens if custom and variant == "square" else 0,
            )
        if revision >= 3:
            lean = custom and variant in (
                "lean",
                "lean_dispatch",
                "mlp",
                "gemv",
                "decode",
                "qkv",
                "gateup",
                "fused",
                "down",
                "residual",
                "stream",
            )
            row["decode_calls"] = 28 * (tokens - 1) if lean else 0
        if revision >= 4:
            row["swiglu_calls"] = (
                28 * tokens if custom and variant in ("mlp", "gemv", "decode", "qkv") else 0
            )
            row["gemv_calls"] = {"gemv": 2, "decode": 1, "qkv": 1}.get(variant, 0) * row[
                "decode_calls"
            ]
        if revision >= 5:
            row.update(gateup_calls=0, norm7_calls=0)
            if custom and (variant in ("gateup", "fused") or projection):
                row.update(
                    swiglu_calls=28,
                    gemv_calls=28 * (tokens - 1),
                    gateup_calls=28 * (tokens - 1),
                    norm7_calls=57 * (tokens - 1) if variant != "gateup" else 0,
                )
        if revision >= 6:
            down = 28 * (tokens - 1) if custom and projection else 0
            row.update(down_calls=down, out_calls=0 if variant == "down" else down)
        return (row, torch.ones(tokens, 16)) if inspect else row

    with redirect_stdout(io.StringIO()):
        strict = projection or variant in ("mlp", "gemv", "decode", "qkv", "gateup", "fused")
        cases = [
            _case(run, key, prompt, 10, seed + i, require_exact=strict)
            for i, (key, prompt) in enumerate(requests())
        ]
    return dict(
        mode="qwen2_chat_pairs",
        complete=True,
        all_accepted=True,
        cases=cases,
        model=dict(
            architecture="Qwen2ForCausalLM",
            layers=28,
            hidden=3584,
            inner=18944,
            weights_sha256="a" * 64,
            config_sha256="b" * 64,
        ),
        transformers="5.27.1",
        kernels="0.19.3",
        device=dict(
            backend="cuda", name="test GPU", arch="89", torch="2.8", triton="3.4", runtime="12.8"
        ),
        protocol=dict(
            revision=revision,
            variant=variant,
            backend="model.generate",
            precision="bf16",
            batch=1,
            cache="dynamic",
            attention="sdpa",
            graph=False,
            compile=False,
            warmup=1,
            include_patch=True,
            include_text=True,
            greedy=True,
            pairs=10,
            seed=seed,
            new_tokens=tokens,
        ),
    )


class ChatAuditTests(unittest.TestCase):
    def test_residual_counts_and_schema(self):
        for variant in ("down", "residual", "stream"):
            with self.subTest(variant=variant):
                report = example(variant, 6, tokens=48)
                self.assertTrue(verify(report))
                case = report["cases"][1]
                for row, key in (
                    (case["reference"], "down_calls"),
                    (case["replacement"], "out_calls"),
                    (case["samples"][0]["native"], "out_calls"),
                    (case["samples"][0]["custom"], "down_calls"),
                ):
                    row[key] += 1
                    with self.assertRaisesRegex(ValueError, key):
                        verify(report)
                    row[key] -= 1
                case["logits_sha256"][1] = "0" * 64
                with self.assertRaisesRegex(ValueError, "strict output match"):
                    verify(report)
                with self.assertRaisesRegex(ValueError, "variant"):
                    verify(example(variant, 5))
        for key in ("down_calls", "out_calls"):
            report = example("fused", 6)
            self.assertTrue(verify(report))
            del report["cases"][0]["replacement"][key]
            with self.assertRaisesRegex(ValueError, key):
                verify(report)
            old = example("fused", 5)
            old["cases"][0]["reference"][key] = 0
            with self.assertRaisesRegex(ValueError, key):
                verify(old)

    def test_joint_decode_counts(self):
        for variant in ("gateup", "fused"):
            report = example(variant, 5, tokens=24)
            self.assertTrue(verify(report))
            case = report["cases"][0]
            sample = case["samples"][-1]
            for row, key in (
                (case["reference"], "gateup_calls"),
                (case["replacement"], "norm7_calls"),
                (sample["native"], "norm7_calls"),
                (sample["custom"], "gateup_calls"),
                (sample["custom"], "swiglu_calls"),
                (sample["custom"], "gemv_calls"),
                (sample["custom"], "norm_calls"),
            ):
                with self.subTest(variant=variant, key=key):
                    row[key] += 1
                    with self.assertRaisesRegex(ValueError, key):
                        verify(report)
                    row[key] -= 1
            case["logits_sha256"][0] = "0" * 64
            with self.assertRaisesRegex(ValueError, "strict output match"):
                verify(report)
            with self.assertRaisesRegex(ValueError, "variant"):
                verify(example(variant, 4))

    def test_joint_count_schema_for_old_variants(self):
        for key in ("gateup_calls", "norm7_calls"):
            report = example("qkv", 5)
            self.assertTrue(verify(report))
            del report["cases"][0]["samples"][0]["native"][key]
            with self.assertRaisesRegex(ValueError, key):
                verify(report)
            old = example("qkv", 4)
            old["cases"][0]["replacement"][key] = 0
            with self.assertRaisesRegex(ValueError, key):
                verify(old)

    def test_strict_ids_cannot_exceed_vocab(self):
        r = example("qkv", 4)
        for name in ("reference", "replacement"):
            r["cases"][0][name]["ids"][0] = 152064
        with self.assertRaisesRegex(ValueError, "outside vocabulary"):
            verify(r)

    def test_strict_preflight_rejects_signed_zero_and_nonfinite(self):
        for changed in (-0.0, float("nan"), float("inf"), 0.001):

            def run(prompt, custom, *, inspect=False):
                self.assertTrue(inspect, "unexpected timing after failed preflight")
                row = dict(ids=[1], text="ok", input_length=1)
                return row, torch.tensor([[1.0, changed if custom else 0.0]])

            with self.subTest(value=changed), self.assertRaisesRegex(RuntimeError, "before timing"):
                _case(run, "zh", "x", 12, 1, require_exact=True)

    def test_strict_rejects_output_drift_in_timing(self):
        for field, value in (("ids", [2]), ("text", "drift"), ("input_length", 2)):

            def run(prompt, custom, *, inspect=False):
                row = dict(ids=[1], text="ok", input_length=1, total_ms=2)
                if inspect:
                    return row, torch.ones(1, 16)
                if custom:
                    row[field] = value
                return row

            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "during timing"):
                _case(run, "zh", "x", 12, 1, require_exact=True)

    def test_variants(self):
        self.assertTrue(verify(example("exact_mean", 1)))
        for variant in ("exact_mean", "direct", "square", "dispatch", "lean", "lean_dispatch"):
            with self.subTest(variant=variant):
                self.assertTrue(verify(example(variant)))

    def test_lean_control_counts(self):
        control = example("lean_dispatch")
        control["protocol"]["variant"] = "lean"
        with self.assertRaisesRegex(ValueError, "rope_calls"):
            verify(control)

    def test_mlp_counters_and_target(self):
        for variant, count in (("mlp", 0), ("gemv", 1288), ("decode", 644), ("qkv", 644)):
            with self.subTest(variant=variant):
                report = example(variant, 4, tokens=24)
                self.assertTrue(verify(report))
                self.target(report, example(variant, 4, tokens=24, seed=2), status=0)
                case = report["cases"][0]
                row = case["samples"][-1]
                self.assertEqual(row["custom"]["gemv_calls"], count)
                for data, key, value in (
                    (case["reference"], "swiglu_calls", 672),
                    (case["replacement"], "swiglu_calls", 644),
                    (row["native"], "gemv_calls", False),
                    (row["custom"], "gemv_calls", count + 1),
                    (row["custom"], "decode_calls", 0),
                ):
                    old, data[key] = data[key], value
                    with self.assertRaisesRegex(ValueError, key):
                        verify(report)
                    data[key] = old
                with self.assertRaisesRegex(ValueError, "variant"):
                    verify(example(variant, 3))

    def test_mlp_count_schema(self):
        report = example("lean", 4)
        self.assertTrue(verify(report))
        report["protocol"]["revision"] = 3
        with self.assertRaisesRegex(ValueError, "swiglu_calls schema"):
            verify(report)
        for key in ("swiglu_calls", "gemv_calls"):
            old = example()
            old["cases"][-1]["reference"][key] = 0
            with self.assertRaisesRegex(ValueError, key):
                verify(old)
            current = example("mlp", 4)
            del current["cases"][0]["samples"][0]["native"][key]
            with self.assertRaisesRegex(ValueError, key):
                verify(current)

    def test_strict_logits(self):
        first, second = example("mlp", 4), example("mlp", 4, seed=2)
        case = second["cases"][0]
        for hashes in (["0" * 64], ["!" * 64] * 2, ["1" * 64, "2" * 64]):
            case["logits_sha256"] = hashes
            with self.assertRaises(ValueError):
                verify(second)
        case["logits_sha256"] = ["0" * 64] * 2
        self.assertTrue(verify(second))
        self.assertIn("reference logits SHA256", self.target(first, second, status=1))
        del case["logits_sha256"]
        with self.assertRaises(ValueError):
            verify(second)

    def test_single_token_path_counts(self):
        downgraded = example("lean", 3)
        downgraded["protocol"]["revision"] = 2
        with self.assertRaisesRegex(ValueError, "decode count schema"):
            verify(downgraded)
        for variant in ("lean", "lean_dispatch", "direct"):
            with self.subTest(variant=variant):
                report = example(variant, 3)
                self.assertTrue(verify(report))
                report["cases"][0]["samples"][2]["custom"]["decode_calls"] += 1
                with self.assertRaisesRegex(ValueError, "decode_calls"):
                    verify(report)

    def test_tampering(self):
        report = example("square")
        case = report["cases"][0]
        row = case["samples"][0]
        for obj, field, value in (
            (report, "complete", False),
            (report, "all_accepted", False),
            (report["protocol"], "graph", True),
            (report["protocol"], "compile", True),
            (report["protocol"], "pairs", 12),
            (report["model"], "architecture", "OtherForCausalLM"),
            (report["model"], "layers", 2),
            (report["model"], "hidden", 4096),
            (report["model"], "inner", 18944.0),
            (case["reference"], "ids", [1, 2]),
            (case["replacement"], "square_calls", 0),
            (case["logits"], "max_relative_l2", 0.001),
            (case["timing"], "ci_low_pct", 1),
            (case, "prompt", ""),
            (row, "first", "custom" if row["first"] == "native" else "native"),
            (row["custom"], "layer_calls", 3),
            (row["native"], "norm_calls", 1),
            (row["native"], "total_ms", 70),
            (row["custom"], "matched", False),
        ):
            with self.subTest(field=field):
                old, obj[field] = obj[field], value
                with self.assertRaises(ValueError):
                    verify(report)
                obj[field] = old

    def test_consistent_rejections(self):
        report = example()
        case = report["cases"][0]
        report["all_accepted"] = case["valid"] = case["accepted"] = False
        sample = case["samples"][0]["native"]
        sample["matched"] = False
        self.assertFalse(verify(report))
        sample["matched"] = True
        case["logits"].update(max_abs=0.1, max_relative_l2=0.001, max_peak_ratio=0.001)
        self.assertFalse(verify(report))
        case["logits"] = None
        case["replacement"]["text"] = "different"
        self.assertFalse(verify(report))

    def target(self, *reports, status):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as output:
            for i, report in enumerate(reports):
                Path(folder, f"{i}.json").write_text(json.dumps(report), encoding="utf8")
            code = main(["--target-7b", str(Path(folder, "*.json"))])
            self.assertEqual(code, status, output.getvalue())
            return output.getvalue()

    def test_target_threshold(self):
        first = example()
        out = self.target(first, example(seed=2), status=0)
        self.assertIn("wins=60/60 pairs >=20%=60/60", out)
        second = example(seed=2, custom_times=[81] * 3)
        self.assertTrue(verify(second))
        self.assertEqual(second["cases"][0]["timing"]["median_gain_pct"], 20)
        out = self.target(first, second, status=1)
        self.assertIn("wins=60/60 pairs >=20%=57/60", out)

    def test_target_replica_checks(self):
        first = example()
        self.target(first, status=1)
        self.target(first, first, status=1)
        self.target(first, example("dispatch", seed=2), status=1)
        self.target(first, example(seed=2, tokens=3), status=1)
        for key in ("weights_sha256", "config_sha256"):
            other = example(seed=2)
            other["model"][key] = "d" * 64
            self.target(first, other, status=1)
        for key, val in (("ids", [1, 2]), ("text", "different"), ("input_length", 7)):
            other = example(seed=2)
            for name in ("reference", "replacement"):
                other["cases"][-1][name][key] = val
            self.assertTrue(verify(other))
            self.target(first, other, status=1)

    def test_target_lean(self):
        first = example("lean")
        self.target(first, example("lean", seed=2), status=0)
        self.target(first, example("direct", seed=2), status=1)
        self.target(example("lean_dispatch"), example("lean_dispatch", seed=2), status=1)

    def test_target_environment(self):
        first, other = example(), example(seed=2)
        for obj, keys in (
            (other, ("transformers", "kernels")),
            (other["device"], ("backend", "name", "arch", "torch", "triton", "runtime")),
        ):
            for key in keys:
                with self.subTest(key=key):
                    original, obj[key] = obj[key], "rocm" if key == "backend" else "different"
                    self.target(first, other, status=1)
                    obj[key] = original
        del other["device"]["torch"]
        self.target(first, other, status=1)
        del first["device"]["torch"]
        self.target(first, other, status=0)
        del first["kernels"], other["kernels"]
        self.target(first, other, status=1)
