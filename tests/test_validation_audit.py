from contextlib import redirect_stdout
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from amd_optimizer import chat
from amd_optimizer.chat_validation import extra_prompts, source_sha256
from amd_optimizer.validation_audit import _attribution_target, main, verify

PROJECTIONS = ("down", "residual", "stream")


def example(
    mode,
    variant="lean",
    legacy=False,
    *,
    revision=3,
    control=None,
    tokens=24,
    seed=71,
    custom_times=(),
):
    times = iter(custom_times)
    count = 64 if mode == "equivalence" else tokens
    if control is None:
        control = {"direct": "dispatch", "lean": "lean_dispatch", "mlp": "lean"}.get(variant, "mlp")
    report = dict(
        mode=mode,
        complete=True,
        passed=True,
        graph=False,
        compile=False,
        precision="bf16",
        cache="dynamic",
        new_tokens=count,
        custom=variant,
        device=dict(backend="cuda", name="test", arch="89"),
        transformers="5.27.1",
        kernels="0.19.3",
        native=control if mode == "attribution" else "original",
        model=dict(
            architecture="Qwen2ForCausalLM",
            layers=28,
            hidden=3584,
            inner=18944,
            weights_sha256="a" * 64,
            config_sha256="b" * 64,
        ),
        cases=[],
    )
    if not legacy:
        report["revision"] = revision
        if revision >= 5:
            report["source_sha256"] = "d" * 64
            report["device"].update(torch="2.8", triton="3.4", runtime="12.8")

    def run(text, custom, *, inspect=False):
        active = report["custom" if custom else "native"]
        layers = active != "original"
        kernels = active not in ("original", "dispatch", "lean_dispatch")
        row = dict(
            ids=list(range(count)),
            input_length=6,
            text="ok",
            total_ms=(80 if inspect else next(times, 80)) if custom else 100,
            rope_calls=28 * count if kernels else 0,
            norm_calls=57 * count if kernels else 0,
            layer_calls=28 * count if layers else 0,
            square_calls=0,
        )
        if not legacy:
            decode = active in (
                "lean",
                "lean_dispatch",
                "mlp",
                "gemv",
                "decode",
                "qkv",
                "gateup",
                "fused",
                *PROJECTIONS,
            )
            row["decode_calls"] = 28 * (count - 1) if decode else 0
            if revision >= 4:
                row["swiglu_calls"] = (
                    28 * count if active in ("mlp", "gemv", "decode", "qkv") else 0
                )
                row["gemv_calls"] = {"gemv": 2, "decode": 1, "qkv": 1}.get(active, 0) * row[
                    "decode_calls"
                ]
            if revision >= 5:
                row.update(gateup_calls=0, norm7_calls=0)
                if active in ("gateup", "fused", *PROJECTIONS):
                    row.update(
                        swiglu_calls=28,
                        gemv_calls=28 * (count - 1),
                        gateup_calls=28 * (count - 1),
                        norm7_calls=57 * (count - 1) if active != "gateup" else 0,
                    )
            if revision >= 6:
                row["down_calls"] = 28 * (count - 1) if active in PROJECTIONS else 0
                row["out_calls"] = 28 * (count - 1) if active in PROJECTIONS[1:] else 0
        return (row, torch.ones(count, 8)) if inspect else row

    cases = report["cases"]
    if mode == "equivalence":
        for task, prompt in extra_prompts():
            case = dict(
                task=task,
                prompt=prompt,
                native=run(prompt, False),
                shape=[64, 152064],
                dtype="torch.float32",
                logits_sha256=["c" * 64] * 2,
                logits=dict(valid=True, max_abs=0, max_relative_l2=0, max_peak_ratio=0),
                exact=True,
            )
            case["direct" if legacy else "custom"] = run(prompt, True)
            cases.append(case)
    elif mode == "profile":
        prompt = next(chat.requests())[1]
        for custom in (False, True):
            ours = dict(_rotate=672, _norm=1368) if custom else {}
            if custom and variant in ("mlp", "gemv", "decode", "qkv"):
                ours["_swiglu"] = 672
                if variant != "mlp":
                    ours["_qkv" if variant == "qkv" else "_gemv"] = (
                        1288 if variant == "gemv" else 644
                    )
            if custom and variant in ("gateup", "fused"):
                ours.update(_qkv=644, _gateup=644, _swiglu=28)
                if variant == "fused":
                    ours.update(_norm=57, _norm7=1311)
            if custom and variant in PROJECTIONS:
                ours.update(_norm=57, _norm7=1311, _swiglu=28)
                ours["_project"] = 644 if variant == "down" else 1288
                ours["_stream" if variant == "stream" else "_gateup"] = 644
                ours["_qkv"] = 644
            cases.append(
                dict(
                    custom=custom,
                    prompt=prompt,
                    request=run(prompt, custom),
                    graph={},
                    cuda_events=6500,
                    launches=dict(cudaLaunchKernel=4800),
                    ours=ours,
                    passed=True,
                )
            )
    else:
        report.update(pairs=12, seed=seed)
        with redirect_stdout(io.StringIO()):
            for i, (task, prompt) in enumerate(chat.requests()):
                strict = variant in (
                    "mlp", "gemv", "decode", "qkv", "gateup", "fused", *PROJECTIONS
                )
                cases.append(chat._case(run, task, prompt, 12, seed + i, require_exact=strict))
        report["passed"] = all(c["accepted"] for c in cases)
    return report


class ValidationAuditTests(unittest.TestCase):
    def test_projection_paths(self):
        for variant in PROJECTIONS:
            with self.subTest(variant=variant):
                self.assertTrue(verify(example("equivalence", variant, revision=6)))
                report = example("profile", variant, revision=6)
                self.assertTrue(verify(report))
                case = report["cases"][1]
                for key in case["ours"]:
                    case["ours"][key] -= 1
                    with self.assertRaisesRegex(ValueError, "profile decision"):
                        verify(report)
                    case["ours"][key] += 1
                case["cuda_events"] = sum(case["ours"].values()) - 1
                with self.assertRaisesRegex(ValueError, "CUDA events"):
                    verify(report)
                report["revision"] = 5
                with self.assertRaisesRegex(ValueError, "variant"):
                    verify(report)

    def test_projection_controls(self):
        for variant, control in product(PROJECTIONS, ("lean_dispatch", "fused", "down", "residual")):
            with self.subTest(variant=variant, control=control):
                report = example("attribution", variant, revision=6, control=control)
                allowed = control in ("lean_dispatch", "fused") or (variant, control) in (
                    ("residual", "down"),
                    ("stream", "residual"),
                )
                if not allowed:
                    with self.assertRaisesRegex(ValueError, "native"):
                        verify(report)
                    continue
                self.assertTrue(verify(report))
                report["cases"][0]["samples"][0]["native"]["down_calls"] += 1
                with self.assertRaisesRegex(ValueError, "down_calls"):
                    verify(report)

    def test_suite_40(self):
        kwargs = dict(variant="residual", revision=6)
        exact = example("equivalence", **kwargs)
        profile = example("profile", **kwargs)
        args = dict(mode="attribution", control="lean_dispatch", **kwargs)
        runs = [
            example(**args, tokens=n, seed=seed, custom_times=[60] * 36)
            for n, seed in product((24, 48), (11, 12))
        ]
        suite = [exact, profile, *runs]
        out = self.target(*suite, flag="--suite-40", status=0)
        self.assertEqual(out.count("pairs >=40%=72/72"), 2)
        self.target(*runs[:2], flag="--target-40", status=0)
        self.target(*suite[1:], flag="--suite-40", status=1)
        self.target(*suite[:-1], flag="--suite-40", status=1)
        weak = example(**args, tokens=48, seed=12, custom_times=[61] * 4 + [60] * 32)
        self.assertEqual(weak["cases"][0]["timing"]["median_gain_pct"], 40)
        self.assertLess(weak["cases"][0]["timing"]["ci_low_pct"], 40)
        self.target(runs[2], weak, flag="--target-40", status=1)
        self.target(*suite[:-1], weak, flag="--suite-40", status=1)
        self.target(*suite, flag="--suite-30", status=1)
        del runs[0]["source_sha256"]
        self.assertIn("source_sha256", self.target(*runs[:2], flag="--target-40", status=1))

    def test_target_40_requires_matched_rev6_projections(self):
        for variant, revision, control, reason in (
            ("fused", 5, "lean_dispatch", "rev6 Down GEMV"),
            ("fused", 6, "lean_dispatch", "rev6 Down GEMV"),
            ("down", 6, "fused", "lean_dispatch"),
            ("stream", 6, "residual", "lean_dispatch"),
        ):
            with self.subTest(variant=variant, control=control):
                runs = [
                    example(
                        "attribution",
                        variant,
                        revision=revision,
                        control=control,
                        seed=seed,
                        custom_times=[60] * 36,
                    )
                    for seed in (71, 73)
                ]
                self.assertIn(reason, self.target(*runs, flag="--target-40", status=1))

    def test_profile_event_count_bound(self):
        for variant in ("qkv", "gateup", "fused"):
            report = example("profile", variant, revision=5)
            case = report["cases"][1]
            case["cuda_events"] = sum(case["ours"].values())
            self.assertTrue(verify(report))
            case["cuda_events"] -= 1
            with self.assertRaisesRegex(ValueError, "CUDA events"):
                verify(report)
        old = example("profile", "qkv", revision=4)
        old["cases"][1]["cuda_events"] = 2500
        self.assertTrue(verify(old))

    def test_joint_equivalence_and_profile(self):
        for variant in ("gateup", "fused"):
            report = example("equivalence", variant, revision=5)
            self.assertTrue(verify(report))
            del report["cases"][-1]["native"]["norm7_calls"]
            with self.assertRaisesRegex(ValueError, "norm7_calls"):
                verify(report)
            report = example("profile", variant, revision=5)
            self.assertTrue(verify(report))
            ours = report["cases"][1]["ours"]
            for kernel in ours:
                with self.subTest(variant=variant, kernel=kernel):
                    ours[kernel] += 1
                    with self.assertRaisesRegex(ValueError, "profile decision"):
                        verify(report)
                    ours[kernel] -= 1
            report["revision"] = 4
            with self.assertRaisesRegex(ValueError, "variant"):
                verify(report)

    def test_joint_controls(self):
        for variant, control, tokens in product(
            ("gateup", "fused"), ("lean_dispatch", "qkv", "gateup", "lean"), (24, 48)
        ):
            with self.subTest(variant=variant, control=control, tokens=tokens):
                report = example("attribution", variant, revision=5, control=control, tokens=tokens)
                if variant == control or control == "lean":
                    with self.assertRaisesRegex(ValueError, "native"):
                        verify(report)
                    continue
                self.assertTrue(verify(report))
                row = report["cases"][0]["samples"][0]["native"]
                row["gateup_calls"] += 1
                with self.assertRaisesRegex(ValueError, "gateup_calls"):
                    verify(report)

    def target(self, *reports, status, flag="--target-30"):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as output:
            for i, report in enumerate(reports):
                Path(folder, f"{i}.json").write_text(json.dumps(report), encoding="utf8")
            code = main([flag, str(Path(folder, "*.json"))])
            self.assertEqual(code, status, output.getvalue())
            return output.getvalue()

    def test_target_30(self):
        for variant in ("gateup", "fused"):
            args = dict(mode="attribution", variant=variant, revision=5, control="lean_dispatch")
            first = example(**args, custom_times=[70] * 36)
            second = example(**args, seed=73, custom_times=[70] * 36)
            self.assertIn("pairs >=30%=72/72", self.target(first, second, status=0))
            second = example(**args, seed=73, custom_times=[71] * 4 + [70] * 32)
            timing = second["cases"][0]["timing"]
            self.assertEqual(timing["median_gain_pct"], 30)
            self.assertLess(timing["ci_low_pct"], 30)
            self.assertIn("pairs >=30%=68/72", self.target(first, second, status=1))
            self.target(first, second, status=0, flag="--target-7b")
            self.assertIn("distinct seeds", self.target(first, first, status=1))
            unstable = example(**args, seed=73, custom_times=[100] * 36)
            self.assertIn("pairs >=30%=36/72", self.target(first, unstable, status=1))

    def test_target_30_excludes_nonmatched_controls_and_old_kernels(self):
        for variant, revision, control, reason in (
            ("qkv", 4, "lean_dispatch", "rev5 Gate-Up"),
            ("qkv", 5, "lean_dispatch", "rev5 Gate-Up"),
            ("gateup", 5, "qkv", "lean_dispatch"),
            ("fused", 5, "gateup", "lean_dispatch"),
        ):
            runs = [
                example(
                    "attribution",
                    variant,
                    revision=revision,
                    control=control,
                    seed=seed,
                    custom_times=[60] * 36,
                )
                for seed in (71, 73)
            ]
            self.assertIn(reason, self.target(*runs, status=1))

    def test_suite_30_requires_both_lengths_exact_and_profile(self):
        kwargs = dict(variant="fused", revision=5)
        exact = example("equivalence", **kwargs)
        profile = example("profile", **kwargs)
        runs = [
            example(
                "attribution",
                **kwargs,
                control="lean_dispatch",
                tokens=n,
                seed=seed,
                custom_times=[68] * 36,
            )
            for n, seed in product((24, 48), (11, 12))
        ]
        suite = [exact, profile, *runs]
        self.target(*suite, flag="--suite-30", status=0)
        slow_long = example(
            "attribution",
            **kwargs,
            control="lean_dispatch",
            tokens=48,
            seed=12,
            custom_times=[71] * 36,
        )
        self.assertTrue(verify(slow_long))
        self.assertIn(
            "suite target rejected",
            self.target(*suite[:-1], slow_long, flag="--suite-30", status=1),
        )
        for report, path in product(runs[2:], ("reference", "replacement")):
            report["cases"][1][path]["ids"][0] = 17
        self.assertIn("generation prefix", self.target(*suite, flag="--suite-30", status=1))
        for report, path in product(runs[2:], ("reference", "replacement")):
            report["cases"][1][path]["ids"][0] = 0
        for removed in (0, 1, 2, 5):
            self.target(*suite[:removed], *suite[removed + 1 :], flag="--suite-30", status=1)
        exact["source_sha256"] = "f" * 64
        self.target(*suite, flag="--suite-30", status=1)
        exact["source_sha256"] = profile["source_sha256"]
        for c in profile["cases"]:
            c["request"]["text"] = "another response"
        self.target(*suite, flag="--suite-30", status=1)

    def test_source_tracks_kernels_and_normalizes_line_endings(self):
        with TemporaryDirectory() as tmp:
            for name in ("chat", "chat_validation", "eager", "paired", "bench"):
                Path(tmp, name + ".py").write_bytes(b"\n")
            p = Path(tmp, "qwen_gateup.py")
            p.write_bytes(b"# impl\n")
            tag = source_sha256(tmp)
            p.write_bytes(b"# impl\r\n")
            self.assertEqual(tag, source_sha256(tmp))
            p.write_bytes(b"# new impl\n")
            self.assertNotEqual(tag, source_sha256(tmp))

    def test_target_30_requires_source_and_runtime(self):
        args = dict(mode="attribution", variant="fused", revision=5, control="lean_dispatch")
        first = example(**args, custom_times=[70] * 36)
        second = example(**args, seed=73, custom_times=[70] * 36)
        for value in (None, 3, "d" * 63, "D" * 64, "z" * 64, "a" * 64):
            with self.subTest(source=value), self.assertRaisesRegex(ValueError, "source_sha256"):
                _attribution_target([first, dict(second, source_sha256=value)], threshold=30)
        for key in ("torch", "triton", "runtime"):
            for value in (None, "  ", "different"):
                changed = dict(second, device={**second["device"], key: value})
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    _attribution_target([first, changed], threshold=30)
            old = [dict(r, device=r["device"].copy()) for r in (first, second)]
            for run in old:
                del run["device"][key]
            with self.assertRaisesRegex(ValueError, key):
                _attribution_target(old, threshold=30)
            with redirect_stdout(io.StringIO()):
                self.assertTrue(_attribution_target(old))
        del first["source_sha256"], second["source_sha256"]
        self.assertIn("source_sha256", self.target(first, second, status=1))
        self.target(first, second, status=0, flag="--target-7b")

    def test_target_30_historical_source_bound_to_exact_bytes(self):
        args = dict(mode="attribution", variant="fused", revision=5, control="lean_dispatch")
        first = example(**args, custom_times=[70] * 36)
        second = example(**args, seed=73, custom_times=[70] * 36)
        del first["source_sha256"]
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as output:
            path = Path(folder, "first.json")
            other = Path(folder, "second.json")
            manifest = Path(folder, "fusion_sources.json")
            raw = json.dumps(first, indent=2).encode() + b"\r\n"
            path.write_bytes(raw)
            other.write_bytes(json.dumps(second).encode())
            argv = ["--target-30", str(path), str(other)]
            record = {"source_sha256": second["source_sha256"], "snapshot": "fast"}
            reports = {sha256(raw).hexdigest(): record}
            manifest.write_text(json.dumps({"reports": reports}), encoding="utf8")
            self.assertEqual(main(argv), 0, output.getvalue())
            self.assertEqual(path.read_bytes(), raw)
            path.write_bytes(raw + b" ")
            self.assertEqual(main(argv), 1)
            self.assertIn("missing source_sha256", output.getvalue())
            path.write_bytes(raw)
            # Even an exact manifest entry cannot override an inline digest.
            for inline in ("e" * 64, None):
                second["source_sha256"] = inline
                other.write_bytes(json.dumps(second).encode())
                reports[sha256(other.read_bytes()).hexdigest()] = record
                manifest.write_text(json.dumps({"reports": reports}), encoding="utf8")
                self.assertEqual(main(argv), 1)
            del second["source_sha256"]
            other.write_bytes(json.dumps(second).encode())
            reports[sha256(other.read_bytes()).hexdigest()] = {"source_sha256": "f" * 64}
            manifest.write_text(json.dumps({"reports": reports}), encoding="utf8")
            self.assertEqual(main(argv), 1)
            self.assertIn("matching source_sha256", output.getvalue())
            reports[sha256(other.read_bytes()).hexdigest()] = record
            manifest.write_text(json.dumps({"reports": reports}), encoding="utf8")
            self.assertEqual(main(argv), 0, output.getvalue())

    def test_mlp_modes(self):
        for mode, variant in product(
            ("profile", "equivalence", "attribution"), ("lean", "mlp", "gemv", "decode", "qkv")
        ):
            with self.subTest(mode=mode, variant=variant):
                report = example(mode, variant, revision=4)
                self.assertTrue(verify(report))
                report["revision"] = 3
                with self.assertRaises(ValueError):
                    verify(report)

    def test_mlp_profile(self):
        for variant in ("gemv", "decode", "qkv"):
            report = example("profile", variant, revision=4)
            case = report["cases"][1]
            for key in ("_swiglu", "_qkv" if variant == "qkv" else "_gemv"):
                case["ours"][key] -= 1
                with self.assertRaisesRegex(ValueError, "profile decision"):
                    verify(report)
                case["ours"][key] += 1
            del case["request"]["gemv_calls"]
            with self.assertRaisesRegex(ValueError, "gemv_calls"):
                verify(report)

    def test_mlp_controls(self):
        for variant in ("gemv", "decode", "qkv"):
            report = example("attribution", variant, revision=4, control="lean")
            self.assertTrue(verify(report))
            report["native"] = "mlp"
            with self.assertRaisesRegex(ValueError, "swiglu_calls"):
                verify(report)
            report["native"] = "dispatch"
            with self.assertRaisesRegex(ValueError, "native"):
                verify(report)

    def test_qkv_dispatch_control_at_both_lengths(self):
        for tokens in (24, 48):
            report = example(
                "attribution", "qkv", revision=4, control="lean_dispatch", tokens=tokens
            )
            self.assertTrue(verify(report))
            report["native"] = "lean"
            with self.assertRaisesRegex(ValueError, "rope_calls"):
                verify(report)
        with self.assertRaisesRegex(ValueError, "new_tokens"):
            verify(example("attribution", "lean", revision=3, tokens=48))

    def test_matched_attribution_target(self):
        a = example("attribution", "qkv", revision=4, control="lean_dispatch")
        b = example("attribution", "qkv", revision=4, control="lean_dispatch", seed=73)
        with redirect_stdout(io.StringIO()):
            self.assertTrue(_attribution_target([a, b]))
            with self.assertRaisesRegex(ValueError, "different controls"):
                _attribution_target([a, dict(b, native="lean")])
            with self.assertRaisesRegex(ValueError, "kernels"):
                _attribution_target([a, dict(b, kernels="other")])
            with self.assertRaisesRegex(ValueError, "distinct seeds"):
                _attribution_target([a, a])

    def test_qkv_kernel_identity(self):
        report = example("profile", "qkv", revision=4)
        report["custom"] = "decode"
        with self.assertRaisesRegex(ValueError, "profile decision"):
            verify(report)

    def test_mlp_attribution_hashes(self):
        report = example("attribution", "decode", revision=4)
        report["cases"][1]["logits_sha256"][0] = "c" * 64
        with self.assertRaisesRegex(ValueError, "strict output match"):
            verify(report)

    def test_modes(self):
        for mode in ("profile", "equivalence", "attribution"):
            for variant, legacy in product(("direct", "lean"), (True, False)):
                with self.subTest(mode=mode, variant=variant, legacy=legacy):
                    self.assertTrue(verify(example(mode, variant, legacy)))

    def test_reject_mixed_versions(self):
        for mode in ("profile", "attribution"):
            report = example(mode)
            del report["revision"]
            with self.assertRaisesRegex(ValueError, "decode count schema"):
                verify(report)
        report = example("equivalence")
        case = report["cases"][0]
        case["direct"] = case["custom"]
        with self.assertRaisesRegex(ValueError, "equivalence schema"):
            verify(report)

    def test_equivalence(self):
        report = example("equivalence")
        case = report["cases"][-1]
        for obj, key, value in (
            (report, "complete", False),
            (report, "graph", True),
            (case["custom"], "decode_calls", 0),
            (case["custom"], "text", "other"),
            (case["logits"], "max_abs", float("nan")),
            (case, "logits_sha256", ["z" * 64] * 2),
            (case, "shape", [64, 8]),
            (case, "logits_sha256", ["c" * 64, "d" * 64]),
        ):
            with self.subTest(key=key):
                old, obj[key] = obj[key], value
                with self.assertRaises(ValueError):
                    verify(report)
                obj[key] = old
        case["logits"] = dict(valid=False, reason="nonfinite logits")
        case["exact"] = report["passed"] = False
        self.assertFalse(verify(report))

    def test_profile(self):
        for field, value in (
            ("graph", {"cudaGraphLaunch": 1}),
            ("launches", {"cuGraphLaunch": 1}),
            ("ours", {}),
            ("cuda_events", 0),
        ):
            report = example("profile")
            case = report["cases"][1]
            case[field] = value
            with self.assertRaises(ValueError):
                verify(report)
            case["passed"] = report["passed"] = False
            self.assertFalse(verify(report))

    def test_attribution(self):
        report = example("attribution")
        case = report["cases"][0]
        row = case["samples"][0]["native"]
        for obj, key, value in (
            (report, "native", "dispatch"),
            (row, "layer_calls", 0),
            (row, "decode_calls", 0),
            (row, "matched", False),
            (row, "total_ms", float("inf")),
            (case["timing"], "wins", 5),
        ):
            with self.subTest(key=key):
                old, obj[key] = obj[key], value
                with self.assertRaises(ValueError):
                    verify(report)
                obj[key] = old
