"""Synthetic, CPU-only records. No model or accelerator is loaded."""

import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from statistics import median

from amd_optimizer.generation_report import METHODS, render


def fixture(backend="cuda", scale=1):
    def quality():
        return dict(
            valid=True,
            greedy_ids=[4, 5, 6],
            greedy_agreement=1.0,
            greedy_matches=3,
            logits=dict(valid=True, max_relative_l2=0.0, max_peak_ratio=0.0, max_abs=0.0),
        )

    checks = dict(valid=True, relative_l2=0, peak_ratio=0, max_abs=0)
    calibration = dict(
        selected="gate",
        combinations={
            "native": dict(**checks, median_us=5.0, samples_us=[5.0] * 7),
            "gate": dict(**checks, median_us=4.0, samples_us=[4.0] * 7),
        },
    )
    answers = "BAABAB"
    results = {}
    for name, total in zip(METHODS, (100, 99, 80, 90), strict=True):
        q = quality()
        q.update(correct=6, predictions=list(answers), accuracy=1.0)
        samples = [
            dict(
                total_ms=t,
                ttft_ms=10.0,
                decode_tokens_s=2000 / (t - 10.0),
                peak_allocated_bytes=5 << 20,
                extra_peak_bytes=1 << 20,
            )
            for t in ((total - 1) * scale, (total + 1) * scale)
        ]
        results[name] = dict(
            samples=samples,
            median={k: median(s[k] for s in samples) for k in samples[0]},
            quality=q,
            calibration_quality=quality(),
        )
    return dict(
        mode="qwen2_generation",
        transformers="fixture",
        device=dict(
            backend=backend,
            name="<fixture>",
            arch="test",
            torch="test",
            triton="test",
            runtime="test",
        ),
        model=dict(
            architecture="Qwen2ForCausalLM",
            layers=1,
            hidden=256,
            inner=1024,
            weights_sha256="a" * 64,
            config_sha256="b" * 64,
            memory=dict(
                before_pack_bytes=4 << 20,
                packing_peak_bytes=5 << 20,
                shared_resident_bytes=4 << 20,
                avoided_copy_bytes=1 << 20,
            ),
        ),
        protocol=dict(
            version=2,
            dtype="fp16",
            prompt_tokens=32,
            new_tokens=3,
            rounds=2,
            batch_size=1,
            attention="sdpa",
            warmup=1,
            seed=73,
            choices=[2, 3],
            token_ids=[[i] * 32 for i in range(9)],
            questions=[[str(i), a] for i, a in enumerate(answers)],
            tuning=dict(budget=5, repeats=10, rounds=7, graph=False, seed=73),
        ),
        calibration=dict(prefill=calibration, decode=deepcopy(calibration)),
        orders=[list(METHODS), list(reversed(METHODS))],
        results=results,
        deployment=dict(
            selected="tuned",
            eligible=list(METHODS),
            min_gain=0.03,
            metric="median_total_ms",
            retrospective=True,
        ),
    )


class GenerationReportTests(unittest.TestCase):
    def test_duplicate_tokenized_prompt(self):
        run = fixture()
        ids = run["protocol"]["token_ids"]
        ids[1] = ids[0]
        with self.assertRaisesRegex(ValueError, "token IDs"):
            render([run])

    def test_drift_from_first_native_reference_is_diagnostic(self):
        run = fixture()
        run["reference_ids"] = {"calibration_quality": [4, 5, 6], "quality": [4, 5, 6]}
        run["results"]["native"]["quality"].update(
            greedy_ids=[7, 5, 6], greedy_matches=2, greedy_agreement=2 / 3, valid=False
        )
        run["deployment"] = dict(selected=None, reason="invalid_native_reference")
        self.assertNotIn("×", render([run]))
        run["reference_ids"]["quality"][0] = 7
        with self.assertRaisesRegex(ValueError, "agreement"):
            render([run])

    def test_verify_first_layer_errors_and_gain(self):
        for key, bad in (("relative_l2", 0.003), ("peak_ratio", 0.005), ("max_abs", -1)):
            run = fixture()
            run["calibration"]["prefill"]["combinations"]["gate"][key] = bad
            with self.assertRaisesRegex(ValueError, "calibration"):
                render([run])
        run = fixture()
        run["calibration"]["decode"]["min_gain"] = 0.5
        with self.assertRaisesRegex(ValueError, "calibration"):
            render([run])

    def test_single_valid_and_self_contained(self):
        page = render([fixture()])
        for value in (
            "&lt;fixture&gt;",
            "尚无跨平台结论",
            "1.250×",
            "打包额外峰值",
            "BAABAB · 6/6",
            "Triton 门控",
            "分阶段调优",
            "仅调优解码",
            "合并投影",
        ):
            self.assertIn(value, page)
        self.assertNotIn("<fixture>", page)
        self.assertNotIn("<script", page)
        self.assertNotIn("http", page)

    def test_pair_requires_model_and_complete_matching_protocol(self):
        page = render([fixture("rocm"), fixture("cuda", 2)])
        self.assertEqual(page.count("2.000×"), 4)
        for field in ("config_sha256", "weights_sha256", "transformers", "token_ids", "orders"):
            amd = fixture("rocm")
            if field == "transformers":
                amd[field] += "2"
            elif field == "token_ids":
                amd["protocol"][field][-1][-1] = 919
            elif field == "orders":
                amd[field].reverse()
            else:
                amd["model"][field] = "f" * 64
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Unmatched"):
                render([fixture(), amd])
        for runs in ([], [fixture(), fixture()], [fixture()] * 3):
            with self.assertRaises(ValueError):
                render(runs)

    def test_pair_suppresses_ratios_on_output_drift(self):
        for key in ("calibration_quality", "quality", "predictions"):
            nv, amd = fixture("cuda", 2), fixture("rocm")
            if key == "predictions":
                # Equal scores alone cannot establish identical predictions.
                for rec in nv["results"].values():
                    rec["quality"].update(predictions=list("BBABAB"), correct=5, accuracy=5 / 6)
            for rec in amd["results"].values():
                if key == "predictions":
                    rec["quality"].update(predictions=list("AAABAB"), correct=5, accuracy=5 / 6)
                else:
                    rec[key]["greedy_ids"][-1] += 5
            page = render([nv, amd])
            self.assertIn("判题不同" if key == "predictions" else "序列不同", page)
            self.assertEqual(page.count("不比较"), 4)
            self.assertNotIn("2.000×", page)

    def test_excludes_failed_methods_and_recomputes_selection(self):
        run = fixture()
        guard = run["results"]["tuned"]["calibration_quality"]
        guard["logits"].update(max_relative_l2=0.003, valid=False)
        guard["valid"] = False
        q = run["results"]["decode_only"]["quality"]
        q.update(valid=False, greedy_ids=[4, 5, 0], greedy_matches=2, greedy_agreement=2 / 3)
        with self.assertRaisesRegex(ValueError, "deployment"):
            render([run])
        run["deployment"].update(eligible=["native", "packed"], selected="native")
        page = render([run])
        self.assertEqual(page.count("仅诊断"), 2)
        self.assertNotIn("1.250×", page)
        self.assertIn("建议选用<strong>原生", page)
        run["results"]["native"]["quality"]["valid"] = False
        run["deployment"] = dict(selected=None, reason="invalid_native_reference")
        page = render([run])
        self.assertIn("原生参考未通过", page)
        self.assertNotIn("×", page)

    def test_mislabelled_quality_never_qualifies(self):
        for change in (
            "agreement",
            "greedy",
            "predictions",
            "correct",
            "accuracy",
            "logits",
            "finite",
            "task_finite",
            "short",
        ):
            run = fixture()
            q = run["results"]["tuned"]["quality"]
            if change == "agreement":
                q["greedy_agreement"] = 0.5
            elif change == "greedy":
                q.update(greedy_ids=[4, 10, 6], greedy_matches=2, greedy_agreement=2 / 3)
            elif change == "predictions":
                q.update(predictions=list("AAABAB"), correct=5, accuracy=5 / 6)
            elif change == "correct":
                q["correct"] = 5
            elif change == "accuracy":
                q["accuracy"] = 0.0
            elif change == "logits":
                q["logits"]["max_peak_ratio"] = 0.00401
            elif change == "finite":
                q["logits"] = dict(valid=False, reason="nonfinite logits")
            elif change == "task_finite":
                q["task_finite"] = False
            else:
                q["greedy_ids"].pop()
            with self.subTest(change=change), self.assertRaises(ValueError):
                render([run])

    def test_every_median_sample_count_and_calibration_checked(self):
        run = fixture()
        for field in run["results"]["tuned"]["median"]:
            bad = deepcopy(run)
            bad["results"]["tuned"]["median"][field] += 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "median"):
                render([bad])
        for change in ("count", "nan", "memory", "throughput", "order", "method", "plan", "digest"):
            bad = deepcopy(run)
            samples = bad["results"]["tuned"]["samples"]
            if change == "count":
                samples.pop()
            elif change == "nan":
                samples[0]["ttft_ms"] = float("nan")
            elif change == "memory":
                bad["model"]["memory"]["packing_peak_bytes"] = 100
            elif change == "throughput":
                samples[0]["decode_tokens_s"] *= 2
            elif change == "order":
                bad["orders"][0][0] = "tuned"
            elif change == "method":
                del bad["results"]["decode_only"]
            elif change == "plan":
                bad["calibration"]["prefill"]["selected"] = "native"
            else:
                bad["model"]["weights_sha256"] = "invalid"
            with self.subTest(change=change), self.assertRaises(ValueError):
                render([bad])

    def test_cli_works_without_site_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.json"
            out = Path(tmp) / "result" / "report.html"
            run = fixture()
            source.write_text(json.dumps(run), encoding="utf-8")
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-S",
                    "-m",
                    "amd_optimizer.generation_report",
                    str(source),
                    "--out",
                    str(out),
                ],
                cwd=Path(__file__).resolve().parents[1],
                check=True,
                capture_output=True,
            )
            self.assertEqual(out.read_text(encoding="utf-8"), render([run]))
