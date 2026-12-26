"""Synthetic report records only. No accelerator or external library is needed."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from amd_optimizer.replay_report import render


def fixture(backend="cuda", scale=1):
    def check():
        return dict(valid=True, greedy_ids=[8, 9], greedy_matches=2, exact_logits=True, finite=True)

    def record(cal, test):
        return dict(
            setup_seconds=0.5,
            resident_delta_bytes=1 << 20,
            guard=check(),
            quality=check(),
            calibration_ms=[cal * scale] * 3,
            samples_ms=[(test - 1) * scale, (test + 1) * scale],
            median_ms=test * scale,
        )

    def plan():
        checks = dict(valid=True, relative_l2=0, peak_ratio=0, max_abs=0)
        return dict(
            selected="gate",
            combinations=dict(
                native=dict(**checks, median_us=6.0, samples_us=[6.0] * 7),
                gate=dict(**checks, median_us=4.0, samples_us=[4.0] * 7),
            ),
        )

    return dict(
        mode="qwen2_replay",
        transformers="fixture",
        device=dict(
            backend=backend, name="<fixture>", arch="89", torch="t", triton="t", runtime="t"
        ),
        model=dict(
            architecture="Qwen2ForCausalLM",
            layers=1,
            hidden=256,
            inner=512,
            weights_sha256="a" * 64,
            config_sha256="b" * 64,
        ),
        protocol=dict(
            version=1,
            dtype="bf16",
            batch_size=1,
            prompt_tokens=32,
            new_tokens=2,
            rounds=2,
            seed=73,
            budget=5,
            attention="sdpa",
            min_gain=0.03,
            token_ids=[[i] * 32 for i in range(3)],
        ),
        calibration=dict(prefill=plan(), decode=plan()),
        tuning_seconds=3.5,
        results=dict(
            eager=record(100, 120),
            graph=record(80, 50),
            tuned_graph=record(80, 40),
        ),
        selected="graph",
    )


class ReplayReportTests(unittest.TestCase):
    def test_drift_against_first_eager_reference(self):
        run = fixture()
        run["reference_ids"] = {"guard": [8, 9], "quality": [8, 9]}
        run["results"]["eager"]["quality"].update(
            greedy_ids=[8, 6], greedy_matches=1, exact_logits=False, valid=False
        )
        self.assertNotIn("×", render([run]))
        run["reference_ids"]["quality"].pop()
        with self.assertRaisesRegex(ValueError, "reference"):
            render([run])

    def test_invalid_combo_error(self):
        run = fixture()
        run["calibration"]["decode"]["combinations"]["gate"]["relative_l2"] = 1.0
        with self.assertRaisesRegex(ValueError, "calibration"):
            render([run])

    def test_single_replays_tie_break_and_strict_threshold(self):
        run = fixture()
        page = render([run])
        for s in ("&lt;fixture&gt;", "尚无跨平台结论", "1.250×", "原生图</strong>", "Triton 门控"):
            self.assertIn(s, page)
        self.assertNotIn("<fixture>", page)
        self.assertNotIn("http", page)
        run["selected"] = "tuned_graph"
        with self.assertRaisesRegex(ValueError, "contradicts"):
            render([run])
        for method in ("graph", "tuned_graph"):
            run["results"][method]["calibration_ms"] = [97, 97, 97]
        run["selected"] = "eager"
        self.assertIn("直接执行</strong>", render([run]))

    def test_invalid_guard_and_heldout(self):
        run = fixture()
        run["results"]["graph"]["guard"].update(valid=False, exact_logits=False)
        with self.assertRaisesRegex(ValueError, "contradicts"):
            render([run])
        run["selected"] = "tuned_graph"
        run["results"]["tuned_graph"]["quality"].update(valid=False, finite=False)
        page = render([run])
        self.assertIn("未通过留出复核", page)
        self.assertIn("非有限值", page)
        self.assertIn("logits 不同", page)
        self.assertEqual(page.count("仅诊断"), 2)
        self.assertNotIn("×", page)

    def test_missing_or_contradictory_evidence(self):
        for change in (
            lambda r: r.update(mode="qwen2_generation"),
            lambda r: r["results"].pop("tuned_graph"),
            lambda r: r["results"]["eager"]["guard"].update(finite=False),
            lambda r: r["results"]["graph"]["quality"].update(greedy_ids=[1, 9]),
            lambda r: r["results"]["tuned_graph"]["quality"].update(exact_logits=False),
            lambda r: r["results"]["graph"].update(setup_seconds=-1),
            lambda r: r["results"]["graph"].update(median_ms=3),
            lambda r: r["results"]["graph"].update(calibration_ms=[80, 80]),
            lambda r: r["results"]["graph"].update(samples_ms=[46, float("inf")]),
            lambda r: r["protocol"].update(seed=True),
            lambda r: r["calibration"]["decode"].update(selected="native"),
            lambda r: r["protocol"]["token_ids"][1].pop(),
        ):
            run = fixture()
            change(run)
            with self.subTest(change=change), self.assertRaises(ValueError):
                render([run])

    def test_pair_and_cross_device_drift(self):
        nv, amd = fixture(scale=2), fixture("rocm")
        page = render([amd, nv])
        self.assertEqual(page.count("2.000×"), 3)
        for rec in amd["results"].values():
            rec["guard"]["greedy_ids"][0] += 3
        self.assertEqual(render([nv, amd]).count("不比较"), 3)
        amd = fixture("rocm")
        amd["results"]["graph"]["quality"].update(valid=False, exact_logits=False)
        self.assertEqual(render([amd, nv]).count("不比较"), 1)

    def test_pair_requires_matching_inputs_and_digests(self):
        for section, key, value in (
            ("model", "config_sha256", "c" * 64),
            ("model", "weights_sha256", "c" * 64),
            ("protocol", "token_ids", [[v] * 32 for v in (1, 2, 3)]),
            ("protocol", "budget", 4),
        ):
            amd = fixture("rocm")
            amd[section][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Unmatched"):
                render([fixture(), amd])
        with self.assertRaisesRegex(ValueError, "different backends"):
            render([fixture(), fixture()])

    def test_cli_standard_library_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.json"
            destination = Path(tmp) / "sub" / "page.html"
            run = fixture()
            source.write_text(json.dumps(run), encoding="utf-8")
            cmd = [sys.executable, "-B", "-S", "-m", "amd_optimizer.replay_report", source, "--out"]
            cwd = Path(__file__).resolve().parents[1]
            subprocess.run([*cmd, destination], cwd=cwd, check=True, capture_output=True)
            self.assertEqual(destination.read_text(encoding="utf-8"), render([run]))
            self.assertNotEqual(
                subprocess.run([*cmd, source], cwd=cwd, capture_output=True).returncode, 0
            )
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), run)
