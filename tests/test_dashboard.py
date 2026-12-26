"""Synthetic fixtures exercise report logic. They are not GPU measurements."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from amd_optimizer.dashboard import main, render


def sample(time):
    return dict(
        valid=True,
        median_us=time,
        samples_us=[time * 0.5, time * 1.5],
        relative_l2=0.0004,
        peak_ratio=0.0008,
        max_abs=0.001,
    )


def fixture(backend="cuda"):
    cases = []
    for i, (scope, selected, extra) in enumerate(
        (
            ("down", "triton", {"triton": 9}),
            ("block", "combined", {"fused": 1, "pair": 2, "combined": 5}),
            ("attention", "native", {"triton": 8}),
        )
    ):
        methods = dict(native=12, compile=6, **extra)
        cases.append(
            dict(
                scope=scope,
                selected=selected,
                rows=1,
                input_sha256=f"{i:064x}",
                configs={"example": "<test>"},
                history={},
                calibration={k: sample(3 if k == selected else 7) for k in methods},
                measurements={k: sample(v) for k, v in methods.items()},
            )
        )
    return dict(
        mode="kernel_suite",
        protocol=dict(
            version=2,
            rows=[1],
            width=128,
            inner=512,
            heads=4,
            kv_heads=2,
            head_dim=32,
            context=256,
            repeats=3,
            rounds=2,
            budget=4,
            seed=73,
            dtype="fp16",
            graph=False,
            min_gain=0.03,
        ),
        device=dict(
            name="<fixture>",
            arch="test",
            backend=backend,
            torch="test",
            triton="test",
            wave_size=32 if backend == "cuda" else 64,
        ),
        cases=cases,
    )


class DashboardTests(unittest.TestCase):
    def test_v3_requires_softmax_for_every_size(self):
        run = fixture()
        run["protocol"]["version"] = 3
        with self.assertRaisesRegex(ValueError, "softmax"):
            render([run])
        run["cases"].append(dict(run["cases"][0], scope="softmax"))
        self.assertIn("末维 Softmax", render([run]))

    def test_selected_is_fixed_and_baseline_excludes_other_candidates(self):
        run = fixture()
        page = render([run])
        for text in (
            "尚无 AMD",
            "0.667×",
            "1.200×",
            "0.500×",
            "3%",
            "解码注意力",
            "KV 长度为 256",
            "&lt;fixture&gt;",
            "&lt;test&gt;",
            "0.0004",
        ):
            self.assertIn(text, page)
        self.assertNotIn("<fixture>", page)
        self.assertNotIn("<test>", page)
        self.assertNotIn("<script", page)
        self.assertEqual(page.count("×"), 3)
        amd = fixture("rocm")
        amd["protocol"].update(graph=True, rows=[64])
        for case in amd["cases"]:
            case["rows"] = 64
        page = render([amd])
        self.assertIn("尚无 NVIDIA", page)
        self.assertIn("图回放", page)
        self.assertIn("预填充注意力", page)

    def test_pair_compares_selected_methods_even_if_cuda_is_slower_than_its_baseline(self):
        cuda, amd = fixture(), fixture("rocm")
        for case in amd["cases"]:
            case.update(selected="compile", calibration={k: sample(7) for k in case["calibration"]})
            case["calibration"]["compile"] = sample(4)
        amd["cases"].reverse()
        page = render([amd, cuda])
        self.assertEqual(page, render([cuda, amd]))
        pair = page.split("</table>", 1)[0]
        self.assertIn("1.500×", pair)
        self.assertIn("0.833×", pair)
        self.assertIn("2.000×", pair)
        self.assertEqual(pair.count("×"), 3)
        cuda["cases"][0]["measurements"].pop("triton")
        pair = render([cuda, amd]).split("</table>", 1)[0]
        self.assertEqual(pair.count("×"), 2)
        self.assertIn(">Triton</td>", pair)

    def test_invalid_selected_is_visible_and_never_replaced_post_hoc(self):
        run = fixture()
        a, b, c = run["cases"]
        a["measurements"]["triton"] = dict(valid=False, reason="<bad>", median_us=1234)
        b["measurements"]["combined"]["peak_ratio"] = 0.005
        c["calibration"].pop("native")
        page = render([run])
        summary = page.split("</table>", 1)[0]
        self.assertIn(">Triton</td>", summary)
        self.assertIn("0 / 3", summary)
        self.assertNotIn("×", page)
        self.assertIn("&lt;bad&gt;", page)
        self.assertNotIn("1,234.000", page)
        self.assertIn("误差超限", page)
        run["protocol"]["dtype"] = "bf16"
        self.assertIn("1.200×", render([run]))

    def test_invalid_baselines_are_excluded(self):
        run = fixture()
        run["cases"][0]["measurements"]["compile"] = dict(valid=False)
        run["cases"][1]["measurements"].pop("native")
        run["cases"][1]["measurements"]["compile"]["relative_l2"] = float("nan")
        page = render([run])
        self.assertIn("1.333×", page)
        self.assertEqual(page.count("×"), 2)

    def test_rejects_mismatched_or_incomplete_inputs(self):
        for runs in ([], [fixture(), fixture()], [fixture()] * 3):
            with self.assertRaises(ValueError):
                render(runs)
        for edit in (
            lambda r: r.update(mode="benchmark"),
            lambda r: r["protocol"].update(graph=True),
            lambda r: r["cases"].pop(),
            lambda r: r["cases"].append(dict(r["cases"][1], input_sha256="f" * 64)),
            lambda r: r["cases"][0].update(input_sha256="f" * 64),
            lambda r: r["cases"][0].update(input_sha256="Z" * 64),
            lambda r: r["cases"][0].update(rows=True),
            lambda r: r["cases"][0].update(selected="unknown"),
        ):
            amd = fixture("rocm")
            edit(amd)
            with self.assertRaises(ValueError):
                render([fixture(), amd])

    def test_rejects_inconsistent_samples_and_protocol(self):
        for update in (
            dict(rows=[]),
            dict(rows=[1, 1]),
            dict(version=1),
            dict(graph=0),
            dict(rounds=True),
            dict(min_gain=1),
            dict(width=0),
            dict(heads=3),
            dict(dtype="int8"),
        ):
            run = fixture()
            run["protocol"].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                render([run])
        for stage in ("calibration", "measurements"):
            for update in (
                dict(samples_us=[12]),
                dict(median_us=1.5),
                dict(valid=1),
                dict(samples_us=[True, 2]),
                dict(median_us=float("inf")),
            ):
                run = fixture()
                run["cases"][0][stage]["native"].update(update)
                with self.subTest(update=update), self.assertRaises(ValueError):
                    render([run])

    def test_cli_creates_parent_and_protects_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "fixture.json"
            target = Path(tmp) / "nested" / "out.html"
            source.write_text(json.dumps(fixture()), encoding="utf-8")
            argv = ["dashboard", str(source), "--out", str(target)]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                main()
            self.assertEqual(target.read_text(encoding="utf-8"), render([fixture()]))
            argv[-1] = str(source)
            with patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), fixture())
