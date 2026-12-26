import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from amd_optimizer.report import main, render
from amd_optimizer.storage import write_json


def run_fixture(backend="cuda"):
    return {
        "mode": "benchmark",
        "device": {
            "backend": backend,
            "name": "<fixture>",
            "arch": "test",
            "wave_size": 32,
            "torch": "test",
            "triton": "test",
        },
        "protocol": {
            "width": 4,
            "dtype": "fp16",
            "graph": False,
            "rows": [2],
            "inner": 8,
            "rounds": 1,
            "repeats": 1,
            "budget": 2,
            "seed": 0,
        },
        "cases": [
            {
                "scope": scope,
                "rows": 2,
                "input_sha256": "a" * 64,
                "config": "test",
                "measurements": {
                    "native": {"valid": True, "median_us": 8, "samples_us": [8]},
                    "compile": {"valid": True, "median_us": 3, "samples_us": [3]},
                    "fused": {"valid": True, "median_us": 2, "samples_us": [2]},
                },
            }
            for scope in ("operator", "block")
        ],
    }


class ReportTests(unittest.TestCase):
    def test_report_never_overwrites_its_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "run.json")
            hip = Path(directory, "hip.json")
            write_json(source, run_fixture())
            write_json(hip, {})
            for target in (source, hip):
                before = target.read_bytes()
                args = ["report", str(source), "--hip", str(hip), "--out", str(target)]
                with patch("sys.argv", args), redirect_stderr(io.StringIO()) as errors:
                    with self.assertRaises(SystemExit):
                        main()
                self.assertIn("overwrite", errors.getvalue())
                self.assertEqual(target.read_bytes(), before)

    def test_atomic_snapshot_avoids_temp_collisions_and_preserves_good_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "logs", "data.json")
            write_json(path, {"count": 0})
            neighbor = path.with_suffix(".tmp")
            neighbor.write_bytes(b"other")
            write_json(path, {"count": 1})
            with self.assertRaises(ValueError):
                write_json(path, {"count": float("nan")})
            self.assertEqual(json.loads(path.read_bytes()), {"count": 1})
            self.assertEqual(neighbor.read_bytes(), b"other")
            self.assertEqual(set(path.parent.iterdir()), {path, neighbor})

    def test_single_device_excludes_invalid_and_escapes_html(self):
        run = run_fixture()
        run["cases"][0]["measurements"]["compile"] = {"valid": False, "median_us": 0.25}
        run["cases"][1]["measurements"]["fused"] = {"valid": False}
        page = render([run])
        self.assertIn("尚无 AMD", page)
        self.assertIn("&lt;fixture&gt;", page)
        self.assertNotIn("<fixture>", page)
        self.assertIn("4.000×", page)
        self.assertNotIn("0.250", page)
        self.assertEqual(page.count("×"), 1)

    def test_matched_pair_uses_all_valid_nvidia_entries(self):
        nv, amd = run_fixture(), run_fixture("rocm")
        amd["cases"].reverse()
        amd["cases"][0]["measurements"]["fused"].update(median_us=4, samples_us=[4])
        nv["cases"][0]["measurements"]["fused"] = {"valid": False}
        page = render([amd, nv])
        self.assertIn("逐项比较", page)
        self.assertIn("0.500×", page)
        self.assertEqual(page.count("1.500×"), 3)

    def test_rejects_mismatches_and_duplicates(self):
        nv = run_fixture()
        with self.assertRaises(ValueError):
            render([nv, nv])
        for key, value in [("scope", "block"), ("rows", 7), ("input_sha256", "b" * 64)]:
            amd = run_fixture("rocm")
            amd["cases"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                render([nv, amd])
        amd = run_fixture("rocm")
        amd["protocol"]["graph"] = True
        with self.assertRaises(ValueError):
            render([nv, amd])
        amd = run_fixture("rocm")
        amd["cases"].pop()
        with self.assertRaises(ValueError):
            render([nv, amd])

    def test_hip_is_separate_from_gpu_evidence(self):
        hip = {
            "mode": "offline_hip_compile",
            "hardware_timings": False,
            "kernel_executed": False,
            "dtype": "bf16",
            "width": 4,
            "triton_version": "test",
            "total": 1,
            "passed": 1,
            "trials": [{"arch": "gfx942", "success": True}],
        }
        page = render([run_fixture()], [hip])
        self.assertIn("尚无 AMD", page)
        self.assertIn("gfx942", page)
        self.assertIn("1 / 1", page)
        hip["hardware_timings"] = True
        with self.assertRaises(ValueError):
            render([run_fixture()], [hip])

    def test_rejects_bad_medians(self):
        run = run_fixture()
        for time in [0, -1, float("nan"), float("inf"), True, 7.99]:
            run["cases"][0]["measurements"]["native"]["median_us"] = time
            with self.subTest(time=time), self.assertRaises(ValueError):
                render([run])

    def test_requires_whole_protocol_even_if_two_inputs_match(self):
        nv, amd = run_fixture(), run_fixture("rocm")
        for run in (nv, amd):
            run["protocol"]["rows"].append(3)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            render([nv, amd])
        run = run_fixture()
        run["cases"].append(dict(run["cases"][0], input_sha256="f" * 64))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            render([run])
        run = run_fixture()
        run["protocol"]["inner"] = 0
        with self.assertRaises(ValueError):
            render([run])
        run["cases"].pop()
        self.assertNotIn("SwiGLU", render([run]))

    def test_sample_validation_and_even_rounds(self):
        run = run_fixture()
        run["protocol"]["rounds"] = 2
        for case in run["cases"]:
            for result in case["measurements"].values():
                t = result["median_us"]
                result["samples_us"] = [t + 1, t - 1]
        self.assertIn("Python", render([run]))
        for samples in [
            [],
            None,
            [8],
            [7, 8, 9],
            [True, 15],
            [0, 16],
            [-1, 17],
            [float("inf"), 8],
            [float("nan"), 8],
            [3, 5],
        ]:
            run["cases"][0]["measurements"]["native"]["samples_us"] = samples
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                render([run])

    def test_diagnostics_come_from_inputs(self):
        run = run_fixture()
        run["protocol"]["graph"] = True
        run["tuning"] = [
            {
                "rows": 2,
                "available": 3,
                "seconds": 0.123,
                "trials": [{"valid": True, "strategy": "initial"}],
            }
        ]
        run["cases"][0]["measurements"]["fused"]["relative_l2"] = 0.00038
        run["cases"][1]["native_profile"] = {
            "top_ops": [{"op": "aten::<op>", "self_us_per_forward": 1.234}]
        }
        page = render([run])
        for text in ["<details>", "0.123", "0.00038", "aten::&lt;op&gt;", "1.234 μs", "图回放"]:
            self.assertIn(text, page)
        self.assertNotIn("Python", page)
