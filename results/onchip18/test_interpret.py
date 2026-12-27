"""Offline checks for the archived CPU interpreter run. Only the standard library is required."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import unittest

HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(report):
    require(report["mode"] == "cpu_interpreted_mlp_tiles" and report["triton"] == "3.4.0" and
            report["seed"] == 1801 and report["activations"] == "torch.randn rounded to BF16" and
            report["math"] == "NumPy FP32 dot and exp, torch BF16 rounding", "interpreter settings")
    require(all(report[k] is False for k in ("hardware_timings", "gpu_execution", "model_generation")),
            "these are CPU tile checks only")
    paths = [HERE / "interpret.py", HERE.parent / "onchip17" / "weights.py"]
    paths.extend(HERE.parents[1] / "amd_optimizer" / f"{mod}.py" for mod in
                 ("gemm14", "gemm16", "gemm17", "gemm18", "qwen_down9"))
    hashes = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}
    require(report["sources_sha256"] == hashes, "interpreter source hashes")
    archive = json.loads((HERE.parent / "onchip17" / "weights17.json").read_text(encoding="utf-8"))
    first = {k: v for k, v in archive["weights_sha256"].items() if k.startswith("model.layers.0.")}
    require(len(first) == 3 and report["weights_sha256"] == first, "layer 0 weights")

    groups, full = {}, {}
    entries = 0
    for trial in report["trials"]:
        v, op, m = trial["version"], trial["op"], trial["m"]
        require(v in (16, 17, 18) and op in ("gate", "down") and m in (52, 64, 2033), "scenario")
        gate, long = op == "gate", m == 2033
        if long:
            h, w = {16: (128, 32) if gate else (64, 128), 17: (128, 16 if gate else 32),
                    18: (256, 16 if gate else 32)}[v]
            kernel = f"_mma_{op}{min(v, 17)}"
        else:
            h, w = 64, 16 if gate or v == 18 else 32
            kernel = f"_mma_{op}{14 if v == 16 else 17}"
            if not gate and v == 18:
                kernel = "_fused_down18"
        mixed = trial["side_rows"] > 0
        require(trial["side_rows"] == ((1 if gate else 2) if mixed else 0), "special rows")
        at = (18433 if gate else 2921) if mixed else (18943 if gate else 3583)
        start = (m - 1) // h * h if mixed else 0
        end = min(m, start + h)
        require(trial["kernel"] == kernel and trial["rows"] == [start, end] and
                trial["columns"] == [at // w * w, at // w * w + w], "wrong tile")
        entries += (end - start) * w
        require(trial["elements"] == (end - start) * w and trial["mismatches"] == 0, "tile mismatch")
        for field in ("common_sha256", "output_sha256"):
            require(re.fullmatch("[a-f0-9]{64}", trial[field]), "invalid output digest")
        region = (op, m, start, end, at // w * w, w)
        require(full.setdefault(region, trial["output_sha256"]) == trial["output_sha256"],
                "identical regions disagree")
        group = groups.setdefault((op, m, mixed), {})
        require(v not in group, "duplicate tile")
        group[v] = trial["common_sha256"]
    require(len(groups) == 12 and report["elements"] == entries, "incomplete coverage")
    for group in groups.values():
        require(len(group) == 3 and len(set(group.values())) == 1, "common outputs disagree")


class TileArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((HERE / "interpret18.json").read_text(encoding="utf-8"))

    def test_tiles(self):
        check(self.report)

    def test_reject_wrong_run(self):
        for field, replacement in (("gpu_execution", True), ("weights_sha256", {}),
                                   ("sources_sha256", {}), ("trials", self.report["trials"][:-1])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(dict(self.report, **{field: replacement}))

    def test_reject_bad_tile(self):
        for key, value in (("mismatches", 1), ("common_sha256", "0" * 64),
                           ("output_sha256", "f" * 64), ("rows", [0, 1]), ("version", 17)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                report = deepcopy(self.report)
                report["trials"][0][key] = value
                check(report)


if __name__ == "__main__":
    unittest.main()
