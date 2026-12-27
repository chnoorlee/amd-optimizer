"""Check the archived CPU QKV comparisons with the standard library."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import unittest

HERE = Path(__file__).resolve().parent
# Combined fingerprint of the twelve original weight and bias digests.
WEIGHTS = "33992dad3de67663a892c0c599a3805055a1e580d520acb35bdf39406b0325f4"


class QkvArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((HERE / "qkv18.json").read_text(encoding="utf-8"))

    def test_sources_and_weights(self):
        paths = [HERE / "qkv_check.py", HERE / "interpret.py", HERE.parent / "onchip17" / "weights.py"]
        paths.extend(HERE.parents[1] / "amd_optimizer" / f"attention{v}.py" for v in (13, 15, 18))
        hashes = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}
        self.assertEqual(self.report["sources_sha256"], hashes)
        weights = json.dumps(self.report["weights_sha256"], sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(weights).hexdigest(), WEIGHTS)

    def check_tiles(self, report):
        self.assertEqual(report["mode"], "cpu_interpreted_qkv_tiles")
        for field in ("hardware_timings", "gpu_execution", "model_generation"):
            self.assertIs(report[field], False)
        self.assertEqual(report["seed"], 1802)
        self.assertEqual(report["activations"], "torch.randn rounded to BF16")
        self.assertEqual(report["math"], "NumPy FP32 dot, torch BF16 rounding")
        self.assertEqual(report["triton"], "3.4.0")
        self.assertEqual(report["tiles"], {"v15": [32, 32], "v18": [64, 16]})
        regions = [(0, "q", 3552), (0, "k", 4064), (0, "v", 4576), (1, "q", 96), (1, "q", 160)]
        expected = [(*r, m) for r in regions for m in (52, 64)]
        actual = []
        for t in report["trials"]:
            actual.append((t["layer"], t["projection"], t["start"], t["m"]))
            self.assertEqual(t["side_rows"], 2 * t["layer"])
            self.assertEqual(t["elements"], 32 * t["m"])
            self.assertEqual(t["mismatches"], 0)
            hashes = t["outputs_sha256"]
            self.assertEqual(set(hashes), {"dense", "v15", "v18"})
            self.assertTrue(re.fullmatch("[0-9a-f]{64}", hashes["dense"]))
            self.assertEqual(len(set(hashes.values())), 1)
        self.assertCountEqual(actual, expected)
        self.assertEqual(report["common_elements"], sum(m * 32 for *_, m in expected))

    def test_tiles(self):
        self.check_tiles(self.report)

    def test_reject_missing_or_mismatched(self):
        partial = dict(self.report, trials=self.report["trials"][:-1])
        modified = deepcopy(self.report)
        modified["trials"][0]["outputs_sha256"]["v18"] = "0" * 64
        for bad in (partial, modified, dict(self.report, gpu_execution=True)):
            with self.assertRaises(AssertionError):
                self.check_tiles(bad)


if __name__ == "__main__":
    unittest.main()
