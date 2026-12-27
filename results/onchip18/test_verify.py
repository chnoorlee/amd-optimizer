"""Reject incomplete reports and accidental GPU performance claims."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from onchip18 import verify as v


class CompilerEvidence(unittest.TestCase):
    def setUp(self):
        self.cuda = v.read("cuda18.json")
        self.picks = {row["op"]: row for row in self.cuda["trials"]}

    def test_intact_archives(self):
        v.compile_check(self.cuda, "cuda")
        v.compile_check(v.read("hip18.json"), "hip")
        v.ir_check(v.read("ir18.json"), self.picks)
        v.sweep_check(v.read("sweep18.json"), self.picks)

    def test_reject_spill_or_gpu_timing(self):
        for key in ("kernel_executed", "hardware_timings"):
            with self.assertRaises(ValueError):
                v.compile_check(dict(self.cuda, **{key: True}), "cuda")
        self.picks["mma_down_52"]["spill_stores_bytes"] = 32
        with self.assertRaises(ValueError):
            v.compile_check(self.cuda, "cuda")

    def test_reject_tampered_hip(self):
        for field in ("signature", "options", "constants"):
            data = v.read("hip18.json")
            data["trials"][-1][field] = {}
            with self.assertRaises(ValueError):
                v.compile_check(data, "hip")

    def test_reject_duplicate_sweep(self):
        data = v.read("sweep18.json")
        data["trials"][-1] = data["trials"][0]
        with self.assertRaises(ValueError):
            v.sweep_check(data, self.picks)

    def test_reject_extra_store_or_different_rhs(self):
        for op in ("mma_down_52", "mma_gate_2033"):
            data = v.read("ir18.json")
            row = data["ops"][op]
            if op.endswith("52"):
                row["stores"].append("64x16")
            else:
                row["dots"][1][1] = "changed"
            with self.assertRaises(ValueError):
                v.ir_check(data, self.picks)


if __name__ == "__main__":
    unittest.main()
