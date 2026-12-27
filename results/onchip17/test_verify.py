"""Exercise the verifier against archived reports and in-memory negative controls."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onchip17 import verify as v


class OfflineReportTests(unittest.TestCase):
    def test_archive(self):
        for backend in ("cuda", "hip"):
            v.compilation(v.read(f"{backend}17.json"), backend)
        v.reuse(v.read("ir17.json"))
        v.weights(v.read("weights17.json"))

    def test_cuda_rejects_repeated_op_and_spills(self):
        data = v.read("cuda17.json")
        data["trials"][0] = data["trials"][1]
        with self.assertRaises(ValueError):
            v.compilation(data, "cuda")
        data = v.read("cuda17.json")
        data["trials"][0]["spill_loads_bytes"] = 4
        with self.assertRaises(ValueError):
            v.compilation(data, "cuda")

    def test_hip_rejects_failure_and_changed_target(self):
        data = v.read("hip17.json")
        data["trials"][0]["signature"]["S"] = "*u8"
        with self.assertRaises(ValueError):
            v.compilation(data, "hip")
        for field, value in (("success", False), ("arch", "gfx000")):
            data = v.read("hip17.json")
            data["trials"][-1][field] = value
            with self.assertRaises(ValueError):
                v.compilation(data, "hip")

    def test_ir_rejects_unshared_operand_or_extra_store(self):
        for op in ("mma_gate_2033", "mma_down_2033"):
            data = v.read("ir17.json")
            data["ops"][op]["dots"][1][1] = "different"
            with self.assertRaises(ValueError):
                v.reuse(data)
            data = v.read("ir17.json")
            data["ops"][op]["stores"].append("64x32")
            with self.assertRaises(ValueError):
                v.reuse(data)

    def test_weights_rejects_invalid_counts_or_gpu_claim(self):
        for key in ("elements", "mismatches", "packed_elements", "exception_elements",
                    "kernel_executed", "hardware_timings"):
            data = v.read("weights17.json")
            data[key] += 1
            with self.assertRaises(ValueError):
                v.weights(data)

    def test_weights_rejects_changed_references(self):
        for name in ("sources_sha256", "weights_sha256"):
            data = v.read("weights17.json")
            key = "gemm17.py" if name == "sources_sha256" else "model.layers.0.mlp.down_proj.weight"
            data[name][key] = "0" * 64
            with self.assertRaises(ValueError):
                v.weights(data)
        data = v.read("weights17.json")
        data["side_rows"][0]["down"] += 2
        with self.assertRaises(ValueError):
            v.weights(data)


if __name__ == "__main__":
    unittest.main()
