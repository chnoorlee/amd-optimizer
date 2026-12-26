import unittest
from unittest.mock import patch

import torch

from amd_optimizer.__main__ import complete, fingerprint
from amd_optimizer.bench import check, device_info, sample


class MeasurementTests(unittest.TestCase):
    def test_nonfinite_shape_dtype_residual_and_precision_gates(self):
        y = torch.ones((2, 8), dtype=torch.float16)
        ref = y, y
        self.assertTrue(check(ref, ref)["valid"])
        for invalid in (y.float(), y[0], -y, y * 1.01, y * float("inf"), y * float("nan")):
            self.assertFalse(check((invalid, y), ref)["valid"])
        self.assertFalse(check((y, y + 0.001), ref)["valid"])
        self.assertFalse(check((y, y), (y * float("nan"), y))["valid"])

    def test_refuse_implicit_fallback(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "No CPU"):
                device_info("rocm")
        with patch("torch.cuda.is_available", return_value=True), patch("torch.version.hip", "6.0"):
            with self.assertRaisesRegex(RuntimeError, "Requested cuda"):
                device_info("cuda")

    def test_invalid_or_missing_measurement_is_incomplete(self):
        data = {"native": {"valid": True}, "fused": {"valid": True}}
        case = {"measurements": data}
        self.assertFalse(complete(case))
        data["compile"] = {"valid": False}
        self.assertFalse(complete(case))
        data["compile"]["valid"] = True
        self.assertTrue(complete(case))

    def test_input_hash_includes_shape_precision_and_content(self):
        x = torch.ones(2, 3, dtype=torch.bfloat16)
        values = [x, x.view(3, 2), x.half(), -x]
        self.assertEqual(len({fingerprint([value]) for value in values}), 4)
        self.assertEqual(fingerprint([x]), fingerprint([x.clone()]))

    def test_event_sampling_uses_one_replay_or_all_dispatches(self):
        with patch("torch.cuda.Event") as event:
            event.return_value.elapsed_time.return_value = 2.0
            for graph in [True, False]:
                calls = []
                result = sample(lambda: calls.append(1), {"graph": graph, "repeats": 20})
                self.assertEqual(result, 100)
                self.assertEqual(len(calls), 1 if graph else 20)
