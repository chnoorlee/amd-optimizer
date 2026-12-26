import json
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from amd_optimizer import cache, optimize
from amd_optimizer.attention import reference
from amd_optimizer.bench import check, search
from amd_optimizer.kernels import Config
from amd_optimizer.layers import CausalAttention
from amd_optimizer.model import SwiGLUBlock
from amd_optimizer.projections import ProjectedBlock, ProjectionPair, block_variants
from amd_optimizer.suite import complete, make_data


class CalibrationTests(unittest.TestCase):
    def test_custom_threshold_reaches_pair_selection(self):
        block = SwiGLUBlock(4, 8).eval()
        args = (torch.ones(1, 4),) * 2
        with patch(
            "amd_optimizer.projections.select_pair", return_value=(ProjectionPair(), {})
        ) as pick:
            block_variants(block, args, None, {}, {"min_gain": 0.01})
            self.assertEqual(pick.call_args.kwargs["min_gain"], 0.01)

    def test_cache_scope_and_corruption(self):
        model = nn.Linear(8, 4, bias=False)
        with tempfile.TemporaryDirectory() as folder:

            def location(rows=2, arch="gfx942", repeats=10):
                return cache.location(
                    folder, model, (torch.ones(rows, 8),), {"arch": arch}, {"repeats": repeats}
                )

            path = location()
            self.assertEqual(cache.read(path), {})
            cache.save(path, linear="valid", down=None)
            self.assertEqual(cache.read(path), {"linear": "valid"})
            self.assertEqual(
                len({path, location(1), location(arch="gfx950"), location(repeats=2)}), 4
            )
            for s in ("", "[]", '{"linear": 1}', "broken"):
                path.write_text(s, encoding="utf-8")
                self.assertEqual(cache.read(path), {})

    def test_cached_name_is_only_a_hint(self):
        options = [Config(1, 1), Config(1, 2)]
        with (
            patch("amd_optimizer.bench.prepare") as prepare,
            patch("amd_optimizer.bench.sample", return_value=3),
        ):

            def run(expected, hint):
                prepare.side_effect = [(None, {"valid": v}, None) for v in expected]
                return search(options, lambda cfg: lambda: None, (), None, {"budget": 2}, hint)

            winner, record = run([True], options[1].key())
            self.assertEqual(winner, options[1])
            self.assertEqual(len(record["trials"]), 1)
            self.assertEqual(record["trials"][0]["strategy"], "cache")
            winner, record = run([False, True], options[1].key())
            self.assertEqual(winner, options[0])
            self.assertEqual(len(record["trials"]), 2)
            winner, record = run([False, False], "unknown")
            self.assertIsNone(winner)
            self.assertIsNone(record["best"])

    def test_validate_single_tensor(self):
        x = torch.ones(8, dtype=torch.bfloat16)
        self.assertTrue(check(x, x)["valid"])
        for invalid in (x + 1, (x, x), x.half(), x.view(2, 4), x * float("nan")):
            self.assertFalse(check(invalid, x)["valid"])

    def test_no_implicit_bias_or_unsupported_module(self):
        class Doubled(nn.Linear):
            def forward(self, x):
                return super().forward(x) * 2

        block = SwiGLUBlock(4, 8)
        block.down = Doubled(8, 4, bias=False)
        with self.assertRaisesRegex(TypeError, "unmodified"):
            optimize(block.eval(), (torch.zeros(1, 4),) * 2)
        inputs = (torch.ones(1, 4),)
        with self.assertRaisesRegex(ValueError, "bias"):
            optimize(nn.Linear(4, 8).eval(), inputs)
        with self.assertRaises(TypeError):
            optimize(nn.ReLU().eval(), inputs)
        with self.assertRaisesRegex(ValueError, "Softmax"):
            optimize(nn.Softmax(0).eval(), inputs)
        with self.assertRaisesRegex(ValueError, "GPU"):
            optimize(nn.Linear(4, 8, bias=False).eval(), inputs)

    def test_cached_prefix_native_causality(self):
        for qlen, klen in ((1, 5), (3, 7), (6, 6)):
            q = torch.randn(1, 4, qlen, 16).half()
            k, v = torch.randn(2, 1, 2, klen, 16).half()
            torch.testing.assert_close(
                CausalAttention()(q, k, v), reference(q, k, v), rtol=0.002, atol=0.002
            )

    def test_default_pair_reuses_weights(self):
        model = SwiGLUBlock(8, 13).eval()
        wrapper = ProjectedBlock(model, ProjectionPair())
        args = torch.randn(2, 4, 8).unbind(0)
        torch.testing.assert_close(wrapper(*args), model(*args))
        self.assertIs(wrapper.block.gate_up.weight, model.gate_up.weight)

    def test_independent_inputs_and_failed_records(self):
        protocol = dict(seed=73, heads=4, kv_heads=2, context=117, head_dim=16)
        args, heldout = make_data(protocol, "attention", 1, torch.float16)
        self.assertEqual(heldout[1].shape, (1, 2, 117, 16))
        self.assertFalse(torch.equal(args[0], heldout[0]))
        case = dict(
            scope="down",
            configs={"linear": None},
            calibration={n: dict(valid=True) for n in ("native", "compile", "triton")},
            measurements={n: dict(valid=True) for n in ("native", "compile", "triton")},
        )
        self.assertFalse(complete(case))
        case["configs"]["linear"] = "cfg"
        self.assertTrue(complete(case))
        case["calibration"]["compile"]["valid"] = False
        self.assertFalse(complete(case))
        case["calibration"]["compile"]["valid"] = True
        case["measurements"]["triton"]["valid"] = False
        self.assertFalse(complete(case))


@unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
class IntegrationTests(unittest.TestCase):
    @torch.inference_mode()
    def test_optimize_cached_and_uncached(self):
        backend = "rocm" if torch.version.hip else "cuda"
        x = torch.randn(3, 64, device="cuda", dtype=torch.float16)
        q = x.reshape(1, 1, 3, 64)
        workloads = (
            (nn.Softmax(-1), (x,)),
            (nn.Linear(64, 96, bias=False), (x,)),
            (CausalAttention(), (q, q, q)),
            (SwiGLUBlock(64, 128), (x, x)),
        )
        with tempfile.TemporaryDirectory() as folder:
            for model, args in workloads:
                model = model.cuda().half().eval()
                for cached in (False, True):
                    selected, record = optimize(
                        model, args, backend=backend, budget=2, cache_dir=folder, return_report=True
                    )
                    self.assertTrue(check(selected(*args), model(*args))["valid"])
                    json.dumps(record, allow_nan=False)
                    components = record["tuning"]
                    histories = [v for k, v in components.items() if k != "pair"]
                    if "pair" in components:
                        histories.extend(components["pair"][k] for k in ("gate", "down"))
                    for name in histories:
                        self.assertIsNotNone(name["best"])
                        self.assertEqual(
                            name["trials"][0]["strategy"], "cache" if cached else "initial"
                        )
