import importlib.util
import unittest

import torch

from amd_optimizer.qwen_gateup import make_gateup
from amd_optimizer.qwen_stream import _DEFAULT, _TILES, _config, _pack, _version, make_stream


class StreamTests(unittest.TestCase):
    def test_layout_preserves_all_weight_bits(self):
        # Treat each possible BF16 bit pattern as opaque storage, including NaNs.
        bits = torch.arange(32 * 3584, dtype=torch.int32).short().view(32, 3584)
        gate, up = bits.view(torch.bfloat16), bits.flip(1).view(torch.bfloat16)
        packed = _pack(gate, up)
        self.assertEqual(packed.shape, (32, 28, 32, 4, 2))
        self.assertTrue(packed.is_contiguous())
        for i, source in enumerate((gate, up)):
            restored = packed[..., i].transpose(2, 3).reshape_as(source)
            self.assertTrue(torch.equal(source.view(torch.int16), restored.view(torch.int16)))

    def test_non_integer_tile_rejected(self):
        from amd_optimizer.qwen_gateup import _config as plain_config

        for configure in (plain_config, _config):
            for tile in ((1.0, 1, 4), (True, 1, 4), (1, 1, 4.0)):
                with self.assertRaisesRegex(ValueError, "tile"):
                    configure(tile)

    def test_full_tiles_and_input_guards(self):
        self.assertIn(_DEFAULT, _TILES)
        self.assertEqual(len(_TILES), len(set(_TILES)))
        for tile in _TILES:
            config, options = _config(tile)
            self.assertEqual(18944 % config["BM"], 0)
            self.assertEqual(config["UNROLL"] % 4, 0)
            self.assertEqual(112 % config["UNROLL"], 0)
            self.assertFalse(options["enable_fp_fusion"])
        with self.assertRaisesRegex(ValueError, "tile"):
            _config((1, 1, 3))
        w = torch.empty(1)
        with self.assertRaisesRegex(ValueError, "GPU"):
            make_stream(w, w)

    def test_regular_and_inference_version_counters(self):
        with torch.inference_mode(False):
            regular = torch.ones(1)
            version = _version(regular)
            regular.add_(1)
            self.assertNotEqual(version, _version(regular))
        with torch.inference_mode():
            self.assertIsNone(_version(torch.ones(1)))


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class StreamGPUTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")

    @torch.inference_mode()
    def test_matches_unpacked_on_all_tiles_and_misaligned_inputs(self):
        rng = torch.Generator(device="cuda").manual_seed(701)

        def rand(rows, cols):
            return torch.randn((rows, cols), dtype=torch.bfloat16, device="cuda", generator=rng)

        g, u = rand(18944, 3584) / 64, rand(18944, 3584) / 64
        reference = make_gateup(g, u)
        inputs = [rand(1, 3584), rand(1, 3584), rand(1, 3585)[:, 1:]]
        expected = [reference(x).view(torch.int16) for x in inputs]
        for tile in _TILES:
            op = make_stream(g, u, tile=tile)
            for x, bits in zip(inputs, expected, strict=True):
                self.assertTrue(torch.equal(op(x).view(torch.int16), bits), tile)
            self.assertEqual(op.calls, len(inputs))
            del op

    def test_bad_inputs_and_stale_snapshot(self):
        w = torch.zeros((18944, 3584), dtype=torch.bfloat16, device="cuda")
        with self.assertRaisesRegex(ValueError, "unchanged"):
            make_stream(w, w.T)
        op = make_stream(w, w)
        x = w[:1]
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            op(x)
        with torch.inference_mode():
            for bad in (x.float(), x[0], w[:2], x[:, :10], x.cpu()):
                with self.assertRaises(ValueError):
                    op(bad)
            w[0, 0] = 1
            with self.assertRaisesRegex(ValueError, "unchanged"):
                op(x)
        self.assertEqual(op.calls, 0)
