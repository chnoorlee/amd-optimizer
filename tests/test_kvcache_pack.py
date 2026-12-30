import unittest

import torch

from amd_optimizer.kvcache_pack import PackedKV, pack


class PackedTest(unittest.TestCase):
    @torch.inference_mode()
    def test_storage_trace(self):
        from tools.kvcache.pack_check import audit
        from tools.kvcache.turn_bench import digest

        shape = (1, 4, 3, 128)
        tensors = [torch.ones(shape, dtype=torch.bfloat16) for _ in range(56)]
        hashes = [digest(t, shape) for t in tensors]
        result = audit(tensors, hashes)
        self.assertEqual(result["base_bytes"], 56)
        self.assertEqual(result["exception_bytes"], 0)
        self.assertEqual(result["raw_bytes"], 172032)
        self.assertEqual(result["stored_bytes"], 129080)
        self.assertEqual(result["restored_sha256"], hashes)
        hashes[0] = "0" * 64
        with self.assertRaises(ValueError):
            audit(tensors, hashes)

    @torch.inference_mode()
    def test_reject_shared_or_padded_storage(self):
        from tools.kvcache.pack_check import audit
        from tools.kvcache.turn_bench import digest

        x = torch.ones(1, 2, 3, 8, dtype=torch.bfloat16)
        for values in ([x, x], [x[:, :, :2]]):
            with self.assertRaisesRegex(ValueError, "independent"):
                audit(values, [digest(v, v.shape) for v in values])

    def roundtrip(self, x, compact):
        blob = pack(x)
        expected = x.contiguous().view(torch.int16).clone()
        self.assertEqual(blob.nbytes < x.numel() * 2, compact)
        self.assertEqual(blob.nbytes, blob.payload.numel())
        x.zero_()
        restored = blob.restore()
        self.assertTrue(torch.equal(expected, restored.view(torch.int16)))
        restored.zero_()
        self.assertTrue(torch.equal(expected, blob.restore().view(torch.int16)))
        return blob

    def test_all_words_and_escapes(self):
        all_bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        self.roundtrip(all_bits.clone().view(torch.bfloat16).reshape(1, 4, 128, 128), False)
        padded = torch.cat((all_bits, torch.zeros(4 * len(all_bits), dtype=torch.int16)))
        self.roundtrip(padded.view(torch.bfloat16).reshape(1, 4, -1, 128).transpose(1, 2), True)

    def test_high_and_low_exceptions(self):
        bits = torch.full((1, 4, 3, 128), -1, dtype=torch.int16)
        bits[0, 0, 0, :4] = torch.tensor([0, -32768, 127, 32767], dtype=torch.int16)
        blob = self.roundtrip(bits.view(torch.bfloat16), True)
        self.assertEqual(blob.payload[0].item(), 241)
        with self.assertRaises(ValueError):
            PackedKV(blob.shape, blob.payload[:-1]).restore()

    def test_odd_and_tiny(self):
        for n in (1, 2, 255):
            self.roundtrip(torch.ones((1, 1, n, 1), dtype=torch.bfloat16), False)
        self.roundtrip(torch.ones((1, 1, 1, 2), dtype=torch.bfloat16)[..., ::2], False)

    def test_reject_bad_inputs(self):
        for t in (torch.zeros(1, 2, 3, 4), torch.ones(1, dtype=torch.bfloat16),
                  torch.empty(1, 4, 0, 128, dtype=torch.bfloat16),
                  torch.ones(1, 1, 2, 3, dtype=torch.bfloat16, requires_grad=True)):
            with self.assertRaises(ValueError):
                pack(t)
        with self.assertRaises(ValueError):
            PackedKV((1, 4, 3, 128), torch.zeros(7, dtype=torch.uint8)).restore()
