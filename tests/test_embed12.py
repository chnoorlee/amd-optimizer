"""Device tests for lossless input lookup, including the exceptional rows."""
import importlib.util
import unittest
from types import SimpleNamespace

import torch

from amd_optimizer.embed12 import _Embedding, convert


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires a Triton GPU")
class TestPackedEmbedding(unittest.TestCase):
    @torch.inference_mode()
    def test_all_codes_and_exceptional_rows(self):
        w = torch.empty((32, 3584), dtype=torch.bfloat16, device="cuda")
        bits = w.view(torch.int16)
        codes = torch.arange(8192, device=w.device, dtype=torch.int32)
        bits.view(-1, 8192).copy_((0x3000 | (codes & 4095) | ((codes >> 12) << 15)).short())
        regular = _Embedding(w, None)
        self.assertEqual(regular.side_rows, 0)
        ids = torch.arange(w.size(0), device=w.device)
        self.assertTrue(torch.equal(regular(ids).view(torch.int16), bits))
        bits[0, 0] = -32768
        bits[8, 512:516] = bits.new_tensor([0x7FC3, -128, 0, 0x7F80])
        bits[-1, -1] = 0x4000
        mixed = _Embedding(w, 0)
        self.assertEqual(mixed.side_rows, 3)
        self.assertEqual(mixed.packed_bytes, w.numel() // 8 * 13 + 32 * 4 + 3 * 3584 * 2)
        wanted = bits.clone()
        w.zero_()
        self.assertTrue(torch.equal(mixed(ids).view(torch.int16), wanted))
        for dtype in (torch.int32, torch.int64):
            repeated = torch.tensor([[31, 0, 3, 8, 31, 3]], device=w.device, dtype=dtype)
            self.assertTrue(torch.equal(mixed(repeated).view(torch.int16), wanted[repeated]))
            self.assertTrue(torch.equal(mixed(repeated[:, -1:]).view(torch.int16),
                                        wanted[repeated[:, -1:]]))

    @torch.inference_mode()
    def test_inference_contract(self):
        w = torch.full((16, 3584), 0.25, dtype=torch.bfloat16, device="cuda")
        for bad in (w.half(), w.t(), w[:7], w.cpu()):
            with self.assertRaises(ValueError):
                _Embedding(bad, None)
        lookup = _Embedding(w, None)
        ids = torch.arange(16, device=w.device)
        for bad in (ids.float(), ids.cpu(), ids[::2], ids[:0], ids.repeat(257)):
            with self.assertRaises(ValueError):
                lookup(bad)
        lookup.train()
        with self.assertRaises(ValueError):
            lookup(ids)

    @torch.inference_mode()
    def test_private_conversion_and_retirement(self):
        if torch.cuda.mem_get_info()[0] < 3 * 2**30:
            self.skipTest("requires room for both representations during setup")
        table = torch.full((152064, 3584), 0.25, dtype=torch.bfloat16, device="cuda")
        table[-1, -1] = -2
        embedding = torch.nn.Embedding.from_pretrained(table).eval()
        model = SimpleNamespace(
            training=False, model=SimpleNamespace(embed_tokens=embedding),
            lm_head=SimpleNamespace(weight=table.new_empty(0)),
            config=SimpleNamespace(tie_word_embeddings=True),
        )
        with self.assertRaises(ValueError):
            convert(model)
        self.assertIs(model.model.embed_tokens, embedding)
        model.config.tie_word_embeddings = False
        info = convert(model)
        self.assertEqual(info["checked"], table.size(0))
        self.assertEqual(info["checked_bytes"], table.nbytes)
        self.assertEqual(info["side_rows"], 1)
        self.assertLess(info["bytes"], table.nbytes)
        self.assertEqual(model.model.embed_tokens.weight.numel(), 0)
        ids = torch.tensor([[0, 152063, 1]], device=table.device)
        self.assertTrue(torch.equal(model.model.embed_tokens(ids), table[ids]))
