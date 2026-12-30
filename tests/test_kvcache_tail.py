import importlib.util
import unittest

import torch
from tools.kvcache.turn_bench import digest, forward, hit_length

HAS_HF = importlib.util.find_spec("transformers") is not None
if HAS_HF:
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.cache_utils import DynamicCache
    from amd_optimizer.kvcache_tail import new_tail


@unittest.skipUnless(HAS_HF, "requires Transformers")
class TailTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.c = Qwen2Config(hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                             vocab_size=128, num_hidden_layers=2, intermediate_size=64,
                             max_position_embeddings=128, attn_implementation="sdpa")

    def test_strict_extensions(self):
        self.assertEqual(hit_length([1, 2], [1, 2, 3]), 2)
        for prompt in ([1, 2], [1], [1, 3, 4], [3, 1, 2]):
            self.assertEqual(hit_length([1, 2], prompt), 0)

    @torch.inference_mode()
    def test_storage_and_visibility(self):
        layer = new_tail(self.c, 6).layers[0]
        a = torch.randn(1, 2, 4, 8, dtype=torch.bfloat16)
        b = torch.randn_like(a)
        old = layer.update(a, b)
        self.assertEqual(layer.get_mask_sizes(2), (6, 0))
        current = layer.update(b[:, :, :2], a[:, :, :2])
        for x, y, before, after in zip((a, b), (b, a), old, current):
            self.assertEqual(before.data_ptr(), after.data_ptr())
            self.assertTrue(torch.equal(before, x))
            self.assertTrue(torch.equal(after, torch.cat([x, y[:, :, :2]], dim=2)))
        with self.assertRaises(ValueError):
            layer.update(a, b)
        self.assertEqual(layer.get_seq_length(), 6)
        with self.assertRaises(RuntimeError):
            layer.crop(-1)
        layer.reset()
        self.assertEqual(layer.get_seq_length(), 0)
        self.assertIsNone(layer.buffers)

    def test_invalid_inputs(self):
        for n in (False, 0, 130, 1.5):
            with self.assertRaises(ValueError):
                new_tail(self.c, n)
        layer = new_tail(self.c, 8).layers[0]
        a = torch.ones(1, 2, 4, 8, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            layer.update(a, a)
        with torch.inference_mode():
            for b in (a.float(), a.expand(2, -1, -1, -1), a[:, :, :0]):
                with self.assertRaises(ValueError):
                    layer.update(b, b)
            self.assertEqual(layer.get_seq_length(), 0)
            layer.update(a, a)
            with self.assertRaises(ValueError):
                layer.update(a[:, :1], a[:, :1])
            self.assertEqual(layer.get_seq_length(), 4)

    @torch.inference_mode()
    def test_square_causal_prefill(self):
        from tools.kvcache.aligned_check import aligned_prefill, restore_first, save_first
        from tools.kvcache.cross_check import snapshot

        model = Qwen2ForCausalLM(self.c).bfloat16().eval()
        meta = dict(heads=2, layers=2, head_dim=8)
        prior = DynamicCache(config=self.c)
        forward(model, prior, [3, 4, 5], 0, "cpu")
        saved = save_first(prior)
        for suffix in ([4], [4, 5, 7], [4, 5, 7, 8, 9]):
            full = DynamicCache(config=self.c)
            ref = forward(model, full, [3, *suffix], 0, "cpu")
            cache = restore_first(self.c, saved)
            row = aligned_prefill(model, cache, suffix)
            self.assertEqual(digest(ref, (128,)), digest(row, (128,)))
            self.assertEqual(snapshot(full, meta, 1 + len(suffix)),
                             snapshot(cache, meta, 1 + len(suffix)))
            with self.assertRaises(ValueError):
                aligned_prefill(model, cache, suffix)

    @torch.inference_mode()
    def test_resume_from_packed_tensors(self):
        from tools.kvcache.pack_check import capture
        from tools.kvcache.turn_bench import prior_hashes

        model = Qwen2ForCausalLM(self.c).bfloat16().eval()
        meta = dict(seed=[3, 4, 5], heads=2, layers=2, head_dim=8, vocab=128)
        cache = DynamicCache(config=self.c)
        row = forward(model, cache, meta["seed"], 0, "cpu")
        hashes = prior_hashes(row, cache, meta)
        token = row.argmax().item()
        following = forward(model, cache, [token], 3, "cpu")
        ref = dict(ids=[following.argmax().item()], logits=[digest(following, (128,))],
                   kv=[[digest(t, (1, 2, 4, 8)) for layer in cache.layers
                        for t in (layer.keys, layer.values)]])
        result = capture(model, meta, meta["seed"], hashes, ref, 0)
        self.assertEqual(result["continuation"]["input_id"], token)
        ref["kv"][0][-1] = "0" * 64
        with self.assertRaisesRegex(ValueError, "continuation"):
            capture(model, meta, meta["seed"], hashes, ref, 0)

    @torch.inference_mode()
    def test_prefix_digests_match_actual_snapshots(self):
        model = Qwen2ForCausalLM(self.c).bfloat16().eval()
        for cache in (DynamicCache(config=self.c), new_tail(self.c, 8)):
            end, snapshots = 0, {}
            for part in ([3, 4, 5, 7], [8, 9], [10], [11]):
                forward(model, cache, part, end, "cpu")
                end += len(part)
                snapshots[end] = [digest(t, (1, 2, end, 8)) for layer in cache.layers
                                  for t in (layer.keys, layer.values)]
            for length, expected in snapshots.items():
                actual = [digest(t[:, :, :length], (1, 2, length, 8)) for layer in cache.layers
                          for t in (layer.keys, layer.values)]
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
