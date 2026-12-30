"""CPU-only checks for the stock Hugging Face KV measurement adapter."""
import importlib.util
import json
import unittest

import torch

HAS_HF = importlib.util.find_spec("transformers") is not None
if HAS_HF:
    from transformers import Qwen2Config
    from transformers.cache_utils import DynamicCache

    from amd_optimizer.kvcache_trace import TracedCache


def pair(n, offset=0):
    # Qwen prefill commonly supplies transposed tensors rather than contiguous BHSD.
    bits = torch.arange(offset, offset + 16 * n, dtype=torch.int16).reshape(1, n, 2, 8)
    return tuple(x.view(torch.bfloat16).transpose(1, 2) for x in (bits, ~bits))


@unittest.skipUnless(HAS_HF, "requires the eager Transformers dependency")
class TraceTests(unittest.TestCase):
    def setUp(self):
        self.config = Qwen2Config(
            hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=2, max_position_embeddings=16, use_sliding_window=False,
        )

    def assert_pair(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))

    @torch.inference_mode()
    def test_matches_dynamic_and_accounts_per_layer(self):
        cache = TracedCache(self.config)
        baseline = DynamicCache(config=self.config)
        self.assertEqual(cache.tail(0), ())
        for count in (3, 1):
            for index in (0, 1):
                item = pair(count, 100 * index)
                self.assert_pair(cache.update(*item, index), baseline.update(*item, index))
        report = cache.report()
        self.assertEqual(report["live_bytes"], 2 * 4 * 64)
        self.assertEqual(report["peak_bytes"], report["live_bytes"])
        self.assertEqual(report["reallocations"], 4)
        self.assertEqual(report["copied_bytes"], 2 * (3 + 4) * 64)
        self.assertEqual([e["live_bytes"] for e in report["events"]], [192, 384, 448, 512])
        first, _, third, _ = report["events"]
        self.assertIsNone(first["old"])
        self.assertEqual(first["changed"], {"key": None, "value": None})
        self.assertEqual(first["added"]["key"]["stride"], list(pair(3)[0].stride()))
        self.assertEqual(third["changed"], {"key": True, "value": True})
        self.assertEqual(third["old_copied_bytes"], 3 * 64)
        self.assertEqual(third["added_bytes"], 64)
        self.assertEqual(third["new"]["key"]["shape"], [1, 2, 4, 8])
        self.assertEqual(third["new"]["value"]["stride"], list(cache.layers[0].values.stride()))
        self.assertNotIn("ptr", json.dumps(report, allow_nan=False))
        first["added"]["key"]["shape"].clear()
        self.assertTrue(cache.report()["events"][0]["added"]["key"]["shape"])

    @torch.inference_mode()
    def test_borrowed_capacity_is_not_copied_or_counted_as_live(self):
        backing = [pair(12, 20 * i) for i in (0, 1)]
        prefix = tuple(tuple(t[:, :, 1:4] for t in old) for old in backing)
        cache = TracedCache(self.config, prefix)
        self.assertEqual(cache.get_seq_length(), 3)
        self.assertEqual(cache.report()["live_bytes"], 0)
        self.assertIs(cache.layers[0].keys, prefix[0][0])
        with self.assertRaises(NotImplementedError):
            cache.reset()
        for i in (0, 1):
            appended = pair(2, i + 200)
            actual = cache.update(*appended, i)
            expected = tuple(torch.cat((p, a), dim=2)
                             for p, a in zip(prefix[i], appended, strict=True))
            self.assert_pair(actual, expected)
            self.assert_pair(backing[i], pair(12, 20 * i))
        for i, item in enumerate(cache.tail(3)):
            self.assert_pair(item, pair(2, i + 200))
        report = cache.report()
        self.assertEqual(report["peak_bytes"], 2 * 5 * 64)
        for index, event in enumerate(report["events"]):
            self.assertTrue(event["borrowed"])
            self.assertEqual(event["layer"], index)
            self.assertEqual(event["old"]["key"]["storage_bytes"], 12 * 32)
            self.assertEqual(event["old"]["key"]["valid_bytes"], 3 * 32)
            self.assertEqual(event["old_copied_bytes"], 3 * 64)
            self.assertEqual(event["live_bytes"], (1 + index) * 5 * 64)

    @torch.inference_mode()
    def test_disabled_trace_keeps_outputs_but_no_measurements(self):
        prefix = (pair(2), pair(2, 1))
        off = TracedCache(self.config, prefix, trace=False)
        on = TracedCache(self.config, prefix)
        for i in (0, 1):
            self.assert_pair(off.update(*pair(1), i), on.update(*pair(1), i))
        stats = off.report()
        self.assertEqual(stats["events"], [])
        for name in ("live_bytes", "peak_bytes", "copied_bytes", "reallocations"):
            self.assertIsNone(stats[name])

    def test_no_partial_commit_or_invalid_index(self):
        cache = TracedCache(self.config)
        for index in (-1, 2, True):
            with self.assertRaises(ValueError):
                cache.update(*pair(1), index)
        cache.update(*pair(2), 0)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            cache.tail(0)
        cache.update(*pair(2), 1)
        for start in (-1, True, 3):
            with self.assertRaises(ValueError):
                cache.tail(start)
        self.assertEqual(cache.tail(2)[0][0].numel(), 0)
        with self.assertRaises(ValueError):
            cache.update(*pair(15), 0)
        self.assertEqual(len(cache.report()["events"]), 2)

    def test_reject_invalid_prefix(self):
        valid = pair(2)
        for prefix in ((valid,), (valid, pair(1)), (pair(17), pair(17)),
                       (valid, (valid[0].float(), valid[1])),
                       (valid, (valid[0][:, :1], valid[1]))):
            with self.assertRaises(ValueError):
                TracedCache(self.config, prefix)
