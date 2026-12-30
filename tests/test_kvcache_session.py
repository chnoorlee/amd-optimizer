"""Offline integration checks on a small randomly initialized native Qwen2."""
import hashlib
import importlib.util
import unittest
from unittest.mock import patch

import torch
HAS_HF = importlib.util.find_spec("transformers") is not None
if HAS_HF:
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from amd_optimizer.kvcache_session import CheckedSession, _Arm, compare
    from amd_optimizer.kvcache_store import Scope


def tiny():
    torch.manual_seed(13)
    cfg = Qwen2Config(hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                      vocab_size=128, num_hidden_layers=2, intermediate_size=64,
                      max_position_embeddings=128, attn_implementation="sdpa")
    return Qwen2ForCausalLM(cfg).bfloat16().eval()


@unittest.skipUnless(HAS_HF, "requires the eager Transformers dependency")
class SessionTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny()
        self.scope = Scope("a", "b", "tiny", "weights", "raw", "cpu", 2, 2, 8, 128)
        self.s = CheckedSession(self.model, str, self.scope, enabled=True, block_size=4)
        self.addCleanup(self.s.close)

    def test_default_matches_native_full(self):
        s = CheckedSession(self.model, str, self.scope)
        with torch.inference_mode():
            x = self.model(input_ids=torch.tensor([[3, 4, 5]]), use_cache=True,
                           logits_to_keep=1).logits[0, -1]
        r = s.generate([3, 4, 5], max_new_tokens=1)
        self.assertIsNone(r["reuse"])
        self.assertEqual(r["full"]["ids"], [int(x.argmax())])
        self.assertEqual(r["full"]["logits_sha256"],
                         [hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest()])
        self.assertEqual(s.pool.live_bytes, 0)
        s.close()

    def test_eos_last_unconsumed_and_continuation(self):
        prompt = [3, 4, 5]
        token = self.s.generate(prompt, max_new_tokens=1)["full"]["ids"][0]
        r = self.s.generate(prompt, max_new_tokens=4, eos_ids=[token])
        self.assertEqual(r["reuse"]["reason"], "no_suffix")
        self.assertEqual(r["reuse"]["ids"], [token])
        self.assertEqual(r["reuse"]["bank_after"]["length"], 3)
        r = self.s.generate(prompt + [token], max_new_tokens=2)
        self.assertEqual(r["reuse"]["prefill"], 1)
        self.assertEqual(r["reuse"]["bank_after"]["length"], 5)
        self.assertEqual(r[r["selected"]]["logits_sha256"], r["full"]["logits_sha256"])

    def test_positions_mask_and_divergence_recovery(self):
        self.s.generate([3, 4, 5, 7], max_new_tokens=1)
        seen = []

        def observe(module, args, kwargs):
            seen.append((kwargs["position_ids"].tolist(), kwargs["attention_mask"].tolist()))

        with self.model.register_forward_pre_hook(observe, with_kwargs=True):
            r = self.s.generate([3, 4, 5, 7, 8, 9], max_new_tokens=1)
        self.assertEqual(seen, [([list(range(6))], [[1]*6]), ([[4, 5]], [[1]*6])])
        self.assertEqual(r["reuse"]["reused"], 4)
        self.assertEqual(r[r["selected"]]["logits_sha256"], r["full"]["logits_sha256"])
        if not r["comparison"]["exact"]:
            self.assertEqual(r["fallback"], "divergence")
            self.assertEqual(self.s.pool.live_bytes, 0)

    def test_bit_change_rejects_even_when_output_unchanged(self):
        run = self.s._run

        def corrupt(reuse, *args):
            arm = run(reuse, *args)
            if reuse:
                arm.rows[-1].view(torch.uint8)[0] ^= 1
            return arm

        with patch.object(self.s, "_run", side_effect=corrupt):
            r = self.s.generate([4, 5], max_new_tokens=2)
        self.assertEqual(r["comparison"]["first_logit"]["step"], 1)
        self.assertIsNone(r["comparison"]["first_token"])
        self.assertIsNone(r["comparison"]["first_character"])
        self.assertEqual((r["selected"], r["fallback"]), ("full", "divergence"))
        self.assertEqual(self.s.pool.live_bytes, 0)
        self.assertEqual(self.s.generate([4, 5, 6], max_new_tokens=1)["reuse"]["reason"], "cold")

    def test_signed_zero_and_missing_step(self):
        row = torch.tensor([0.], dtype=torch.bfloat16)
        a = _Arm([row], (2,), "a", {})
        b = _Arm([-row], (3,), "b", {})
        self.assertFalse(compare(a, b)["exact"])
        self.assertEqual(compare(a, b)["first_token"], 0)
        self.assertEqual(compare(a, b)["first_character"], 0)
        b = _Arm([row, row], (2, 3), "aa", {})
        self.assertEqual(compare(a, b)["first_logit"], dict(step=1, reason="missing_step"))

    def test_partial_then_miss_and_long_to_short_peak(self):
        self.s.generate([1]*20, max_new_tokens=1)
        size = self.s.pool.live_bytes
        r = self.s.generate([1, 2], max_new_tokens=1)["reuse"]
        self.assertEqual((r["common"], r["reused"], r["reason"]), (1, 0, "partial"))
        self.assertEqual(r["peak_kv_sampled_bytes"], size)
        r = self.s.generate([2, 3], max_new_tokens=1)["reuse"]
        self.assertEqual((r["common"], r["reused"], r["reason"]), (0, 0, "miss"))

    def test_budget_and_nonfinite_fall_back(self):
        s = CheckedSession(self.model, str, self.scope, enabled=True, max_bytes=0)
        r = s.generate([3], max_new_tokens=1)
        self.assertEqual((r["selected"], r["fallback"]), ("full", "capacity"))
        self.assertEqual(s.pool.live_bytes, 0)
        s.close()
        run = self.s._run

        def fail(reuse, *args):
            if reuse:
                raise FloatingPointError()
            return run(reuse, *args)

        with patch.object(self.s, "_run", side_effect=fail):
            r = self.s.generate([3], max_new_tokens=1)
        self.assertEqual((r["selected"], r["fallback"]), ("full", "nonfinite"))
        self.assertEqual(self.s.pool.live_bytes, 0)

    def test_cancel_after_forward(self):
        self.s.generate([3], max_new_tokens=1)
        values = iter([False, False, False, True])
        with self.assertRaises(InterruptedError):
            self.s.generate([3, 4], max_new_tokens=2, cancelled=lambda: next(values))
        self.assertEqual(self.s.pool.live_bytes, 0)
        with self.assertRaises(RuntimeError):
            self.s.generate([3], max_new_tokens=1)

    def test_exception_reset_and_recovery(self):
        self.s.generate([3], max_new_tokens=1)
        with patch.object(self.model, "forward", side_effect=RuntimeError("forward failed")):
            with self.assertRaisesRegex(RuntimeError, "forward failed"):
                self.s.generate([3, 4], max_new_tokens=2)
        self.assertEqual(self.s.pool.live_bytes, 0)
        self.assertEqual(self.s.generate([3, 4], max_new_tokens=1)["reuse"]["reason"], "cold")

    def test_bad_input_model_change_and_inference_weights(self):
        for ids in ([], [128], [-1], [False], [3]*128):
            with self.assertRaises(ValueError):
                self.s.generate(ids, max_new_tokens=1)
        self.s.generate([3], max_new_tokens=1)
        with torch.no_grad():
            next(self.model.parameters()).add_(1)
        with self.assertRaisesRegex(RuntimeError, "model changed"):
            self.s.generate([3, 5], max_new_tokens=1)
        self.assertEqual(self.s.pool.live_bytes, 0)
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, "outside inference_mode"):
            CheckedSession(tiny(), str, self.scope)
