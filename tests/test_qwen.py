import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from amd_optimizer import qwen


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_act="silu")
        self.gate_proj = nn.Linear(8, 12, bias=False)
        self.up_proj = nn.Linear(8, 12, bias=False)
        self.down_proj = nn.Linear(12, 8, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ToyQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen2")
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
        for layer in self.model.layers:
            layer.mlp = MLP()
        self.seen = []
        self.eval()

    def forward(self, input_ids, cache, use_cache, logits_to_keep):
        self.seen.append((input_ids.clone(), cache))
        x = F.one_hot(input_ids, 8).float()
        for layer in self.model.layers:
            x = layer.mlp(x)
        return SimpleNamespace(
            logits=x[:, -logits_to_keep:],
            cache=(cache or 0) + input_ids.shape[1] if use_cache else None,
        )


class QwenTests(unittest.TestCase):
    def test_weight_digest_tracks_exact_shards_and_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            single = root / "model.safetensors"
            single.write_bytes(b"single")
            self.assertEqual(qwen._weight_digest(root), qwen._digest([single]))
            index = root / "model.safetensors.index.json"
            a, b = root / "a.safetensors", root / "b.safetensors"
            a.write_bytes(b"a")
            b.write_bytes(b"b")

            def select(name):
                index.write_text(json.dumps({"weight_map": {"gate": name}}), encoding="utf-8")

            select(a.name)
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                qwen._weight_digest(root)
            single.unlink()
            digest = qwen._weight_digest(root)
            self.assertEqual(digest, qwen._digest([index, a]))
            select(b.name)
            self.assertNotEqual(digest, qwen._weight_digest(root))
            for invalid in ("../a.safetensors", "missing.safetensors", None):
                select(invalid)
                with self.assertRaises(ValueError):
                    qwen._weight_digest(root)

    def test_duplicate_tokenized_prompts_rejected_before_gpu_use(self):
        tokenizer = SimpleNamespace(encode=lambda s, **kwargs: [ord(s) if s in ("A", "B") else 7])
        with self.assertRaisesRegex(ValueError, "distinct prompts"):
            qwen._inputs(tokenizer, 32)

    @torch.inference_mode()
    def test_packing_preserves_original_and_restores_after_exceptions(self):
        model = ToyQwen()
        mlp = model.model.layers[0].mlp
        original = mlp.gate_proj.weight
        x = torch.randn(1, 5, 8)
        expected = mlp(x)
        blocks = qwen.pack(model)
        self.assertIs(mlp.gate_proj.weight, original)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with qwen.using_mlps(model, blocks):
                self.assertIs(model.model.layers[0].mlp, blocks[0])
                torch.testing.assert_close(blocks[0](x), expected)
                raise RuntimeError("abort")
        self.assertIs(model.model.layers[0].mlp, mlp)
        self.assertIs(mlp.gate_proj.weight, original)

    @torch.inference_mode()
    def test_storage_is_shared_as_contiguous_disjoint_views_after_opt_in(self):
        model = ToyQwen()
        blocks = qwen.pack(model)
        expected = [layer.mlp(torch.ones(1, 8)) for layer in model.model.layers]
        qwen.share_gate_up_weights(model, blocks)
        for layer, block, y in zip(model.model.layers, blocks, expected):
            mlp = layer.mlp
            for proj, view in zip((mlp.gate_proj, mlp.up_proj), block.packed.chunk(2)):
                self.assertFalse(proj.weight.requires_grad)
                self.assertTrue(proj.weight.is_contiguous())
                self.assertEqual(proj.weight.data_ptr(), view.data_ptr())
            torch.testing.assert_close(mlp(torch.ones(1, 8)), y)
            torch.testing.assert_close(block(torch.ones(1, 8)), y)

    @torch.inference_mode()
    def test_reject_mismatched_blocks_before_rebinding_any_weight(self):
        model = ToyQwen()
        blocks = qwen.pack(model)
        orig = model.model.layers[0].mlp.gate_proj.weight
        with self.assertRaises(ValueError):
            qwen.share_gate_up_weights(model, blocks[::-1])
        blocks[1].packed.add_(1)
        with self.assertRaises(ValueError):
            qwen.share_gate_up_weights(model, blocks)
        self.assertIs(model.model.layers[0].mlp.gate_proj.weight, orig)

    def test_reject_training_bias_hooks_and_autograd(self):
        model = ToyQwen()
        with self.assertRaises(ValueError):
            qwen.pack(model.train())
        blocks = qwen.pack(model.eval())
        with self.assertRaises(RuntimeError):
            blocks[0](torch.ones(2, 8))
        mlp = model.model.layers[0].mlp
        handle = mlp.gate_proj.register_forward_hook(lambda *args: None)
        with self.assertRaises(ValueError):
            qwen.pack(model)
        handle.remove()
        mlp.up_proj = nn.Linear(8, 12, bias=True).eval()
        with self.assertRaises(ValueError):
            qwen.pack(model)

    @torch.inference_mode()
    def test_prefill_decode_plans_use_real_shapes_and_fallback(self):
        model = ToyQwen()
        blocks = qwen.pack(model)
        prompt = torch.tensor([[1, 2, 3, 4]])
        invoked = []

        def choose(x, packed, down, device, protocol):
            def plan(x, packed, down):
                invoked.append(x.shape[1])
                return qwen.packed_linear(x, packed, down)

            return plan, x.shape[1]

        with patch("amd_optimizer.projections.select_pair", side_effect=choose):
            plans, log = qwen.calibrate(model, blocks, prompt, {}, {})
        self.assertEqual(log, {"prefill": 4, "decode": 1})
        self.assertFalse(model.model.layers[0].mlp._forward_pre_hooks)
        with qwen.using_mlps(model, blocks, plans):
            qwen._trajectory(qwen._stepper(model), prompt, 3)
            qwen._trajectory(qwen._stepper(model), prompt[:, :3], 1)
        self.assertEqual(invoked, [4, 4, 1, 1, 1, 1])
        self.assertFalse(blocks[0].plans)

    @torch.inference_mode()
    def test_teacher_forcing_and_kv_cache_advancement(self):
        model = ToyQwen()
        forced = torch.tensor([[5, 6, 7]])
        prompt = torch.tensor([[1, 2, 3, 4]])
        ids, scores = qwen._trajectory(qwen._stepper(model), prompt, 3, forced=forced)
        self.assertEqual(ids.shape, (1, 3))
        self.assertEqual(scores.shape, (3, 8))
        self.assertEqual([cache for _, cache in model.seen], [None, 4, 5])
        self.assertEqual([x.item() for x, _ in model.seen[1:]], [5, 6])

    @torch.inference_mode()
    def test_decode_only_runs_original_prefill(self):
        model = ToyQwen()
        blocks = qwen.pack(model)
        prefill = torch.randn(1, 7, 8)
        decode = prefill[:, :1]
        expected = model.model.layers[0].mlp(prefill)

        def zero(x, packed, down):
            return torch.zeros_like(x)

        plans = {(tuple(x.shape), x.device, x.dtype): zero for x in (prefill, decode)}
        with qwen.using_mlps(model, blocks, plans, decode_only=True):
            with patch("amd_optimizer.qwen.packed_linear", side_effect=AssertionError):
                self.assertTrue(torch.equal(blocks[0](prefill), expected))
                self.assertEqual(blocks[0](decode).count_nonzero().item(), 0)
        self.assertFalse(blocks[0].decode_only)

    def test_deployment_uses_both_checks_and_falls_back_on_small_gain(self):
        def result(t, guard=True, quality=True):
            return dict(
                median={"total_ms": t},
                calibration_quality={"valid": guard},
                quality={"valid": quality},
            )

        results = dict(
            native=result(100),
            packed=result(50, guard=False),
            tuned=result(55, quality=False),
            decode_only=result(97),
        )
        self.assertEqual(qwen._deployment(results)["selected"], "native")
        results["decode_only"] = result(92)
        report = qwen._deployment(results)
        self.assertEqual(report["selected"], "decode_only")
        self.assertEqual(report["eligible"], ["native", "decode_only"])
        results["native"] = result(100, guard=False)
        self.assertIsNone(qwen._deployment(results)["selected"])

    def test_logits_gate_can_fail_despite_identical_greedy_ids(self):
        prompt = torch.tensor([[2, 1]])

        def step(x, cache):
            return torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16), 1

        ids, scores = qwen._trajectory(step, prompt, 4)
        result = qwen._quality(step, prompt, 4, (ids, scores * 1.03))
        self.assertEqual(result["greedy_matches"], 4)
        self.assertFalse(result["valid"])

    def test_legacy_cache_name_and_nonfinite_rejection(self):
        class Legacy(nn.Module):
            def forward(self, past_key_values, input_ids, **kwargs):
                return SimpleNamespace(
                    logits=input_ids[:, :, None], past_key_values=past_key_values + 1
                )

        _, cache = qwen._stepper(Legacy())(torch.ones(1, 3), 4)
        self.assertEqual(cache, 5)
        x = torch.ones(3, 4)
        self.assertTrue(qwen._errors(x, x)["valid"])
        self.assertFalse(qwen._errors(x * 2, x)["valid"])
        self.assertFalse(qwen._errors(x * float("nan"), x)["valid"])
        self.assertTrue(qwen._errors(x * 1.01, x, torch.bfloat16)["valid"])
        self.assertFalse(qwen._errors(x * 1.01, x, torch.float16)["valid"])

    def test_nonfinite_question_is_reported(self):
        prompt = torch.tensor([[1, 1]])

        def step(x, cache=None):
            return torch.tensor([[1.0, float("nan") if x is bad else 2.0]]), 1

        bad = torch.zeros_like(prompt)
        baseline = qwen._trajectory(step, prompt, 2)
        result = qwen._quality(step, prompt, 2, baseline, [bad] * len(qwen.QUESTIONS), [0, 1])
        self.assertFalse(result["task_finite"])
        self.assertFalse(result["valid"])


if __name__ == "__main__":
    unittest.main()
