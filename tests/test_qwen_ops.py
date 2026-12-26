import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from amd_optimizer.compile_eager import jobs
from amd_optimizer.qwen_ops import QwenOps, QwenRope


def mock_model():
    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen2")
    model.model = nn.Module()
    model.model.norm = nn.Identity()
    model.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
    for key, layer in zip(("apply_rotary_pos_emb", "rotary_pos_emb"), model.model.layers):
        layer.self_attn = nn.Module()
        layer.self_attn._kernel_funcs = {key: nn.Identity()}
        layer.input_layernorm = nn.Identity()
        layer.post_attention_layernorm = nn.Identity()
    return model.eval()


class QwenOpsTests(unittest.TestCase):
    @torch.inference_mode()
    def test_only_selected_modules_change_and_restore_after_exception(self):
        for variant, use_rope, count, native_mean in (
            ("rope", True, 0, False),
            ("norm", False, 5, False),
            ("both", True, 5, False),
            ("hybrid", False, 5, True),
            ("exact_mean", True, 5, True),
        ):
            with self.subTest(variant=variant), patch("amd_optimizer.qwen_ops.make_norm") as bind:
                model, other = mock_model(), mock_model()
                bind.return_value = lambda x: x + 1
                hooks = [layer.self_attn._kernel_funcs for layer in model.model.layers]
                before = [dict(hook) for hook in hooks]
                plan = QwenOps(model, variant)
                self.assertEqual(bind.call_count, count)
                for call in bind.call_args_list:
                    self.assertIs(call.kwargs["native_mean"], native_mean)
                self.assertTrue(plan.restored())
                with self.assertRaisesRegex(RuntimeError, "abort"):
                    with plan.activate() as active:
                        self.assertIs(active, model)
                        self.assertFalse(plan.restored())
                        for hook, original in zip(hooks, before):
                            key = next(iter(hook))
                            self.assertIs(hook[key], plan.rope if use_rope else original[key])
                        self.assertEqual(model.model.norm(2), 3 if count else 2)
                        self.assertEqual(other.model.norm(2), 2)
                        self.assertIsInstance(
                            other.model.layers[0].self_attn._kernel_funcs["apply_rotary_pos_emb"],
                            nn.Identity,
                        )
                        with self.assertRaises(RuntimeError), plan.activate():
                            self.fail("nested activation")
                        raise RuntimeError("abort")
                self.assertEqual(hooks, before)
                self.assertTrue(plan.restored())
                self.assertEqual(model.model.norm(2), 2)
                with plan.activate():
                    self.assertTrue(plan.active)
                self.assertTrue(plan.restored())

    def test_reject_unknown_variant_model_and_training(self):
        model = mock_model()
        with self.assertRaises(ValueError):
            QwenOps(model, "invalid")
        with self.assertRaises(ValueError):
            QwenOps(model.train(), "rope")
        model.config.model_type = "llama"
        with self.assertRaises(ValueError):
            QwenOps(model.eval(), "rope")

    def test_missing_or_ambiguous_hook(self):
        for keys in ((), ("unknown",), ("apply_rotary_pos_emb", "rotary_pos_emb")):
            model = mock_model()
            model.model.layers[1].self_attn._kernel_funcs = dict.fromkeys(keys)
            with self.assertRaisesRegex(RuntimeError, "RoPE"):
                QwenOps(model, "rope")
            hook = model.model.layers[0].self_attn._kernel_funcs["apply_rotary_pos_emb"]
            self.assertIsInstance(hook, nn.Identity)

    def test_reject_preexisting_forward_and_hooks(self):
        for preexisting in ("forward", "hook", "pre"):
            model = mock_model()
            norm = model.model.layers[0].input_layernorm
            if preexisting == "forward":
                norm.forward = lambda x: x
            elif preexisting == "hook":
                norm.register_forward_hook(lambda *args: None)
            else:
                norm.register_forward_pre_hook(lambda *args: None)
            with self.assertRaisesRegex(ValueError, "unmodified"):
                QwenOps(model, "norm")

    def test_reject_grad_and_changed_state_at_activation(self):
        model = mock_model()
        plan = QwenOps(model, "rope")
        with torch.enable_grad(), self.assertRaises(RuntimeError), plan.activate():
            self.fail("grad enabled")
        with torch.inference_mode():
            model.train()
            with self.assertRaises(RuntimeError), plan.activate():
                self.fail("training")
            model.eval()
            slots = model.model.layers[0].self_attn._kernel_funcs
            replacement = nn.Identity()
            slots["apply_rotary_pos_emb"] = replacement
            with self.assertRaises(RuntimeError), plan.activate():
                self.fail("stale hook")
            self.assertIs(slots["apply_rotary_pos_emb"], replacement)

    def test_offline_coverage(self):
        configs = {(op, tuple(shape), key) for op, shape, key, _ in jobs(None, "bf16")}
        self.assertEqual(len(configs), 9)
        suite = list(jobs(None, "bf16", True, True, True))
        self.assertEqual(len(suite), 19)
        self.assertEqual({row[0] for row in suite[:2]}, {"gateup", "norm7"})
        self.assertEqual(len(list(jobs(None, "fp16", True, True, True))), 9)
        self.assertEqual(len(list(jobs(None, "fp16", True))), 9)
        self.assertEqual(len(list(jobs(None, "bf16", True))), 10)
        for width, hq, hk in ((1536, 12, 2), (2048, 16, 2), (3584, 28, 4)):
            self.assertIn(("rope", (hq, hk, 128), "joint_qk"), configs)
            for key in ("fused", "native_mean"):
                self.assertIn(("rmsnorm", (width,), key), configs)


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class QwenRopeGPUTests(unittest.TestCase):
    @torch.inference_mode()
    def check_dtype(self, dtype):
        import triton

        rope = QwenRope()
        rng = torch.Generator(device="cuda").manual_seed(55)

        def check(x, actual, cos, sin):
            left, right = x.chunk(2, dim=-1)
            rotated = torch.cat((-right, left), dim=-1)
            expected = x * cos[:, None] + rotated * sin[:, None]
            self.assertEqual(actual.stride(), x.stride())
            self.assertEqual(actual.dtype, x.dtype)
            self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

        for hq, hk in ((12, 2), (16, 2), (28, 4)):
            for length, offset in ((1, 0), (13, 0), (1, 0), (13, 1)):
                with self.subTest(hq=hq, length=length, offset=offset):

                    def projection(heads):
                        data = torch.randn(
                            length * heads * 128 + offset, generator=rng, device="cuda", dtype=dtype
                        )
                        return data[offset:].view(1, length, heads, 128).transpose(1, 2)

                    q, k = projection(hq), projection(hk)
                    angle = torch.randn((1, length, 128), generator=rng, device="cuda")
                    cos, sin = angle.cos().to(dtype), angle.sin().to(dtype)
                    qo, ko = rope(q, k, cos, sin)
                    check(q, qo, cos, sin)
                    check(k, ko, cos, sin)
                    if hq == 28 and length == 1:
                        dq, dk = rope._decode_7b(q, k, cos, sin)
                        check(q, dq, cos, sin)
                        check(k, dk, cos, sin)
                        with self.assertRaisesRegex(ValueError, "trig tables"):
                            rope._decode_7b(q, k, cos.float(), sin)
                    if length > 1:
                        with self.assertRaises(ValueError):
                            rope(q.contiguous(), k, cos, sin)
        self.assertEqual(rope.calls, 14)
        if triton.__version__.startswith("3.4."):
            self.assertEqual(len(rope.runners), 6)

    def test_fp16(self):
        self.check_dtype(torch.float16)

    def test_bf16(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")
        self.check_dtype(torch.bfloat16)
