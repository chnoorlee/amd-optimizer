"""Exercise the eager decoder bindings with storage-free projections and stub GPU ops."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from amd_optimizer.qwen_direct import DirectOps


def mock_model():
    def linear(src, dst, bias=False):
        return nn.Linear(src, dst, bias=bias, device="meta", dtype=torch.bfloat16)

    model = nn.Module()
    model.dtype = torch.bfloat16
    model.config = SimpleNamespace(
        model_type="qwen2",
        hidden_size=3584,
        intermediate_size=18944,
        num_attention_heads=28,
        num_key_value_heads=4,
        _attn_implementation="sdpa",
        hidden_act="silu",
    )
    model.model = nn.Module()
    model.model.norm = nn.Identity()
    model.model.layers = nn.ModuleList()
    for index in range(28):
        layer = nn.Module()
        layer.input_layernorm = nn.Identity()
        layer.post_attention_layernorm = nn.Identity()
        attn = layer.self_attn = nn.Module()
        attn.layer_idx, attn.head_dim, attn.sliding_window = index, 128, None
        attn.scaling = 128**-0.5
        attn._kernel_funcs = {"rotary_pos_emb": lambda q, k, c, s: (q, k)}
        attn.q_proj = linear(3584, 3584, True)
        attn.k_proj = linear(3584, 512, True)
        attn.v_proj = linear(3584, 512, True)
        attn.o_proj = linear(3584, 3584)
        mlp = layer.mlp = nn.Module()
        mlp.gate_proj = linear(3584, 18944)
        mlp.up_proj = linear(3584, 18944)
        mlp.down_proj = linear(18944, 3584)
        model.model.layers.append(layer)
    return model.eval()


def bind(model, variant="direct"):
    def rotate(self, q, k, cos, sin):
        self.calls += 1
        return q, k

    def rotate_one(self, *args):
        self.decode_calls = getattr(self, "decode_calls", 0) + 1
        return rotate(self, *args)

    def make_norm(module, *, native_mean=None):
        def norm(x, *, squares=None):
            norm.calls += 1
            norm.norm7_calls += int(native_mean is None and x.shape == (1, 1, 3584))
            norm.squares += int(squares is not None)
            return x

        norm.calls = norm.squares = norm.norm7_calls = 0
        norm._validate = Mock()
        norm._decode = Mock(side_effect=norm)
        return norm

    def add_square(x, y):
        add_square.calls += 1
        residual = x + y
        return residual, residual.float().square()

    def swiglu(gate, up):
        swiglu.calls += 1
        return gate * up

    swiglu.calls = 0
    swiglu._decode_inplace = Mock(side_effect=swiglu)

    def gemv(*weights):
        def decode(x, *extra):
            op.calls += 1
            if len(weights) == 2:
                return nn.functional.silu(
                    nn.functional.linear(x, weights[0])
                ) * nn.functional.linear(x, weights[1])
            if len(weights) == 1:
                projected = nn.functional.linear(x, weights[0])
                return extra[0] + projected if extra else projected
            return tuple(nn.functional.linear(x, w, b) for w, b in zip(weights[:3], weights[3:]))

        op = SimpleNamespace(calls=0, _validate=Mock(), _decode=decode)
        return op

    add_square.calls = 0
    sdpa = SimpleNamespace(
        sdpa_attention_forward=lambda attn, q, k, v, mask, **kwargs: (q.transpose(1, 2), None)
    )
    with (
        patch.dict(sys.modules, {"transformers.integrations.sdpa_attention": sdpa}),
        patch("amd_optimizer.qwen_ops.make_norm", make_norm),
        patch("amd_optimizer.qwen_ops.QwenRope.forward", rotate),
        patch("amd_optimizer.qwen_ops.QwenRope._decode_7b", rotate_one),
        patch("amd_optimizer.qwen_direct.make_swiglu", return_value=swiglu),
        patch("amd_optimizer.qwen_gateup.make_gateup", gemv),
        patch("amd_optimizer.qwen_residual.make_projection", gemv),
        patch("amd_optimizer.qwen_stream.make_stream", gemv),
        patch("amd_optimizer.qwen_norm7.make_norm7", make_norm),
        patch("amd_optimizer.qwen_gemv.make_gemv", gemv),
        patch("amd_optimizer.qwen_qkv.make_qkv", gemv),
        patch("amd_optimizer.qwen_direct.make_add_square", return_value=add_square),
    ):
        return DirectOps(model, variant)


class DirectOpsTests(unittest.TestCase):
    def test_reject_incompatible_configuration_and_modified_layers(self):
        model = mock_model()
        with self.assertRaises(ValueError):
            bind(model, "unknown")
        attn = model.model.layers[0].self_attn
        for obj, name, bad in (
            (model, "training", True),
            (model, "dtype", torch.float16),
            (model.config, "_attn_implementation", "eager"),
            (model.config, "num_key_value_heads", 8),
            (attn, "layer_idx", 1),
            (attn, "sliding_window", 1024),
            (attn, "o_proj", nn.Identity().eval()),
            (attn.o_proj, "bias", nn.Parameter(torch.empty(3584, device="meta"))),
        ):
            with (
                self.subTest(name=name),
                patch.object(obj, name, bad),
                self.assertRaises(ValueError),
            ):
                bind(model)
        attn.q_proj.register_forward_hook(lambda *args: None)
        with self.assertRaises(ValueError):
            bind(model)

    def test_reject_grad_training_or_replaced_parameter_at_activation(self):
        model = mock_model()
        plan = bind(model)
        with torch.enable_grad(), self.assertRaises(RuntimeError), plan.activate():
            self.fail("enabled gradients")
        with torch.inference_mode():
            model.train()
            with self.assertRaises(RuntimeError), plan.activate():
                self.fail("training mode")
            model.eval()
            proj = model.model.layers[0].self_attn.q_proj
            handle = proj.register_forward_hook(lambda *a: None)
            with self.assertRaises(RuntimeError), plan.activate():
                self.fail("late hook")
            handle.remove()
            funcs = model.model.layers[0].self_attn._kernel_funcs
            with (
                patch.dict(funcs, rotary_pos_emb=None),
                self.assertRaises(RuntimeError),
                plan.activate(),
            ):
                self.fail("modified rotation")
            proj.weight = nn.Parameter(torch.empty_like(proj.weight))
            with self.assertRaises(RuntimeError), plan.activate():
                self.fail("replaced parameter")
        self.assertTrue(plan.restored())

    @torch.inference_mode()
    def test_invalid_requests_restore_bindings_even_after_exceptions(self):
        model = mock_model()
        plan = bind(model)
        layer = model.model.layers[0]
        original = [m.forward for m in model.modules()]
        x = torch.empty(1, 1, 3584, device="meta", dtype=torch.bfloat16)
        for hidden, cache, tables in (
            (x, None, (None, None)),
            (x, object(), None),
            (x.expand(2, 1, 3584), object(), (None, None)),
        ):
            with self.assertRaisesRegex(RuntimeError, "KV cache"), plan.activate():
                with self.assertRaises(RuntimeError), plan.activate():
                    self.fail("nested activation")
                self.assertFalse(plan.restored())
                layer(hidden, cache=cache, position_embeddings=tables)
            self.assertTrue(plan.restored())
            self.assertEqual([m.forward for m in model.modules()], original)
        self.assertEqual(plan.layer_calls, 0)

    @torch.inference_mode()
    def test_prefill_decode_runner_counts_and_cache_order(self):
        model = mock_model()
        indices = []

        def update(key, value, index, **kwargs):
            indices.append(index)
            return key, value

        cache = SimpleNamespace(update=update)
        residual = ("down", "residual", "stream")
        mlp_variants = ("mlp", "decode", "gemv", "qkv", "gateup", "fused", *residual)
        for variant in ("direct", "square", "dispatch", "lean", "lean_dispatch", *mlp_variants):
            with (
                self.subTest(variant=variant),
                patch("torch.cuda.current_device", return_value=None),
                patch(
                    "torch.nn.functional.scaled_dot_product_attention",
                    side_effect=lambda q, k, v, **kwargs: q,
                ) as sdpa,
            ):
                indices.clear()
                plan = bind(model, variant)
                lean = variant in ("lean", "lean_dispatch", *mlp_variants)
                with plan.activate() as active:
                    for length in (3, 1):
                        x = torch.empty(1, length, 3584, device="meta", dtype=torch.bfloat16)
                        for layer in active.model.layers:
                            x = layer(x, cache=cache, position_embeddings=(None, None))
                        self.assertEqual(active.model.norm(x).shape, (1, length, 3584))
                        self.assertEqual(sdpa.call_count, 28 if lean and length == 1 else 0)
                if lean:
                    for call in sdpa.call_args_list:
                        self.assertEqual(call.kwargs, dict(scale=128**-0.5, enable_gqa=True))
                        self.assertEqual(call.args[0].shape, (1, 28, 1, 128))
                        self.assertEqual(call.args[1].shape, (1, 4, 1, 128))
                self.assertTrue(plan.restored())
                self.assertEqual(indices, list(range(28)) * 2)
                self.assertEqual(plan.layer_calls, 56)
                self.assertEqual(plan.decode_calls, 28 if lean else 0)
                joint = variant in ("gateup", "fused", *residual)
                self.assertEqual(plan.down_calls, 28 if variant in residual else 0)
                self.assertEqual(plan.out_calls, 28 if variant in residual[1:] else 0)
                for op in plan.downs + plan.outs:
                    op._validate.assert_called_once_with()
                self.assertEqual(plan.gateup_calls, 28 if joint else 0)
                self.assertEqual(plan.norm7_calls, 57 if variant in ("fused", *residual) else 0)
                for op in plan.gateups:
                    op._validate.assert_called_once_with()
                if joint:
                    self.assertEqual(plan.swiglu.calls, 28)
                    plan.swiglu._decode_inplace.assert_not_called()
                elif variant in mlp_variants:
                    self.assertEqual(plan.swiglu.calls, 56)
                    self.assertEqual(plan.swiglu._decode_inplace.call_count, 28)
                else:
                    self.assertIsNone(plan.swiglu)
                expected = {"gateup": 28, "fused": 28, "qkv": 28, "gemv": 56, "decode": 28}.get(
                    variant, 28 if variant in residual else 0
                )
                self.assertEqual(len(plan.gemvs), expected)
                self.assertEqual(plan.gemv_calls, expected)
                for op in plan.gemvs:
                    op._validate.assert_called_once_with()
                if variant in ("dispatch", "lean_dispatch"):
                    self.assertIsNone(plan.rope)
                    self.assertEqual(plan.norms, [])
                else:
                    self.assertEqual(plan.rope.calls, 56)
                    self.assertEqual(getattr(plan.rope, "decode_calls", 0), 28 if lean else 0)
                    self.assertEqual([fn.calls for _, fn in plan.norms], [2] * 57)
                    for i, (_, fn) in enumerate(plan.norms):
                        self.assertEqual(fn._validate.call_count, int(lean))
                        self.assertEqual(fn._decode.call_count, int(lean and i < 56))
                    squares = 2 if variant == "square" else 0
                    self.assertEqual([fn.squares for _, fn in plan.norms], [0, squares] * 28 + [0])
                if variant == "square":
                    self.assertEqual(plan.add_square.calls, 56)
                else:
                    self.assertIsNone(plan.add_square)

    @torch.inference_mode()
    def test_lean_uses_standard_attention_with_mask_bias_or_another_device(self):
        model = mock_model()
        x = torch.empty(1, 1, 3584, device="meta", dtype=torch.bfloat16)
        cache = SimpleNamespace(update=lambda k, v, *args, **kwargs: (k, v))
        for variant in ("lean", "lean_dispatch"):
            with (
                self.subTest(variant=variant),
                patch("torch.nn.functional.scaled_dot_product_attention") as sdpa,
            ):
                plan = bind(model, variant)
                with plan.activate():
                    for device, kwargs in (
                        (None, {"attention_mask": object()}),
                        (None, {"position_bias": object()}),
                        (None, {"softcap": 1.0}),
                        (0, {}),
                    ):
                        with patch("torch.cuda.current_device", return_value=device):
                            y = model.model.layers[0](
                                x, cache=cache, position_embeddings=(None, None), **kwargs
                            )
                            self.assertEqual(y.shape, x.shape)
                sdpa.assert_not_called()
                self.assertEqual(plan.layer_calls, 4)
                self.assertEqual(plan.decode_calls, 0)
                self.assertTrue(plan.restored())
