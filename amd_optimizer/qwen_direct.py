"""Eager, single-request layer adapters for unmodified HF Qwen2.5-7B."""

from contextlib import contextmanager

import torch
from torch.nn import functional as F

from .qwen_ops import QwenOps
from .qwen_square import make_add_square
from .qwen_swiglu import make_swiglu

OUT_VARIANTS = ("residual", "stream")
DOWN_VARIANTS = ("down", *OUT_VARIANTS)
NORM7_VARIANTS = ("fused", *DOWN_VARIANTS)
GATEUP_VARIANTS = ("gateup", *NORM7_VARIANTS)
QKV_VARIANTS = ("qkv", *GATEUP_VARIANTS)
MLP_VARIANTS = ("mlp", "decode", "gemv", *QKV_VARIANTS)
LEAN_VARIANTS = ("lean", "lean_dispatch", *MLP_VARIANTS)
GEMVS_PER_LAYER = {"decode": 1, "gemv": 2, **dict.fromkeys(QKV_VARIANTS, 1)}


def _bind_layer(layer, index, rotate, before, after, add_square, variant, swiglu, gemvs, joint,
                down_op, out_op, decode8=None, prefill=None):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    attn, mlp = layer.self_attn, layer.mlp
    q, k, v = attn.q_proj, attn.k_proj, attn.v_proj
    qw, kw, vw, ow = q.weight, k.weight, v.weight, attn.o_proj.weight
    qb, kb, vb = q.bias, k.bias, v.bias
    gate, up, down = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
    scale = attn.scaling
    linear, silu = F.linear, F.silu

    lean = variant in LEAN_VARIANTS
    if lean:
        before_one = getattr(before, "_decode", before)
        after_one = getattr(after, "_decode", after)
        rotate_one = getattr(getattr(rotate, "__self__", None), "_decode_7b", rotate)
        sdpa = F.scaled_dot_product_attention
        # Both gate and up are fresh temporary outputs owned by this branch.
        activation_one = swiglu._decode_inplace if swiglu is not None else None
        qkv_mv = gemvs[0]._decode if variant in QKV_VARIANTS else None
        gateup_one = joint._decode if joint is not None else None
        down_one = down_op._decode if down_op else None
        out_one = out_op._decode if out_op else None
        output_mv = gemvs[0]._decode if variant == "decode" else None
        gate_mv, up_mv = (gemvs[0]._decode, gemvs[1]._decode) if len(gemvs) == 2 else (None, None)

    def forward(
        hidden_states,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        if (
            torch.is_grad_enabled()
            or layer.training
            or hidden_states.shape[0] != 1
            or cache is None
            or position_embeddings is None
        ):
            raise RuntimeError("expected single-request inference with a KV cache")
        # Decode only. Keep the original prefill, mask and cache behavior.
        if (
            lean
            and hidden_states.shape == (1, 1, 3584)
            and hidden_states.device.index == torch.cuda.current_device()
            and attention_mask is None
            and kwargs.get("position_bias") is None
            and kwargs.get("softcap") is None
        ):
            x = before_one(hidden_states).view(1, 3584)
            if qkv_mv is not None:
                query, key, value = qkv_mv(x)
                query = query.view(1, 28, 1, 128)
                key = key.view(1, 4, 1, 128)
                value = value.view(1, 4, 1, 128)
            else:
                query = linear(x, qw, qb).view(1, 28, 1, 128)
                key = linear(x, kw, kb).view(1, 4, 1, 128)
                value = linear(x, vw, vb).view(1, 4, 1, 128)
            if decode8 is not None:
                context = decode8(query, key, value, position_embeddings, cache, index, scale)
            else:
                query, key = rotate_one(query, key, *position_embeddings)
                key, value = cache.update(key, value, index, kwargs=kwargs)
                # Qwen2.5 SDPA uses unmasked GQA with no dropout on one query.
                context = sdpa(query, key, value, scale=scale, enable_gqa=True)
            flat = context.reshape(1, 3584)
            if out_one is None:
                projected = linear(flat, ow) if output_mv is None else output_mv(flat)
                residual = hidden_states + projected
            else:
                residual = out_one(flat, hidden_states)
            x = after_one(residual).view(1, 3584)
            forward.calls += 1
            forward.decode_calls += 1
            if gateup_one is not None:
                intermediate = gateup_one(x)
            elif activation_one is None:
                intermediate = silu(linear(x, gate)) * linear(x, up)
            elif gate_mv is None:
                intermediate = activation_one(linear(x, gate), linear(x, up))
            else:
                intermediate = activation_one(gate_mv(x), up_mv(x))
            if down_one is not None:
                return down_one(intermediate, residual)
            return residual + linear(intermediate, down)
        x = before(hidden_states)
        n = x.shape[1]
        query = linear(x, qw, qb).view(1, n, 28, 128).transpose(1, 2)
        key = linear(x, kw, kb).view(1, n, 4, 128).transpose(1, 2)
        value = linear(x, vw, vb).view(1, n, 4, 128).transpose(1, 2)
        query, key = rotate(query, key, *position_embeddings)
        key, value = cache.update(key, value, index, kwargs=kwargs)
        context, _ = sdpa_attention_forward(
            attn, query, key, value, attention_mask, dropout=0.0, scaling=scale, **kwargs
        )
        projected = linear(context.reshape(1, n, 3584).contiguous(), ow)
        if add_square is None:
            residual = hidden_states + projected
            x = after(residual)
        else:
            residual, squares = add_square(hidden_states, projected)
            x = after(residual, squares=squares)
        forward.calls += 1
        if prefill is not None:
            return prefill(x, gate, up, down, residual, swiglu)
        if swiglu is None:
            intermediate = silu(linear(x, gate)) * linear(x, up)
        else:
            intermediate = swiglu(linear(x, gate), linear(x, up))
        return residual + linear(intermediate, down)

    forward.calls = 0
    forward.decode_calls = 0
    return forward


class DirectOps:
    """Freeze parameter references once and bind only the decoder layers and final norm."""

    def __init__(self, model, variant, *, decode8=None, prefill=None):
        cfg = model.config
        if (
            variant not in ("direct", "square", "dispatch", *LEAN_VARIANTS)
            or model.training
            or cfg.model_type != "qwen2"
            or cfg.hidden_size != 3584
            or cfg.intermediate_size != 18944
            or cfg.num_attention_heads != 28
            or cfg.num_key_value_heads != 4
            or cfg._attn_implementation != "sdpa"
            or cfg.hidden_act != "silu"
            or len(model.model.layers) != 28
            or model.dtype != torch.bfloat16
        ):
            raise ValueError("requires unmodified BF16 SDPA Qwen2.5-7B")
        self.model, self.variant = model, variant
        self.active = False
        self.add_square = make_add_square() if variant == "square" else None
        self.swiglu = make_swiglu() if variant in MLP_VARIANTS else None
        self.gemvs = []
        self.gateups = []
        self.downs = []
        self.outs = []
        plan = QwenOps(model, "exact_mean")
        custom = variant not in ("dispatch", "lean_dispatch")
        self.rope = plan.rope if custom else None
        self.norms = plan.norms if custom else []
        if variant in NORM7_VARIANTS:
            from .qwen_norm7 import make_norm7

            self.norms = [(mod, make_norm7(mod)) for mod, _ in plan.norms]
        self.slots = plan.slots
        self.bindings = []
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            if (
                attn.layer_idx != i
                or attn.head_dim != 128
                or attn.sliding_window is not None
                or any(
                    m.training or m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m)
                    for m in layer.modules()
                )
            ):
                raise ValueError("unexpected decoder configuration or hooks")
            for mod in (
                attn.q_proj,
                attn.k_proj,
                attn.v_proj,
                attn.o_proj,
                layer.mlp.gate_proj,
                layer.mlp.up_proj,
                layer.mlp.down_proj,
            ):
                if type(mod) is not torch.nn.Linear or (
                    mod.bias is not None and mod not in (attn.q_proj, attn.k_proj, attn.v_proj)
                ):
                    raise ValueError("expected standard linear projections")
            rotate = self.rope.forward if custom else plan.slots[i][2]
            before = self.norms[2 * i][1] if custom else layer.input_layernorm.forward
            after = self.norms[2 * i + 1][1] if custom else layer.post_attention_layernorm.forward
            gemvs = ()
            if variant in QKV_VARIANTS:
                from .qwen_qkv import make_qkv

                q, k, v = attn.q_proj, attn.k_proj, attn.v_proj
                gemvs = (make_qkv(q.weight, k.weight, v.weight, q.bias, k.bias, v.bias),)
            elif variant in GEMVS_PER_LAYER:
                from .qwen_gemv import make_gemv

                projections = (
                    (attn.o_proj,)
                    if variant == "decode"
                    else (layer.mlp.gate_proj, layer.mlp.up_proj)
                )
                gemvs = tuple(make_gemv(m.weight) for m in projections)
            self.gemvs.extend(gemvs)
            joint = None
            if variant in GATEUP_VARIANTS:
                from .qwen_gateup import make_gateup

                weights = layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight
                if variant == "stream":
                    from .qwen_stream import make_stream

                    joint = make_stream(*weights)
                else:
                    joint = make_gateup(*weights)
                self.gateups.append(joint)
            down_op = out_op = None
            if variant in DOWN_VARIANTS:
                from .qwen_residual import make_projection

                down_op = make_projection(layer.mlp.down_proj.weight)
                self.downs.append(down_op)
                if variant in OUT_VARIANTS:
                    out_op = make_projection(attn.o_proj.weight)
                    self.outs.append(out_op)
            fn = _bind_layer(
                layer, i, rotate, before, after, self.add_square, variant, self.swiglu, gemvs, joint,
                down_op, out_op, decode8, prefill,
            )
            self.bindings.append((layer, fn))
        if custom:
            self.bindings.append(self.norms[-1])
        self.params = tuple(model.parameters())
        self.modules = tuple(model.model.layers.modules()) + (model.model.norm,)

    @property
    def layer_calls(self):
        return sum(fn.calls for _, fn in self.bindings[:28])

    @property
    def decode_calls(self):
        return sum(fn.decode_calls for _, fn in self.bindings[:28])

    @property
    def gemv_calls(self):
        return sum(fn.calls for fn in self.gemvs)

    @property
    def gateup_calls(self):
        return sum(fn.calls for fn in self.gateups)

    @property
    def down_calls(self):
        return sum(fn.calls for fn in self.downs)

    @property
    def out_calls(self):
        return sum(fn.calls for fn in self.outs)

    @property
    def norm7_calls(self):
        return sum(getattr(fn, "norm7_calls", 0) for _, fn in self.norms)

    def restored(self):
        return not self.active and all("forward" not in vars(mod) for mod, _ in self.bindings)

    @contextmanager
    def activate(self):
        if (
            torch.is_grad_enabled()
            or self.model.training
            or not self.restored()
            or any(
                m.training or m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m)
                for m in self.modules
            )
            or any(
                layer.self_attn._kernel_funcs is not slots or slots.get(key) is not original
                for layer, (slots, key, original) in zip(
                    self.model.model.layers, self.slots, strict=True
                )
            )
            or any(a is not b for a, b in zip(self.params, self.model.parameters(), strict=True))
        ):
            raise RuntimeError("requires an unchanged single-caller model under inference mode")
        if self.variant == "lean" or self.variant in MLP_VARIANTS:
            for _, norm in self.norms:
                norm._validate()
            for gemv in self.gemvs:
                gemv._validate()
            for op in (*self.gateups, *self.downs, *self.outs):
                op._validate()
        self.active = True
        try:
            for mod, fn in self.bindings:
                mod.forward = fn
            yield self.model
        finally:
            for mod, _ in self.bindings:
                vars(mod).pop("forward", None)
            self.active = False


def build_plan(model, variant):
    if variant == "exact_mean":
        return QwenOps(model, variant)
    return DirectOps(model, variant)
