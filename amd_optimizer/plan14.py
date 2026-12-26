"""One frozen Qwen plan with packed attention and MLP matrix products."""
import gc

import torch

from . import attention14, decode14, gemm14, plan12
from .plan11 import _Prefill


class MatrixPrefill(_Prefill):
    def __init__(self):
        super().__init__("single", True, True)

    def bind(self, joint, project):
        fallback = super().bind(joint, project)

        def run(x, residual, swiglu):
            if x.size(1) not in gemm14.SUPPORTED:
                return fallback(x, None, None, None, residual, swiglu)
            hidden = gemm14.gate_up(x, joint)
            self.calls += 1
            y = gemm14.down_residual(hidden, project, residual)
            self.down_calls += 1
            return y
        return run


def _bind(plan, index, layer):
    """Mirror qwen_direct._bind_layer's residual mode without dense references."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    attn = layer.self_attn
    scale = attn.scaling
    before, after = plan.norms[2*index][1], plan.norms[2*index+1][1]
    rotate, attention = plan.rope.forward, plan._attention
    joint, down = plan.gateups[index], plan.downs[index]
    qkv, out = plan.gemvs[index], plan.outs[index]
    prefill = plan.prefill.bind(joint, down)
    before_one, after_one = before._decode, after._decode
    qkv_one, out_one = qkv._decode, out._decode
    joint_one, down_one = joint._decode, down._decode
    swiglu = plan.swiglu

    def forward(hidden_states, attention_mask=None, position_ids=None, cache=None,
                use_cache=False, position_embeddings=None, **kwargs):
        if (torch.is_grad_enabled() or layer.training or hidden_states.shape[0] != 1
                or cache is None or position_embeddings is None):
            raise RuntimeError("expected single-request inference with a KV cache")
        if (hidden_states.shape == (1, 1, 3584)
                and hidden_states.device.index == torch.cuda.current_device()
                and attention_mask is None and kwargs.get("position_bias") is None
                and kwargs.get("softcap") is None):
            query, key, value = qkv_one(before_one(hidden_states).view(1, 3584))
            context = attention(query.view(1, 28, 1, 128), key.view(1, 4, 1, 128),
                                value.view(1, 4, 1, 128), position_embeddings, cache, index, scale)
            residual = out_one(context.reshape(1, 3584), hidden_states)
            x = after_one(residual).view(1, 3584)
            forward.calls += 1
            forward.decode_calls += 1
            return down_one(joint_one(x), residual)
        x = before(hidden_states)
        n = x.shape[1]
        query, key, value = qkv.prefill(x)
        query = query.view(1, n, 28, 128).transpose(1, 2)
        key = key.view(1, n, 4, 128).transpose(1, 2)
        value = value.view(1, n, 4, 128).transpose(1, 2)
        query, key = rotate(query, key, *position_embeddings)
        key, value = cache.update(key, value, index, kwargs=kwargs)
        context, _ = sdpa_attention_forward(
            attn, query, key, value, attention_mask, dropout=0.0, scaling=scale, **kwargs
        )
        residual = hidden_states + out.prefill(context.reshape(1, n, 3584).contiguous())
        forward.calls += 1
        return prefill(after(residual), residual, swiglu)

    forward.calls = forward.decode_calls = 0
    return forward


@torch.inference_mode()
def load_plan(args):
    """Consume a private single-copy model. Conversion runs outside the timer."""
    plan, tokenizer, device, meta, hf = plan12.load_plan(args)
    plan.prefill = MatrixPrefill()
    plan.params = ()
    plan.attention_storage = []
    for i, layer in enumerate(plan.model.model.layers):
        plan.gateups[i] = decode14.upgrade(plan.gateups[i])
        plan.downs[i] = decode14.upgrade(plan.downs[i])
        joint, out = attention14.convert(layer.self_attn)
        plan.gemvs[i], plan.outs[i] = joint, out
        for kind, op in (("qkv", joint), ("o", out)):
            plan.attention_storage.append(dict(kind=kind, bytes=op.packed_bytes,
                                              side_rows=op.side_rows, checked=op.checked,
                                              checked_bytes=op.checked_bytes))
        plan.bindings[i] = layer, _bind(plan, i, layer)
        if i % 4 == 3:
            gc.collect()
    plan.params = tuple(plan.model.parameters())
    gc.collect()
    return plan, tokenizer, device, meta, hf
