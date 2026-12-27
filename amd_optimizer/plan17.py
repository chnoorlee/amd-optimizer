"""Use the v15 weight format with on-chip MLP reuse and fused short O."""
from functools import partial

import torch

from . import attention17, gemm14, gemm17, plan15
from .plan14 import MatrixPrefill


class OnchipPrefill(MatrixPrefill):
    mlp = gemm17

    def bind(self, joint, project):
        previous = super().bind(joint, project)

        def run(x, residual, swiglu):
            if x.size(1) not in gemm14.SUPPORTED:
                return previous(x, residual, swiglu)
            hidden = self.mlp.gate_up(x, joint)
            self.calls += 1
            y = self.mlp.down_residual(hidden, project, residual)
            self.down_calls += 1
            return y

        return run


# Preserve the v16 layer order and lifetime of prefill tensors.
def _bind(plan, index, layer, *, wide=False):
    """Mirror qwen_direct._bind_layer's residual mode without dense references."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    attn = layer.self_attn
    scale = attn.scaling
    before, after = plan.norms[2*index][1], plan.norms[2*index+1][1]
    rotate, attention = plan.rope.forward, plan._attention
    joint, down = plan.gateups[index], plan.downs[index]
    qkv, out = plan.gemvs[index], plan.outs[index]
    prefill = plan.prefill.bind(joint, down)
    if wide:
        from . import attention18

        project_qkv = partial(attention18.prefill, op=qkv)
    else:
        project_qkv = qkv.prefill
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
        query, key, value = project_qkv(x)
        query = query.view(1, n, 28, 128).transpose(1, 2)
        key = key.view(1, n, 4, 128).transpose(1, 2)
        value = value.view(1, n, 4, 128).transpose(1, 2)
        query, key = rotate(query, key, *position_embeddings)
        key, value = cache.update(key, value, index, kwargs=kwargs)
        context, _ = sdpa_attention_forward(
            attn, query, key, value, attention_mask, dropout=0.0, scaling=scale, **kwargs
        )
        residual = attention17.add_out(context.reshape(1, n, 3584).contiguous(), out, hidden_states)
        del x, query, context
        forward.calls += 1
        return prefill(after(residual), residual, swiglu)

    forward.project_qkv = project_qkv
    forward.calls = forward.decode_calls = 0
    return forward


def validate_bindings(plan, wide):
    """Fail before timing if same-named Triton kernels have the wrong Python binding."""
    expected = gemm17
    if wide:
        from . import attention18, gemm18
        expected = gemm18
    if plan.prefill.mlp is not expected or len(plan.gemvs) != 28:
        raise RuntimeError("unexpected MLP plan or layer count")
    # The final norm has its own binding after the 28 decoder layers.
    for (_, forward), op in zip(plan.bindings[:28], plan.gemvs, strict=True):
        project = forward.project_qkv
        if wide:
            valid = (isinstance(project, partial) and project.func is attention18.prefill
                     and project.keywords.get("op") is op)
        else:
            valid = project == op.prefill
        if not valid:
            raise RuntimeError("unexpected QKV implementation")


@torch.inference_mode()
def load_plan(args, *, wide=False):
    plan, tokenizer, device, meta, hf = plan15.load_plan(args)
    plan.prefill = OnchipPrefill()
    if wide:
        from . import gemm18

        plan.prefill.mlp = gemm18
    for i, layer in enumerate(plan.model.model.layers):
        plan.bindings[i] = layer, _bind(plan, i, layer, wide=wide)
    validate_bindings(plan, wide)
    return plan, tokenizer, device, meta, hf
