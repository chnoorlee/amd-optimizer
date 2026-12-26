"""Bind direct packed prefill to the immutable single-copy inference plan."""
import gc

import torch

from . import embed12, gemm12
from .plan11 import _Prefill
from .qwen_direct import _bind_layer
from .staged11 import load_staged


class DirectPrefill(_Prefill):
    def __init__(self):
        super().__init__("single", True, True)

    def bind(self, joint, project):
        fallback = super().bind(joint, project)

        def run(x, gate, up, down, residual, swiglu):
            if x.size(1) not in gemm12.SUPPORTED:
                return fallback(x, gate, up, down, residual, swiglu)
            hidden = gemm12.gate_up(x, joint)
            self.calls += 1
            y = gemm12.down_residual(hidden, project, residual)
            self.down_calls += 1
            return y
        return run


@torch.inference_mode()
def load_plan(args):
    """Return a private frozen plan. Use only via the bound inference entry point."""
    plan, tokenizer, device, meta, hf = load_staged(args)
    plan.embedding = embed12.convert(plan.model)
    plan.params = tuple(plan.model.parameters())
    plan.modules += (plan.model.model.embed_tokens,)
    plan.prefill = DirectPrefill()
    for i, layer in enumerate(plan.model.model.layers):
        joint, project = plan.gateups[i], plan.downs[i]
        fn = _bind_layer(
            layer, i, plan.rope.forward, plan.norms[2*i][1], plan.norms[2*i + 1][1],
            plan.add_square, plan.variant, plan.swiglu, (plan.gemvs[i],), joint, project,
            plan.outs[i], plan._attention, plan.prefill.bind(joint, project),
        )
        plan.bindings[i] = layer, fn
    gc.collect()
    return plan, tokenizer, device, meta, hf
