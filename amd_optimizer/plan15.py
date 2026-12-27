"""Keep the v14 execution plan and replace only packed attention prefill."""
import gc

import torch

from . import attention15, decode14, plan12
from .plan14 import MatrixPrefill, _bind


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
        joint, out = attention15.convert(layer.self_attn)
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
