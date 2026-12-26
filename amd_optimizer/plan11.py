"""Build a private, inference-only model with compressed frozen projections.

The plan consumes the model it loads. Ordinary HF forwards and state_dict
export require the original checkpoint. Never convert a caller's live model.
"""
import gc

import torch
from torch.nn.functional import linear

from . import qwen, qwen_prefill9
from .qwen_decode8 import DecodePlan
from .qwen_direct import _bind_layer
from .single11 import Projection


class _Prefill:
    def __init__(self, mode, long_gate, long_down):
        self.single = mode == "single"
        self.long_gate, self.long_down = long_gate, long_down
        self.calls = self.down_calls = self.restores = 0

    def bind(self, joint, project):
        def run(x, gate, up, down, residual, swiglu):
            m = x.size(1)
            if self.single:
                gate, up = joint.materialize(), joint.materialize(1)
                self.restores += 2
            if m in qwen_prefill9.SUPPORTED:
                if m == 2033 and self.long_gate:
                    from .long_gate11 import gate_up
                else:
                    gate_up = qwen_prefill9.gate_up
                hidden = gate_up(x, gate, up)
                self.calls += 1
            else:
                hidden = swiglu(linear(x, gate), linear(x, up))
            del gate, up
            if self.single:
                down = project.materialize()
                self.restores += 1
            if m == 2033 and self.long_down:
                from .long_down11 import down_residual
                self.down_calls += 1
                return down_residual(hidden, down, residual)
            return residual + linear(hidden, down)
        return run


def _retire(*modules):
    # The layer closures for the original plan have been replaced. Only
    # bound forwards use this private model, which no longer owns dense weights.
    for mod in modules:
        mod.weight = torch.nn.Parameter(mod.weight.new_empty(0), requires_grad=False)


class _Plan(DecodePlan):
    def __init__(self, model, mode, *, long_gate, long_down, check_weights):
        if mode not in ("single", "fast") or not torch.is_inference_mode_enabled():
            raise ValueError("expected single or fast, inference only")
        super().__init__(model, "read")
        self.mode = mode
        self.prefill = _Prefill(mode, long_gate, long_down)
        self.params = ()
        self.checked = self.checked_bytes = 0
        self.storage = {"head": [], "gate": [], "down": []}

        def convert(kind, *modules):
            op = Projection(kind, *(mod.weight for mod in modules))
            self.storage[kind].append(dict(bytes=op.packed_bytes, side_rows=op.side_rows))
            if check_weights:
                for slot, mod in enumerate(modules):
                    w = mod.weight
                    if not torch.equal(op.materialize(slot).view(torch.int16), w.view(torch.int16)):
                        raise RuntimeError(f"{kind} changed BF16 bits during packing")
                    self.checked += 1
                    self.checked_bytes += w.nbytes
            if kind == "head" or mode == "single":
                _retire(*modules)
            return op

        head = convert("head", model.lm_head)
        head.finish = self.head.finish
        self.head = head
        gc.collect()
        for i, layer in enumerate(model.model.layers):
            mlp = layer.mlp
            joint = convert("gate", mlp.gate_proj, mlp.up_proj)
            project = convert("down", mlp.down_proj)
            self.gateups[i], self.downs[i] = joint, project
            fn = _bind_layer(
                layer, i, self.rope.forward, self.norms[2*i][1], self.norms[2*i + 1][1],
                self.add_square, self.variant, self.swiglu, (self.gemvs[i],), joint, project,
                self.outs[i], self._attention, self.prefill.bind(joint, project),
            )
            self.bindings[i] = layer, fn
            # Replaced launchers close over their own counters. Collect those
            # cycles during conversion instead of retaining all dense layers.
            if mode == "single" and i % 4 == 3:
                gc.collect()
        self.params = tuple(model.parameters())


@torch.inference_mode()
def load_plan(args, mode, *, long_gate=True, long_down=True, check_weights=True):
    """Read a separate local checkpoint. Use this model only via plan.activate()."""
    model, tokenizer, device, meta, hf = qwen.load_model(args)
    plan = _Plan(model, mode, long_gate=long_gate, long_down=long_down,
                 check_weights=check_weights)
    return plan, tokenizer, device, meta, hf
