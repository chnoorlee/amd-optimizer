"""Operator substitutions for one unmodified BF16 Qwen2.5-7B greedy request."""

from contextlib import contextmanager

import torch
from torch.nn import functional as F

from .qwen_direct import DirectOps
from .qwen_gqa8 import make_gqa
from .qwen_head8 import make_head
from .qwen_prefill9 import Prefill
from .qwen_kv8 import make_rope_kv

EOS = (151645, 151643)
TILE = (16, 8, 4, 8, 2)
# Every non-control plan includes the same residual kernels as v0.7.
VARIANTS = {
    "lean_dispatch": (), "residual": (),
    "kv": ("kv",), "head": ("head",), "gqa": ("short",),
    "kvhead": ("kv", "head"), "kvshort": ("kv", "short"),
    "short": ("kv", "short", "head"), "split": ("kv", "split", "head"),
    "kvsplit": ("kv", "split"), "read": ("kv", "split", "head", "read"),
}
VARIANTS["gate9"] = VARIANTS["read"] + ("gate9",)
VARIANTS["down9"] = VARIANTS["gate9"] + ("down9",)
VARIANTS["full"] = VARIANTS["down9"] + ("packed",)
VARIANTS["all9"] = VARIANTS["full"] + ("force_long",)


class _Scores:
    """Dispatch just the greedy argmax. HF still owns the complete score tensor."""

    def __init__(self, plan, scores, ids):
        self.plan, self.scores, self.ids = plan, scores, ids

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is not torch.argmax or len(args) != 1 or kwargs != {"dim": -1}:
            return NotImplemented
        item, = args
        plan = item.plan
        if plan.partial is None:
            raise RuntimeError("greedy reduction requires fresh GEMV state")
        winner = plan.head.finish(plan.partial, item.scores, item.ids)
        plan.partial = None
        plan.seen.scatter_(1, winner[:, None], True)
        return winner


def _check_processors(processors, config, length):
    from transformers.generation.logits_process import (
        MinLengthLogitsProcessor, MinNewTokensLengthLogitsProcessor,
        RepetitionPenaltyLogitsProcessor,
    )

    if tuple(map(type, processors)) != (
        RepetitionPenaltyLogitsProcessor, MinLengthLogitsProcessor,
        MinNewTokensLengthLogitsProcessor,
    ):
        raise ValueError("unexpected Qwen greedy processors")
    rep, limit, extra = processors
    if (
        config.do_sample or config.num_beams != 1 or config.output_scores
        or config.max_new_tokens != config.min_new_tokens
        or limit.min_length != length + config.max_new_tokens
        or extra.min_new_tokens != config.max_new_tokens
        or extra.prompt_length_to_skip != length
        or rep.penalty != 1.05 or rep.prompt_ignore_length is not None
        or any(tuple(item.eos_token_id.tolist()) != EOS for item in (limit, extra))
    ):
        raise ValueError("expected fixed greedy generation and known Qwen EOS suppression")


class DecodePlan(DirectOps):
    """Opt-in single-request plan for the pinned Transformers generation contract."""

    def __init__(self, model, name):
        from transformers.cache_utils import DynamicCache, DynamicLayer

        self.name = name
        features = VARIANTS[name]
        self.kv = make_rope_kv() if "kv" in features else None
        self.read = "read" in features
        self.read_calls = 0
        self.split = "split" in features
        self.gqa = make_gqa(warps=1, split=self.split) if self.split or "short" in features else None
        self.cache_types = DynamicCache, DynamicLayer
        self.head = self.partial = self.seen = None
        self.generation_kwargs = {}
        variant = "lean_dispatch" if name == "lean_dispatch" else "residual"
        self.prefill = Prefill(features) if "gate9" in features else None
        super().__init__(model, variant, decode8=self._attention if self.kv or self.gqa else None,
                         prefill=self.prefill)
        if "head" in features:
            lm = model.lm_head
            if (type(lm) is not torch.nn.Linear or lm.bias is not None
                    or lm.training or lm._forward_hooks or lm._forward_pre_hooks):
                raise ValueError("expected original bias-free LM head")
            factory = make_head
            if "packed" in features:
                from .qwen_head9 import make_head as factory
            self.head = factory(lm.weight, tile=TILE, exclude=EOS, history=True)
            self.bindings.append((lm, self._project_head))
            self.modules += (lm,)
            self.generation_kwargs["custom_generate"] = self._sample

    def _attention(self, q, k, v, positions, cache, index, scale):
        if (type(cache) is not self.cache_types[0] or cache.offloading
                or not 0 <= index < len(cache.layers)
                or type(cache.layers[index]) is not self.cache_types[1]
                or not cache.layers[index].is_initialized):
            raise ValueError("requires plain dynamic KV cache with an existing prefix")
        layer = cache.layers[index]
        if self.read and layer.keys.shape[2] < 4096:
            self.kv.check_prefix(q, *positions, layer.keys, layer.values)
            if not k.is_contiguous() or not v.is_contiguous():
                raise ValueError("requires contiguous projections")
            out, layer.keys, layer.values = self.gqa._decode(
                q, layer.keys, layer.values, scale, (k, v, *positions)
            )
            self.read_calls += 1
            return out
        if self.kv:
            q, k, v = self.kv._decode(q, k, v, *positions, layer.keys, layer.values)
            layer.keys, layer.values = k, v
        else:
            q, k = self.rope._decode_7b(q, k, *positions)
            k, v = cache.update(k, v, index)
        if self.gqa and k.shape[2] <= (4096 if self.split else 128):
            return (self.gqa._decode if self.kv else self.gqa)(q, k, v, scale)
        return F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=True)

    def _project_head(self, x):
        if self.seen is None or self.partial is not None:
            raise RuntimeError("expected one LM projection per greedy selection")
        logits, self.partial = self.head._decode(x, self.seen)
        return logits

    def _sample(self, model, input_ids, logits_processor, stopping_criteria,
                generation_config, **kwargs):
        from transformers.generation.utils import GenerationMixin

        if (model is not self.model or type(model)._sample is not GenerationMixin._sample
                or input_ids.shape[0] != 1 or not self.active):
            raise ValueError("expected original single-sample generator")
        _check_processors(logits_processor, generation_config, input_ids.shape[1])
        self.seen = torch.zeros((1, 152064), dtype=torch.bool, device=input_ids.device)
        self.seen.scatter_(1, input_ids, True)

        def processed(ids, logits):
            return _Scores(self, logits_processor(ids, logits), ids)

        # Leave prefill, iteration, stopping, cache updates and raw logits up to HF.
        return GenerationMixin._sample(
            model, input_ids, processed, stopping_criteria, generation_config, **kwargs
        )

    @contextmanager
    def activate(self):
        if self.head:
            self.head._validate()
        with super().activate() as model:
            try:
                yield model
            finally:
                self.partial = self.seen = None

    @property
    def rope_kv_calls(self):
        return self.read_calls + (self.kv.calls if self.kv else 0)

    def counts8(self):
        return (self.rope_kv_calls, self.gqa.calls if self.gqa else 0,
                self.head.calls if self.head else 0, self.head.finish.calls if self.head else 0,
                self.read_calls)
