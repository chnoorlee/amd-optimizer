"""Temporarily replace only rotary embedding and/or RMSNorm on a Qwen2 instance."""

from contextlib import contextmanager
from functools import lru_cache

import torch

from .qwen_norm import make_norm

VARIANTS = ("rope", "norm", "hybrid", "both", "exact_mean")
_OPTIONS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _rotate(Q, K, C, S, QO, KO, HQ: tl.constexpr, HK: tl.constexpr):
        # Q and K are the transposed views of contiguous [1, tokens, heads, 128].
        pid = tl.program_id(0)
        pos = pid // (HQ + HK)
        head = pid % (HQ + HK)
        i = tl.arange(0, 128)
        if head < HQ:
            src = Q + (pos * HQ + head) * 128
            dst = QO + (pos * HQ + head) * 128
        else:
            src = K + (pos * HK + head - HQ) * 128
            dst = KO + (pos * HK + head - HQ) * 128
        x = tl.load(src + i).to(tl.float32)
        y = tl.load(src + (i ^ 64)).to(tl.float32)
        cos = tl.load(C + pos * 128 + i)
        sin = tl.load(S + pos * 128 + i)
        # Preserve both eager roundings before the final low precision addition.
        a = (x * cos.to(tl.float32)).to(cos.dtype)
        b = (tl.where(i < 64, -y, y) * sin.to(tl.float32)).to(sin.dtype)
        tl.store(dst + i, a + b)

    return _rotate


def offline_rope(target, dtype, hq, hk):
    import triton
    from triton.compiler import ASTSource

    if dtype not in ("fp16", "bf16") or not 0 < hk <= hq <= 128:
        raise ValueError("unsupported precision or head count")
    signature = dict.fromkeys(("Q", "K", "C", "S", "QO", "KO"), "*" + dtype)
    signature.update(HQ="constexpr", HK="constexpr")
    source = ASTSource(_kernel(), signature=signature, constexprs=dict(HQ=hq, HK=hk))
    return triton.compile(source, target=target, options=_OPTIONS)


class QwenRope(torch.nn.Module):
    """Joint query/key rotation for batch-one Qwen2.5 projections."""

    def __init__(self):
        super().__init__()
        self.runners = {}
        self.calls = 0
        self.eval()

    def forward(self, q, k, cos, sin, unsqueeze_dim=1):
        if torch.is_grad_enabled() or self.training:
            raise RuntimeError("inference only")
        batch, hq, length, width = q.shape
        hk = k.shape[1]
        if (
            batch != 1
            or width != 128
            or unsqueeze_dim != 1
            or not 0 < hk <= hq <= 128
            or not 0 < length <= 131072
            or k.shape != (1, hk, length, width)
            or cos.shape != (1, length, width)
            or sin.shape != cos.shape
            or not q.transpose(1, 2).is_contiguous()
            or not k.transpose(1, 2).is_contiguous()
            or not cos.is_contiguous()
            or not sin.is_contiguous()
            or q.dtype not in (torch.float16, torch.bfloat16)
            or not q.is_cuda
            or q.device.index != torch.cuda.current_device()
            or any(
                t.dtype != q.dtype or t.device != q.device or t.is_neg() for t in (q, k, cos, sin)
            )
        ):
            raise ValueError("requires standard batch-one Qwen2.5 Q/K and trig tables")
        qo, ko = torch.empty_like(q), torch.empty_like(k)
        args = (q, k, cos, sin, qo, ko, hq, hk)
        key = (q.device, q.dtype, length, hq, hk)
        aligned = not ((q.data_ptr() | k.data_ptr() | cos.data_ptr() | sin.data_ptr()) & 15)
        runner = self.runners.get(key) if aligned else None
        if runner is None:
            import triton

            grid = (length * (hq + hk), 1, 1)
            compiled = _kernel()[grid](*args, **_OPTIONS)
            if triton.__version__.startswith("3.4.") and aligned and len(self.runners) < 32:
                self.runners[key] = compiled[grid]
        else:
            runner(*args)
        self.calls += 1
        return qo, ko

    def _decode_7b(self, q, k, cos, sin):
        # q and k are views of freshly allocated standard linear projections
        # in DirectOps. Keep checks on the externally supplied trig tables.
        run = self.runners.get((q.device, q.dtype, 1, 28, 4))
        if (
            run is None
            or q.shape != (1, 28, 1, 128)
            or k.shape != (1, 4, 1, 128)
            or k.dtype != q.dtype
            or k.device != q.device
            or not q.is_contiguous()
            or not k.is_contiguous()
            or q.is_neg()
            or k.is_neg()
            or cos.shape != (1, 1, 128)
            or sin.shape != (1, 1, 128)
            or cos.dtype != q.dtype
            or sin.dtype != q.dtype
            or cos.device != q.device
            or sin.device != q.device
            or not cos.is_contiguous()
            or not sin.is_contiguous()
            or cos.is_neg()
            or sin.is_neg()
            or (q.data_ptr() | k.data_ptr() | cos.data_ptr() | sin.data_ptr()) & 15
        ):
            return self.forward(q, k, cos, sin)
        qo, ko = torch.empty_like(q), torch.empty_like(k)
        run(q, k, cos, sin, qo, ko, 28, 4)
        self.calls += 1
        return qo, ko


class QwenOps:
    """Model-local patches for a single inference caller. No process-wide monkey patch."""

    def __init__(self, model, variant):
        if variant not in VARIANTS or model.training or model.config.model_type != "qwen2":
            raise ValueError("expected an eval Qwen2 model and known variant")
        self.model = model
        self.variant = variant
        self.rope = QwenRope() if variant in ("rope", "both", "exact_mean") else None
        self.slots = []
        self.norms = []
        self.active = False
        for layer in model.model.layers:
            if self.rope is not None:
                funcs = getattr(layer.self_attn, "_kernel_funcs", {})
                names = [n for n in funcs if n in ("apply_rotary_pos_emb", "rotary_pos_emb")]
                if len(names) != 1:
                    raise RuntimeError(
                        f"Qwen2 per-layer RoPE hook unavailable: {list(funcs)}. "
                        "Use the tested transformers and kernels versions."
                    )
                self.slots.append((funcs, names[0], funcs[names[0]]))
            if variant != "rope":
                for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                    self._bind(norm)
        if variant != "rope":
            self._bind(model.model.norm)

    def _bind(self, norm):
        if "forward" in vars(norm) or norm._forward_hooks or norm._forward_pre_hooks:
            raise ValueError("requires unmodified Qwen2 norms")
        fn = make_norm(norm, native_mean=self.variant in ("hybrid", "exact_mean"))
        self.norms.append((norm, fn))

    def restored(self):
        return (
            not self.active
            and all(s[k] is original for s, k, original in self.slots)
            and all("forward" not in vars(norm) for norm, _ in self.norms)
        )

    @contextmanager
    def activate(self):
        if self.model.training or torch.is_grad_enabled() or not self.restored():
            raise RuntimeError("requires unmodified, eval-mode, single-caller inference")
        self.active = True
        try:
            for slots, key, _ in self.slots:
                slots[key] = self.rope
            for norm, fn in self.norms:
                norm.forward = fn
            yield self.model
        finally:
            for slots, key, original in self.slots:
                slots[key] = original
            for norm, _ in self.norms:
                vars(norm).pop("forward", None)
            self.active = False
