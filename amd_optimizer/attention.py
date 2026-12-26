"""Inference-only grouped-query attention and Qwen-style rotary embeddings."""

import math
from dataclasses import dataclass
from functools import lru_cache

import torch

_HEAD_DIMS = (16, 32, 64, 128)
_MAX_LENGTH = 2**31 - 128
_HEAD_TILE = 8


@dataclass(frozen=True)
class Config:
    block_q: int
    block_k: int
    num_warps: int

    def __post_init__(self):
        for name, options in (
            ("block_q", (1, 16, 32, 64)),
            ("block_k", (16, 32, 64)),
            ("num_warps", (1, 2, 4)),
        ):
            value = getattr(self, name)
            if type(value) is not int or value not in options:
                raise ValueError(f"{name} must be one of {options}")

    def key(self):
        return f"q{self.block_q}_k{self.block_k}_w{self.num_warps}"

    def features(self):
        return tuple(math.log2(x) for x in (self.block_q, self.block_k, self.num_warps))


def _dimensions(q_len, kv_len, head_dim):
    if type(q_len) is not int or type(kv_len) is not int or not 1 <= q_len <= kv_len <= _MAX_LENGTH:
        raise ValueError(f"expected 1 <= q_len <= kv_len <= {_MAX_LENGTH}")
    if type(head_dim) is not int or head_dim not in _HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {_HEAD_DIMS}")


def candidates(q_len, kv_len, head_dim, backend, wave_size):
    """A single-query reduction for decode and matrix tiles for prefill."""
    _dimensions(q_len, kv_len, head_dim)
    if backend not in ("rocm", "cuda") or type(wave_size) is not int:
        raise ValueError("expected a rocm or cuda backend and integer wave size")
    if wave_size not in ((32, 64) if backend == "rocm" else (32,)):
        raise ValueError(f"unsupported wave_size for {backend}: {wave_size}")
    if q_len == 1:
        warps = (1, 2) if wave_size == 64 else (2, 4)
        return [Config(1, bk, w) for bk in (16, 32, 64) for w in warps]
    # Keep large reductions and dot products within modest tile budgets.
    options = []
    for bq, bk in ((16, 16), (16, 32), (32, 16), (32, 32), (32, 64), (64, 32), (64, 64)):
        if bq == 64 and q_len <= 32:
            continue
        if head_dim == 128 and bq + bk > 96:
            continue
        warps = 2 if bq * max(head_dim, bk) <= 32 * wave_size else 4
        options.append(Config(bq, bk, warps))
    return options


def _validate_qk(q, k):
    if q.ndim != 4 or k.ndim != 4 or not q.numel() or not k.numel():
        raise ValueError("expected nonempty Q and K shaped [batch, heads, sequence, head_dim]")
    if q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3]:
        raise ValueError("Q and K must have matching batch size and head_dim")
    _dimensions(q.shape[2], k.shape[2], q.shape[3])
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype:
        raise TypeError("Q and K must share FP16 or BF16 dtype")


def _validate_attention(q, k, v):
    _validate_qk(q, k)
    if k.shape != v.shape or q.shape[1] % k.shape[1]:
        raise ValueError("expected identical K/V shapes and Hq divisible by Hkv")
    if v.dtype != k.dtype:
        raise TypeError("V must have the same dtype as K")


def _validate_rope(q, k, cos, sin):
    _validate_qk(q, k)
    if q.shape[2] != k.shape[2]:
        raise ValueError("rotate Q and the new K tokens together before appending to the cache")
    if (
        cos.ndim != 3
        or cos.shape != sin.shape
        or cos.shape[0] not in (1, q.shape[0])
        or cos.shape[1:] != q.shape[2:]
    ):
        raise ValueError("expected cos and sin shaped [1 or batch, sequence, head_dim]")
    if cos.dtype != sin.dtype or cos.dtype not in (q.dtype, torch.float32):
        raise TypeError("cos and sin must share FP32 or the input dtype")


def _require_gpu(*tensors):
    if any(t.layout != torch.strided or t.is_neg() for t in tensors):
        raise ValueError("expected strided tensors with no lazy negation")
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise RuntimeError("attention supports inference only, use torch.inference_mode()")
    if not tensors[0].is_cuda or any(t.device != tensors[0].device for t in tensors):
        raise ValueError("expected all tensors on the same CUDA or ROCm GPU")


def reference(q, k, v):
    """Small-input oracle. Materializes scores and the lower-right triangular mask."""
    _validate_attention(q, k, v)
    group = q.shape[1] // k.shape[1]
    q_len, dim = q.shape[2:]
    kv_len = k.shape[2]
    k = k.repeat_interleave(group, dim=1).float()
    v = v.repeat_interleave(group, dim=1).float()
    scores = (q.float() @ k.transpose(-1, -2)) / math.sqrt(dim)
    visible = torch.ones(q_len, kv_len, dtype=torch.bool, device=q.device).tril(kv_len - q_len)
    probs = torch.softmax(scores.masked_fill(~visible, -torch.inf), dim=-1)
    return (probs @ v).to(q.dtype)


def rope_reference(q, k, cos, sin):
    """Qwen rotate_half with [first half, second half] pairs."""
    _validate_rope(q, k, cos, sin)

    def rotate(x):
        first, second = x.chunk(2, dim=-1)
        turned = torch.cat((-second, first), dim=-1)
        return (x * cos[:, None] + turned * sin[:, None]).to(x.dtype)

    return rotate(q), rotate(k)


@lru_cache(maxsize=1)
def _kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _causal(
        Q,
        K,
        V,
        OUT,
        q_len,
        kv_len,
        heads,
        group,
        qb,
        qh,
        qs,
        qd,
        kb,
        kh,
        ks,
        kd,
        vb,
        vh,
        vs,
        vd,
        DIM: tl.constexpr,
        BQ: tl.constexpr,
        BK: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        tiles = tl.cdiv(q_len, BQ)
        pid = tl.program_id(0)
        bh = (pid // tiles).to(tl.int64)
        batch = bh // heads
        head = bh % heads
        kv_head = head // group
        base = (pid % tiles) * BQ
        rows = base + tl.arange(0, BQ)
        ri = rows.to(tl.int64)[:, None]
        d = tl.arange(0, DIM).to(tl.int64)[None, :]
        q = tl.load(
            Q + batch * qb + head * qh + ri * qs + d * qd,
            mask=rows[:, None] < q_len,
            other=0.0,
        )
        k_base = K + batch * kb + kv_head * kh
        v_base = V + batch * vb + kv_head * vh
        running_max = tl.full((BQ,), -float("inf"), tl.float32)
        mass = tl.zeros((BQ,), tl.float32)
        value = tl.zeros((BQ, DIM), tl.float32)
        # Row i can see all cached keys and new keys 0 through i.
        prefix = kv_len - q_len
        end = tl.minimum(kv_len, prefix + base + BQ)
        for start in range(0, end, BK):
            cols = start + tl.arange(0, BK)
            ci = cols.to(tl.int64)[:, None]
            inside = cols < kv_len
            k = tl.load(k_base + ci * ks + d * kd, mask=inside[:, None], other=0.0)
            v = tl.load(v_base + ci * vs + d * vd, mask=inside[:, None], other=0.0)
            if BQ == 1:
                dot = tl.sum(q.to(tl.float32) * k.to(tl.float32), axis=1)[None, :]
            else:
                dot = tl.dot(q, tl.trans(k))
            allowed = inside[None, :] & (cols[None, :] <= prefix + rows[:, None])
            scores = tl.where(allowed, dot * SCALE, -float("inf"))
            next_max = tl.maximum(running_max, tl.max(scores, axis=1))
            correction = tl.exp(running_max - next_max)
            weights = tl.exp(scores - next_max[:, None])
            mass = correction * mass + tl.sum(weights, axis=1)
            if BQ == 1:
                update = tl.sum(tl.trans(weights) * v.to(tl.float32), axis=0)[None, :]
            else:
                update = tl.dot(weights.to(v.dtype), v)
            value = value * correction[:, None] + update
            running_max = next_max
        tl.store(
            OUT + (bh * q_len + ri) * DIM + d,
            value / mass[:, None],
            mask=rows[:, None] < q_len,
        )

    @triton.jit
    def _rope(
        Q,
        K,
        COS,
        SIN,
        Q_OUT,
        K_OUT,
        seq,
        hq,
        hk,
        tiles,
        qb,
        qh,
        qs,
        qd,
        kb,
        kh,
        ks,
        kd,
        cb,
        cs,
        cd,
        sb,
        ss,
        sd,
        DIM: tl.constexpr,
        BH: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        batch = (pid // tiles) // seq
        pos = (pid // tiles) % seq
        head = ((pid % tiles) * BH + tl.arange(0, BH))[:, None]
        col = tl.arange(0, DIM // 2).to(tl.int64)[None, :]
        cp = COS + batch * cb + pos * cs + col * cd
        sp = SIN + batch * sb + pos * ss + col * sd
        ca = tl.load(cp)
        cbeta = tl.load(cp + (DIM // 2) * cd)
        sa = tl.load(sp)
        sbeta = tl.load(sp + (DIM // 2) * sd)
        for index in tl.static_range(2):
            if index == 0:
                x = Q + batch * qb + head * qh + pos * qs + col * qd
                second = Q + batch * qb + head * qh + pos * qs + (col + DIM // 2) * qd
                dst = Q_OUT + ((batch * hq + head) * seq + pos) * DIM + col
                valid = head < hq
            else:
                x = K + batch * kb + head * kh + pos * ks + col * kd
                second = K + batch * kb + head * kh + pos * ks + (col + DIM // 2) * kd
                dst = K_OUT + ((batch * hk + head) * seq + pos) * DIM + col
                valid = head < hk
            left = tl.load(x, mask=valid, other=0.0).to(tl.float32)
            right = tl.load(second, mask=valid, other=0.0).to(tl.float32)
            # Eager low-precision RoPE rounds each product before combining them.
            first_out = (left * ca).to(ca.dtype) - (right * sa).to(sa.dtype)
            second_out = (right * cbeta).to(cbeta.dtype) + (left * sbeta).to(sbeta.dtype)
            tl.store(dst, first_out, mask=valid)
            tl.store(dst + DIM // 2, second_out, mask=valid)

    return _causal, _rope


def _attention_constants(head_dim, config):
    if not isinstance(config, Config):
        raise TypeError("expected attention.Config")
    return dict(DIM=head_dim, BQ=config.block_q, BK=config.block_k, SCALE=head_dim**-0.5)


def _grid(size):
    if size >= 2**31:
        raise ValueError("launch exceeds the maximum 1D grid size")
    return (size,)


def causal(q, k, v, config):
    """Return contiguous [B, Hq, Q, D] output with bottom-right causal masking."""
    _validate_attention(q, k, v)
    batch, heads, q_len, dim = q.shape
    constants = _attention_constants(dim, config)
    _require_gpu(q, k, v)
    grid = _grid(batch * heads * ((q_len + config.block_q - 1) // config.block_q))
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    with torch.cuda.device(q.device):
        _kernels()[0][grid](
            q,
            k,
            v,
            out,
            q_len,
            k.shape[2],
            heads,
            heads // k.shape[1],
            *q.stride(),
            *k.stride(),
            *v.stride(),
            **constants,
            num_warps=config.num_warps,
            num_stages=1,
        )
    return out


def rope(q, k, cos, sin):
    """Rotate Q and new K, leaving previously rotated KV cache entries untouched."""
    _validate_rope(q, k, cos, sin)
    _require_gpu(q, k, cos, sin)
    batch, hq, seq, dim = q.shape
    hk = k.shape[1]
    tiles = (max(hq, hk) + _HEAD_TILE - 1) // _HEAD_TILE
    grid = _grid(batch * seq * tiles)
    cos = cos.expand(batch, -1, -1)
    sin = sin.expand(batch, -1, -1)
    qo = torch.empty_like(q, memory_format=torch.contiguous_format)
    ko = torch.empty_like(k, memory_format=torch.contiguous_format)
    with torch.cuda.device(q.device):
        _kernels()[1][grid](
            q,
            k,
            cos,
            sin,
            qo,
            ko,
            seq,
            hq,
            hk,
            tiles,
            *q.stride(),
            *k.stride(),
            *cos.stride(),
            *sin.stride(),
            DIM=dim,
            BH=_HEAD_TILE,
            num_warps=1,
            num_stages=1,
        )
    return qo, ko


def _compile(target, dtype, kernel, pointers, constants, warps):
    import triton
    from triton.compiler import ASTSource

    if dtype not in ("fp16", "bf16"):
        raise ValueError("expected fp16 or bf16")
    signature = {
        name: "constexpr" if name in constants else "*" + dtype if name in pointers else "i32"
        for name in kernel.arg_names
    }
    source = ASTSource(kernel, signature=signature, constexprs=constants)
    return triton.compile(source, target=target, options={"num_warps": warps, "num_stages": 1})


def offline_compile(target, dtype, q_len, kv_len, head_dim, config):
    """Compile the dynamic-length attention kernel without launching it."""
    _dimensions(q_len, kv_len, head_dim)
    constants = _attention_constants(head_dim, config)
    return _compile(
        target, dtype, _kernels()[0], ("Q", "K", "V", "OUT"), constants, config.num_warps
    )


def offline_rope(target, dtype, head_dim):
    """Compile RoPE with cos/sin in the input dtype, with dynamic sequence and head counts."""
    _dimensions(1, 1, head_dim)
    pointers = ("Q", "K", "COS", "SIN", "Q_OUT", "K_OUT")
    return _compile(target, dtype, _kernels()[1], pointers, dict(DIM=head_dim, BH=_HEAD_TILE), 1)
