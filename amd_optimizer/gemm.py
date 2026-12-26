"""Triton inference projections for contiguous [..., K] inputs and [N, K] weights.

N is always the physical number of weight rows. With gated=True the first N/2
rows project the gate and the remaining N/2 rows project the value. The output
then has N/2 columns and there is no intermediate [M, N] allocation.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import torch


@dataclass(frozen=True)
class Config:
    """A single-row tile uses a vector reduction, larger tiles use tl.dot."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int

    def __post_init__(self):
        vector = self.block_m == 1
        for name, choices in (
            ("block_m", (1, 16, 32, 64, 128)),
            ("block_n", (1, 2, 4, 8, 16) if vector else (32, 64, 128)),
            ("block_k", (128, 256, 512, 1024) if vector else (32, 64)),
            ("num_warps", (1, 2, 4, 8)),
            ("num_stages", (1, 2, 3, 4)),
        ):
            value = getattr(self, name)
            if type(value) is not int or value not in choices:
                raise ValueError(f"unsupported {name}={value}")
        if vector and self.block_n * self.block_k > 4096:
            raise ValueError("vector tile exceeds 4096 elements")

    def key(self) -> str:
        return (
            f"m{self.block_m}_n{self.block_n}_k{self.block_k}"
            f"_w{self.num_warps}_s{self.num_stages}"
        )

    def features(self) -> tuple[float, ...]:
        return tuple(
            math.log2(v)
            for v in (self.block_m, self.block_n, self.block_k, self.num_warps, self.num_stages)
        )


def _columns(m, n, k, gated):
    if any(type(v) is not int or v < 1 for v in (m, n, k)):
        raise ValueError("M, N and K must be positive integers")
    if max(m, n, k) >= 2**31:
        raise ValueError("each projection dimension must fit a signed 32-bit index")
    if type(gated) is not bool or (gated and n % 2):
        raise ValueError("gated must be boolean and gated projections require even N")
    return n // 2 if gated else n


def candidates(m, n, k, backend, wave_size, gated=False) -> list[Config]:
    """Enumerate tiles, using the hardware wave size to target a thread count."""
    cols = _columns(m, n, k, gated)
    if backend not in ("rocm", "cuda"):
        raise ValueError("backend must be rocm or cuda")
    if type(wave_size) is not int or wave_size not in ((32, 64) if backend == "rocm" else (32,)):
        raise ValueError(f"unsupported wave_size for {backend}: {wave_size}")
    options = []
    if m <= 4:
        for bn, bk, threads in (
            (1, 512, 64),
            (2, 256, 64),
            (2, 1024, 128),
            (4, 256, 128),
            (4, 512, 128),
            (8, 128, 128),
            (8, 512, 256),
            (16, 256, 256),
        ):
            if bk <= max(256, 1 << (k - 1).bit_length()):
                options.append(Config(1, bn, bk, threads // wave_size, 1))
    # The dot path reuses each loaded weight across multiple input rows.
    # Include it for short batches as well, to measure the crossover.
    if m > 1:
        for bm, bn, bk, threads in (
            (16, 32, 32, 64),
            (16, 64, 32, 64),
            (16, 64, 64, 128),
            (16, 128, 32, 128),
            (32, 64, 32, 128),
            (32, 128, 32, 128),
            (64, 32, 64, 128),
            (64, 64, 32, 128),
            (64, 64, 64, 256),
            (64, 128, 32, 256),
            (128, 64, 32, 256),
            (128, 128, 32, 256),
        ):
            if bm > max(32, 2 * m) or bn > max(64, 2 * cols) or (bm == 16 and m >= 64):
                continue
            # Keep staged A, B and optional second B within a 48 KiB tile budget.
            tile_bytes = 2 * bk * (bm + bn * (2 if gated else 1))
            stages = min(2 if backend == "rocm" else 3, 49152 // tile_bytes)
            options.append(Config(bm, bn, bk, threads // wave_size, stages))
    return options


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def projection(
        X,
        WEIGHT,
        OUTPUT,
        M: tl.constexpr,
        COLS: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GATED: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tiles_n = tl.cdiv(COLS, BN)
        # Nearby programs reuse weight tiles across a group of up to 8 row tiles.
        group_start = pid // (8 * tiles_n) * 8
        group_rows = tl.minimum(8, tl.cdiv(M, BM) - group_start)
        row = group_start + (pid % (8 * tiles_n)) % group_rows
        col = (pid % (8 * tiles_n)) // group_rows
        ns = col * BN + tl.arange(0, BN)
        w_base = WEIGHT + ns.to(tl.int64)[:, None] * K
        if BM == 1:
            # Accumulate disjoint stripes of K, then reduce each output only once.
            g = tl.zeros((BN, BK), tl.float32)
            u = tl.zeros((BN, BK), tl.float32)
            for i in range(0, tl.cdiv(K, BK)):
                ks = i * BK + tl.arange(0, BK)
                mask = (ns[:, None] < COLS) & (ks[None, :] < K)
                xv = tl.load(X + row.to(tl.int64) * K + ks, mask=ks < K, other=0.0)
                wg = tl.load(w_base + ks[None, :], mask=mask, other=0.0)
                g += xv[None, :].to(tl.float32) * wg.to(tl.float32)
                if GATED:
                    wu = tl.load(w_base + COLS * K + ks[None, :], mask=mask, other=0.0)
                    u += xv[None, :].to(tl.float32) * wu.to(tl.float32)
            gate = tl.sum(g, axis=1).to(X.dtype.element_ty)
            up = tl.sum(u, axis=1).to(X.dtype.element_ty)
            out_ptr = OUTPUT + row.to(tl.int64) * COLS + ns
            out_mask = ns < COLS
        else:
            ms = row * BM + tl.arange(0, BM)
            x_base = X + ms.to(tl.int64)[:, None] * K
            acc_g = tl.zeros((BM, BN), tl.float32)
            acc_u = tl.zeros((BM, BN), tl.float32)
            for i in range(0, tl.cdiv(K, BK)):
                ks = i * BK + tl.arange(0, BK)
                x_mask = (ms[:, None] < M) & (ks[None, :] < K)
                w_mask = (ns[:, None] < COLS) & (ks[None, :] < K)
                a = tl.load(x_base + ks[None, :], mask=x_mask, other=0.0)
                b = tl.load(w_base + ks[None, :], mask=w_mask, other=0.0)
                acc_g = tl.dot(a, tl.trans(b), acc_g)
                if GATED:
                    c = tl.load(w_base + COLS * K + ks[None, :], mask=w_mask, other=0.0)
                    acc_u = tl.dot(a, tl.trans(c), acc_u)
            gate = acc_g.to(X.dtype.element_ty)
            up = acc_u.to(X.dtype.element_ty)
            out_ptr = OUTPUT + ms.to(tl.int64)[:, None] * COLS + ns[None, :]
            out_mask = (ms[:, None] < M) & (ns[None, :] < COLS)
        if GATED:
            # Match eager rounding at the linear and SiLU output boundaries.
            f = gate.to(tl.float32)
            silu = (f * tl.sigmoid(f)).to(X.dtype.element_ty)
            tl.store(out_ptr, silu.to(tl.float32) * up.to(tl.float32), mask=out_mask)
        else:
            tl.store(out_ptr, gate, mask=out_mask)

    return projection


def _launch(m, n, k, cfg, gated):
    cols = _columns(m, n, k, gated)
    if not isinstance(cfg, Config):
        raise TypeError("config must be a gemm.Config")
    tiles_n = (cols + cfg.block_n - 1) // cfg.block_n
    programs = ((m + cfg.block_m - 1) // cfg.block_m) * tiles_n
    if max(programs, 8 * tiles_n) >= 2**31:
        raise ValueError("projection grid exceeds the signed 32-bit program index range")
    meta = dict(M=m, COLS=cols, K=k, BM=cfg.block_m, BN=cfg.block_n, BK=cfg.block_k, GATED=gated)
    options = dict(num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    return meta, options, (programs,)


def linear(x, weight, config, *, gated=False):
    """Compute a bias-free projection, optionally fusing SiLU(gate) * up."""
    if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError("expected input [..., K] and weight [N, K]")
    n, k = weight.shape
    m = math.prod(x.shape[:-1])
    meta, options, grid = _launch(max(1, m), n, k, config, gated)
    if x.dtype not in (torch.float16, torch.bfloat16) or x.dtype != weight.dtype:
        raise TypeError("expected matching FP16 or BF16 tensors")
    if any(not t.is_contiguous() or t.is_neg() for t in (x, weight)):
        raise ValueError("inputs must be contiguous with no lazy negation")
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise RuntimeError("linear supports inference only, use torch.inference_mode()")
    if not x.is_cuda or x.device != weight.device:
        raise ValueError("inputs must reside on the same CUDA or ROCm GPU")
    cols = meta["COLS"]
    output = x.new_empty((*x.shape[:-1], cols))
    if m:
        with torch.cuda.device(x.device):
            _kernel()[grid](x, weight, output, **meta, **options)
    return output


def offline_compile(target, dtype, m, n, k, config, gated=False):
    """Generate a Triton target binary with the same launch constants as linear."""
    if dtype not in ("fp16", "bf16"):
        raise ValueError("dtype must be fp16 or bf16")
    meta, options, _ = _launch(m, n, k, config, gated)
    import triton
    from triton.compiler import ASTSource

    signature = dict.fromkeys(("X", "WEIGHT", "OUTPUT"), "*" + dtype)
    signature.update(dict.fromkeys(meta, "constexpr"))
    source = ASTSource(_kernel(), signature=signature, constexprs=meta)
    return triton.compile(source, target=target, options=options)
