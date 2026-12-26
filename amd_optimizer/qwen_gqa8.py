"""Experimental BF16 Qwen2.5-7B single-query attention.

Each program reads one strided KV head for all seven associated queries.
This is a candidate for bitwise comparison against the active SDPA backend.
Do not enable it in the exact decode path without that verification.
"""

import math
from functools import lru_cache

import torch


_SPLIT_OPTIONS = dict(num_warps=4, num_stages=1, enable_fp_fusion=False)
_MERGE_GRID = (28, 1, 1)


@lru_cache(maxsize=1)
def _kernel():
    global tl, libdevice
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _half(x, width: tl.constexpr):
        return tl.split(tl.permute(tl.reshape(x, 16, 2, width // 2), 0, 2, 1))

    @triton.jit
    def _mass32(p, partial, scale):
        # Each of four lanes accumulates two adjacent columns per MMA,
        # visiting columns 8*i + 2*lane and 8*i + 2*lane + 1 in order.
        a, b = _half(p, 32)
        a0, a1 = _half(a, 16)
        b0, b1 = _half(b, 16)
        s0, s1 = tl.split(tl.reshape(a0, 16, 4, 2))
        s2, s3 = tl.split(tl.reshape(a1, 16, 4, 2))
        s4, s5 = tl.split(tl.reshape(b0, 16, 4, 2))
        s6, s7 = tl.split(tl.reshape(b1, 16, 4, 2))
        # Only the first addition rounds together with the preceding
        # rescale. The score calculation above the reduction stays unfused.
        return tl.fma(partial, scale, s0) + s1 + s2 + s3 + s4 + s5 + s6 + s7

    @triton.jit
    def _gqa(Q, K, V, OUT, S, SCALE, QH, QD, KH, KS, KD, VH, VS, VD,
             K1, V1, C, R, YK, YV, BLOCK: tl.constexpr, CUDA: tl.constexpr, EXTEND: tl.constexpr):
        group = tl.program_id(0)
        h = tl.arange(0, 16)
        d = tl.arange(0, 128)
        head = group * 7 + h
        q = tl.load(Q + head[:, None] * QH + d[None, :] * QD,
                    mask=h[:, None] < 7, other=0.0)
        if EXTEND:
            cos = tl.load(C + d).to(tl.float32)
            sin = tl.load(R + d).to(tl.float32)
            twin = tl.load(Q + head[:, None] * QH + (d[None, :] ^ 64) * QD,
                           mask=h[:, None] < 7, other=0.0).to(tl.float32)
            a = (q.to(tl.float32) * cos[None, :]).to(tl.bfloat16)
            b = (tl.where(d[None, :] < 64, -twin, twin) * sin[None, :]).to(tl.bfloat16)
            q = (a + b).to(tl.bfloat16)
            raw = tl.load(K1 + group * 128 + d).to(tl.float32)
            pair = tl.load(K1 + group * 128 + (d ^ 64)).to(tl.float32)
            newk = ((raw * cos).to(tl.bfloat16)
                    + (tl.where(d < 64, -pair, pair) * sin).to(tl.bfloat16)).to(tl.bfloat16)
            newv = tl.load(V1 + group * 128 + d)
            prefix = S - 1
        else:
            prefix = S
        scale2 = SCALE * 1.4426950408889634
        high = tl.full((16,), -float("inf"), tl.float32)
        if CUDA:
            mass = tl.full((16, 4), 0.0, tl.float32)
        else:
            mass = tl.full((16,), 0.0, tl.float32)
        acc = tl.full((16, 128), 0.0, tl.float32)
        # A split program covers one 128-token range. Its output is an FP32
        # row plus a single log normalizer, padded to preserve vector alignment.
        if BLOCK == 128:
            start = tl.program_id(1) * BLOCK
            blocks = 1
        else:
            start = 0
            blocks = tl.cdiv(S, BLOCK)
        for step in range(blocks):
            t = start + (blocks - step - 1) * BLOCK + tl.arange(0, BLOCK)
            k = tl.load(K + group * KH + t[:, None] * KS + d[None, :] * KD,
                        mask=t[:, None] < prefix, other=0.0)
            v = tl.load(V + group * VH + t[:, None] * VS + d[None, :] * VD,
                        mask=t[:, None] < prefix, other=0.0)
            if EXTEND:
                # Each (group, token) has exactly one writer. Attention consumes
                # the same registers, never another program's in-flight stores.
                k = tl.where(t[:, None] == S - 1, newk[None, :], k)
                v = tl.where(t[:, None] == S - 1, newv[None, :], v)
                dest = (group * S + t[:, None]) * 128 + d[None, :]
                tl.store(YK + dest, k, mask=t[:, None] < S)
                tl.store(YV + dest, v, mask=t[:, None] < S)
            scores = tl.dot(q, tl.trans(k))
            scores = tl.where(t[None, :] < S, scores, -float("inf"))
            new_high = tl.maximum(high, tl.max(scores, 1))
            old_scale = tl.exp2((high - new_high) * scale2)
            p = tl.exp2(scores * scale2 - new_high[:, None] * scale2)
            rescale = tl.broadcast_to(old_scale[:, None], (16, 4))
            unit = tl.full((16, 4), 1.0, tl.float32)
            # RDNA WMMA cannot encode the four-lane CUDA fragment layout.
            # The HIP path needs independent bitwise testing on its backend.
            if not CUDA:
                mass = mass * old_scale + tl.sum(p, 1)
            elif BLOCK == 32:
                mass = _mass32(p, mass, rescale)
            elif BLOCK == 64:
                p0, p1 = _half(p, 64)
                mass = _mass32(p1, _mass32(p0, mass, rescale), unit)
            else:
                left, right = _half(p, 128)
                p0, p1 = _half(left, 64)
                p2, p3 = _half(right, 64)
                mass = _mass32(p1, _mass32(p0, mass, rescale), unit)
                mass = _mass32(p3, _mass32(p2, mass, unit), unit)
            acc = tl.dot(p.to(tl.bfloat16), v, acc * old_scale[:, None])
            high = new_high
        if CUDA:
            even, odd = tl.split(tl.reshape(mass, 16, 2, 2))
            a, b = tl.split(even)
            c, e = tl.split(odd)
            total = (a + b) + (c + e)
        else:
            total = mass
        inv = tl.div_rn(tl.full((16,), 1.0, tl.float32), total)
        if BLOCK == 128:
            idx = (tl.program_id(1) * 28 + head) * 132
            # CUDA Flash uses __logf for local LSE, then logf when merging.
            if CUDA:
                log_mass = libdevice.fast_logf(total)
            else:
                log_mass = tl.log(total)
            lse = tl.fma(high, tl.full((16,), SCALE, tl.float32), log_mass)
            tl.store(OUT + idx + 128, lse, mask=h < 7)
        else:
            idx = head * 128
        tl.store(OUT + idx[:, None] + d[None, :], acc * inv[:, None], mask=h[:, None] < 7)

    return _gqa


@lru_cache(maxsize=1)
def _merge_kernel():
    global tl, libdevice
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _merge(PARTIAL, OUT, N):
        head = tl.program_id(0)
        cols = tl.arange(0, 128)
        splits = tl.arange(0, 32)
        row = PARTIAL + head * 132
        lse = tl.load(row + splits * (28 * 132) + 128,
                      mask=splits < N, other=-float("inf"))
        peak = tl.max(lse, 0)
        mass = tl.sum(libdevice.exp(lse - peak), 0)
        normalizer = libdevice.log(mass) + peak
        acc = tl.full((128,), 0.0, tl.float32)
        for s in range(N):
            ptr = row + s * (28 * 132)
            value = tl.load(ptr + cols)
            weight = libdevice.exp(tl.load(ptr + 128) - normalizer)
            acc = acc + weight * value
        tl.store(OUT + head * 128 + cols, acc)

    return _merge


def _config(block, warps):
    if type(block) is not int or block not in (32, 64):
        raise ValueError("GQA tile must be 32 or 64")
    if type(warps) is not int or warps not in (1, 2, 4):
        raise ValueError("GQA requires 1, 2 or 4 warps")
    return dict(BLOCK=block), dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)


def make_gqa(*, block=32, warps=1, split=True):
    """Build an unmasked, inference-only GQA launcher for one decode token."""
    _, options = _config(block, warps)
    if type(split) is not bool:
        raise ValueError("split must be boolean")
    launches = {}
    merges = {}
    cuda = torch.version.hip is None

    def decode(query, key, value, scale, update=None):
        # The private model binding guarantees the public tensor contract.
        # A split reduction can consume at most 32 partial rows.
        extend = update is not None
        length = key.shape[2] + int(extend)
        if not 1 <= length <= 4096:
            raise ValueError("GQA requires 1 to 4096 valid keys")
        n = (length + 127) // 128 if split else 1
        out = query.new_empty((1, 28, 1, 128))
        buf = query.new_empty((n, 28, 132), dtype=torch.float32) if n > 1 else out
        qp, kp, vp, bp = query.data_ptr(), key.data_ptr(), value.data_ptr(), buf.data_ptr()
        _, qh, _, qd = query.stride()
        _, kh, ks, kd = key.stride()
        _, vh, vs, vd = value.stride()
        # Cache only the common specialization: 16-byte GPU pointers, all
        # outer strides divisible by 16, and unit inner strides. Triton 3.4
        # also specializes integer arguments on equality to 1 and alignment.
        aligned = qd == kd == vd == 1 and not ((qp | kp | vp | bp | qh | kh | ks | vh | vs) & 15)
        if extend:
            # The binding checked prefix layouts and trig tables. New K/V are
            # the original contiguous projections, with one vector per group.
            shape = (1, 4, length, 128)
            yk, yv = query.new_empty(shape), query.new_empty(shape)
            extra = (*update, yk, yv)
            ptrs = tuple(x.data_ptr() for x in extra)
            aligned = aligned and all(p % 16 == 0 for p in ptrs)
        else:
            extra, ptrs = (query,) * 6, (qp,) * 6
        device = query.get_device()
        key_id = (device, extend, n, length == 1, length % 16 == 0)
        tile = 128 if n > 1 else block
        run = launches.get(key_id) if aligned else None
        if run is None:
            import triton

            flags = _SPLIT_OPTIONS if n > 1 else options
            grid = (4, n, 1)
            compiled = _kernel()[grid](
                query, key, value, buf, length, float(scale), qh, qd,
                kh, ks, kd, vh, vs, vd, *extra, tile, cuda, extend, **flags
            )
            if aligned and triton.__version__.startswith("3.4."):
                launches[key_id] = compiled[grid]
        else:
            run(qp, kp, vp, bp, length, float(scale), qh, qd, kh, ks, kd, vh, vs, vd,
                *ptrs, tile, cuda, extend)
        if n > 1:
            merge = merges.get((device, n))
            if merge is None:
                import triton

                compiled = _merge_kernel()[_MERGE_GRID](buf, out, n, num_warps=1, num_stages=1)
                if triton.__version__.startswith("3.4."):
                    merges[device, n] = compiled[_MERGE_GRID]
            else:
                merge(bp, out.data_ptr(), n)
        forward.calls += 1
        return (out, yk, yv) if extend else out

    def forward(query, key, value, scale):
        if torch.is_grad_enabled():
            raise RuntimeError("single-token GQA requires inference mode")
        if not all(isinstance(x, torch.Tensor) and x.is_cuda and x.layout == torch.strided
                   and x.device == query.device and x.dtype == torch.bfloat16
                   and not x.is_neg() for x in (query, key, value)):
            raise ValueError("expected strided BF16 query, key and value on one GPU")
        if (torch.cuda.current_device() != query.device.index
                or query.shape != (1, 28, 1, 128) or key.ndim != 4
                or key.shape != (1, 4, key.shape[2], 128) or value.shape != key.shape
                or not 1 <= key.shape[2] <= 4096):
            raise ValueError("expected [1,28,1,128] and two [1,4,S,128] on active GPU")
        if type(scale) not in (int, float) or not 0 < scale <= 1 or not math.isfinite(scale):
            raise ValueError("expected a finite positive attention scale <= 1")
        for x in (query, key, value):
            if sum((n - 1) * s for n, s in zip(x.shape, x.stride())) >= 2**31:
                raise ValueError("strides exceed GQA index range")
        return decode(query, key, value, scale)

    forward.calls = 0
    forward._decode = decode
    return forward


def offline_compile(target, *, block=32, warps=1, extend=False):
    """Compile the candidate without accessing a local GPU."""
    constants, options = _config(block, warps)
    return _compile(target, dict(constants, EXTEND=extend), options)


def _compile(target, constants, options):
    import triton
    from triton.compiler import ASTSource

    kernel = _kernel()
    signature = dict.fromkeys(kernel.arg_names, "i32")
    signature.update(dict.fromkeys(("Q", "K", "V", "OUT", "K1", "V1", "C", "R", "YK", "YV"), "*bf16"))
    signature.update(SCALE="fp32", BLOCK="constexpr", CUDA="constexpr", EXTEND="constexpr")
    constants = dict(constants, CUDA=target.backend == "cuda")
    if constants["BLOCK"] == 128:
        signature["OUT"] = "*fp32"
    return triton.compile(
        ASTSource(kernel, signature=signature, constexprs=constants), target=target, options=options
    )


def offline_compile_split(target, *, extend=False):
    """Build both passes of the optional 128-token split-KV path."""
    import triton
    from triton.compiler import ASTSource

    first = _compile(target, dict(BLOCK=128, EXTEND=extend), _SPLIT_OPTIONS)
    signature = dict(PARTIAL="*fp32", OUT="*bf16", N="i32")
    second = triton.compile(
        ASTSource(_merge_kernel(), signature=signature, constexprs={}),
        target=target, options=dict(num_warps=1, num_stages=1)
    )
    return first, second
