"""One-token BF16 KV updates for a single Qwen2.5-7B decode stream."""

from functools import lru_cache
from weakref import ref

import torch

_COPY = dict(num_warps=4, num_stages=1)
_APPEND = dict(num_warps=1, num_stages=1)
_ROPE = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
_MAX_LENGTH = (2**31 - 1) // 512


@lru_cache(maxsize=1)
def _kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _append(K, V, YK, YV, N, OH):
        h = tl.program_id(1)
        d = tl.arange(0, 128)
        k = tl.load(K + h * 128 + d)
        v = tl.load(V + h * 128 + d)
        tl.store(YK + h * OH + N + d, k)
        tl.store(YV + h * OH + N + d, v)

    @triton.jit
    def _concat(PK, PV, K, V, YK, YV, N, KH, KT, VH, VT, OH):
        # All sizes are element counts. The prefill K and V strides can differ.
        block = tl.program_id(0)
        h = tl.program_id(1)
        if block == 0:
            _append(K, V, YK, YV, N, OH)
        else:
            off = (block - 1) * 1024 + tl.arange(0, 1024)
            t, d = off // 128, off % 128
            k = tl.load(PK + h * KH + t * KT + d, off < N, 0)
            v = tl.load(PV + h * VH + t * VT + d, off < N, 0)
            tl.store(YK + h * OH + off, k, off < N)
            tl.store(YV + h * OH + off, v, off < N)

    return _concat, _append


def _validate(old_k, old_v, k, v):
    if torch.is_grad_enabled():
        raise RuntimeError("KV update requires inference mode")
    if not isinstance(k, torch.Tensor) or not k.is_cuda:
        raise ValueError("expected GPU KV tensors")
    device = k.device
    if torch.cuda.current_device() != device.index or any(
        not isinstance(x, torch.Tensor)
        or x.device != device
        or x.dtype != torch.bfloat16
        or x.layout != torch.strided
        or x.is_neg()
        or x.ndim != 4
        or not x.data_ptr()
        for x in (old_k, old_v, k, v)
    ):
        raise ValueError("expected BF16 KV tensors on active GPU")
    if any(x.shape != (1, 4, 1, 128) or not x.is_contiguous() for x in (k, v)):
        raise ValueError("expected one contiguous [1, 4, 1, 128] token")
    n = old_k.shape[2]
    if not 1 <= n < _MAX_LENGTH or any(
        x.shape != (1, 4, n, 128)
        or x.stride(3) != 1
        or 3 * x.stride(1) + (n + 6) * x.stride(2) + 127 >= 2**31
        for x in (old_k, old_v)
    ):
        raise ValueError("expected matching nonempty [1, 4, N, 128] prefixes")
    return n


class _KV:
    def __init__(self, capacity):
        self.capacity = capacity
        self.calls = self.appends = 0
        self.reset()

    def reset(self):
        """Forget the previous prefix without resetting cumulative counters."""
        self._prefix = None

    def _can_extend(self, old_k, old_v, k, v, n):
        if self._prefix is None:
            return False
        key, value, length, kp, vp = self._prefix
        stride = (512 * self.capacity, 128 * self.capacity, 128, 1)
        if (
            key() is not old_k or value() is not old_v or length != n
            or old_k.stride() != stride or old_v.stride() != stride
            or old_k.data_ptr() != kp or old_v.data_ptr() != vp
        ):
            return False
        # A caller can pass an alias of the cache as the new token.
        return all(x.untyped_storage().data_ptr() not in (kp, vp) for x in (k, v))

    def __call__(self, old_k, old_v, k, v):
        n = _validate(old_k, old_v, k, v)
        width = self.capacity or n + 1
        if n >= width:
            raise ValueError("KV capacity exceeded")
        if self._can_extend(old_k, old_v, k, v, n):
            # Only expose the newly written row. Earlier prefix views stay valid.
            shape = (1, 4, n + 1, 128)
            yk = old_k.as_strided(shape, old_k.stride())
            yv = old_v.as_strided(shape, old_v.stride())
            _kernels()[1][(1, 4, 1)](k, v, yk, yv, n * 128, width * 128, **_APPEND)
            self.appends += 1
        else:
            shape = (1, 4, width, 128)
            yk, yv = k.new_empty(shape), v.new_empty(shape)
            grid = (1 + (n + 7) // 8, 4, 1)
            _kernels()[0][grid](
                old_k, old_v, k, v, yk, yv, n * 128,
                old_k.stride(1), old_k.stride(2), old_v.stride(1), old_v.stride(2),
                width * 128, **_COPY,
            )
            if width > n + 1:
                yk, yv = yk[:, :, :n + 1], yv[:, :, :n + 1]
        if self.capacity is not None:
            self._prefix = ref(yk), ref(yv), n + 1, yk.data_ptr(), yv.data_ptr()
        self.calls += 1
        return yk, yv

    _decode = __call__


def make_kv(*, capacity=None):
    """Return a fused replacement for two prefix concatenations after prefill.

    By default each call returns fresh contiguous K and V. For the experimental
    append variant, supply the maximum total length and bind one op per layer.
    A new or branched prefix starts a fresh allocation. Consume returned views
    read-only, on one stream, and do not mutate their underlying storage.
    """
    if capacity is not None and (type(capacity) is not int or not 2 <= capacity <= _MAX_LENGTH):
        raise ValueError("invalid KV capacity")
    return _KV(capacity)


def offline_compile(target, *, append=False):
    """Compile either kernel for the selected accelerator without executing it."""
    import triton
    from triton.compiler import ASTSource

    pointers = ("K", "V", "YK", "YV") if append else ("PK", "PV", "K", "V", "YK", "YV")
    sizes = ("N", "OH") if append else ("N", "KH", "KT", "VH", "VT", "OH")
    signature = dict.fromkeys(pointers, "*bf16")
    signature.update(dict.fromkeys(sizes, "i32"))
    source = ASTSource(_kernels()[int(append)], signature=signature, constexprs={})
    return triton.compile(source, target=target, options=_APPEND if append else _COPY)


@lru_cache(maxsize=1)
def _rope_kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _rotate_concat(Q, K, V, C, S, PK, PV, YQ, YK, YV, N, KH, KT, VH, VT):
        pid = tl.program_id(0)
        oh = N + 128
        # One warp per new head. The last four also write the matching V row.
        if pid < 32:
            i = tl.arange(0, 128)
            if pid < 28:
                src = Q + pid * 128
                dst = YQ + pid * 128
            else:
                h = pid - 28
                src = K + h * 128
                dst = YK + h * oh + N
                tl.store(YV + h * oh + N + i, tl.load(V + h * 128 + i))
            # Match QwenRope's BF16 rounding of each product before addition.
            x = tl.load(src + i).to(tl.float32)
            y = tl.load(src + (i ^ 64)).to(tl.float32)
            cos = tl.load(C + i).to(tl.float32)
            sin = tl.load(S + i).to(tl.float32)
            a = (x * cos).to(tl.bfloat16)
            b = (tl.where(i < 64, -y, y) * sin).to(tl.bfloat16)
            tl.store(dst + i, a + b)
        else:
            # Each remaining warp copies two previous rows for one KV head.
            h = (pid - 32) % 4
            off = (pid - 32) // 4 * 256 + tl.arange(0, 256)
            t, d = off // 128, off % 128
            key = tl.load(PK + h * KH + t * KT + d, off < N, 0)
            val = tl.load(PV + h * VH + t * VT + d, off < N, 0)
            tl.store(YK + h * oh + off, key, off < N)
            tl.store(YV + h * oh + off, val, off < N)

    return _rotate_concat


def _prefix_strides(x, width):
    if x.is_contiguous():
        return width, 128
    if x.stride()[1:] == (128, 512, 1):
        return 128, 512
    raise ValueError("expected contiguous or transposed Qwen2.5 KV prefix")


class _RopeKV:
    def __init__(self):
        self.calls = 0
        self._compiled = self._device = self._grid = self._run = None

    def __call__(self, q, k, v, cos, sin, old_k, old_v):
        if torch.is_grad_enabled():
            raise RuntimeError("RoPE KV update requires inference mode")
        if not isinstance(q, torch.Tensor) or not q.is_cuda or any(
            not isinstance(x, torch.Tensor)
            or x.device != q.device
            or x.dtype != torch.bfloat16
            or x.shape != (1, heads, 1, 128)
            or x.is_neg()
            or not x.is_contiguous()
            for x, heads in ((q, 28), (k, 4), (v, 4))
        ):
            raise ValueError("expected single-token BF16 QKV projections on GPU")
        return self._decode(q, k, v, cos, sin, old_k, old_v)

    @staticmethod
    def check_prefix(q, cos, sin, old_k, old_v):
        device = q.device
        if (
            not isinstance(old_k, torch.Tensor) or old_k.ndim != 4
            or not isinstance(old_v, torch.Tensor)
            or not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor)
            or not q.is_cuda or torch.cuda.current_device() != device.index
            or old_k.device != device or old_v.device != device
            or cos.device != device or sin.device != device
            or old_k.dtype != torch.bfloat16 or old_v.dtype != torch.bfloat16
            or cos.dtype != torch.bfloat16 or sin.dtype != torch.bfloat16
            or cos.shape != (1, 1, 128) or sin.shape != (1, 1, 128)
            or not cos.is_contiguous() or not sin.is_contiguous()
            or cos.is_neg() or sin.is_neg() or old_k.is_neg() or old_v.is_neg()
        ):
            raise ValueError("expected standard BF16 trig tables and KV prefixes on active GPU")
        n = old_k.shape[2]
        if not 1 <= n < _MAX_LENGTH or old_k.shape != (1, 4, n, 128) or old_v.shape != old_k.shape:
            raise ValueError("expected matching nonempty [1, 4, N, 128] prefixes")
        width = n * 128
        kh, kt = _prefix_strides(old_k, width)
        vh, vt = _prefix_strides(old_v, width)
        return n, kh, kt, vh, vt

    def _decode(self, q, k, v, cos, sin, old_k, old_v):
        """DirectOps supplies fresh validated QKV projections under inference mode."""
        n, kh, kt, vh, vt = self.check_prefix(q, cos, sin, old_k, old_v)
        device = q.device
        width = n * 128
        shape = (1, 4, n + 1, 128)
        yq = torch.empty_like(q)
        yk, yv = q.new_empty(shape), q.new_empty(shape)
        grid = (32 + 4 * ((n + 1) // 2), 1, 1)
        qp, kp, vp = q.data_ptr(), k.data_ptr(), v.data_ptr()
        cp, sp = cos.data_ptr(), sin.data_ptr()
        pkp, pvp = old_k.data_ptr(), old_v.data_ptr()
        yqp, ykp, yvp = yq.data_ptr(), yk.data_ptr(), yv.data_ptr()
        aligned = not ((qp | kp | vp | cp | sp | pkp | pvp | yqp | ykp | yvp) & 15)
        # Every dynamic scalar is a positive i32 divisible by 128, including
        # the transposed prefill strides. Only aligned pointer launches share code.
        if self._compiled is None or self._device != device or not aligned:
            import triton

            compiled = _rope_kernel()[grid](
                q, k, v, cos, sin, old_k, old_v, yq, yk, yv, width, kh, kt, vh, vt, **_ROPE,
            )
            if triton.__version__.startswith("3.4.") and aligned:
                self._compiled, self._device = compiled, device
                self._grid, self._run = grid, compiled[grid]
        else:
            if self._grid != grid:
                self._grid, self._run = grid, self._compiled[grid]
            self._run(qp, kp, vp, cp, sp, pkp, pvp, yqp, ykp, yvp, width, kh, kt, vh, vt)
        self.calls += 1
        return yq, yk, yv


def make_rope_kv():
    """Fuse single-token RoPE and both dynamic KV concatenations for all layers."""
    return _RopeKV()


def offline_compile_rope(target):
    import triton
    from triton.compiler import ASTSource

    signature = dict.fromkeys(("Q", "K", "V", "C", "S", "PK", "PV", "YQ", "YK", "YV"), "*bf16")
    signature.update(dict.fromkeys(("N", "KH", "KT", "VH", "VT"), "i32"))
    source = ASTSource(_rope_kernel(), signature=signature, constexprs={})
    return triton.compile(source, target=target, options=_ROPE)
