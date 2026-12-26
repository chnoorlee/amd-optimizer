"""Single-copy Qwen2.5-7B attention projections for a private inference plan."""
from functools import lru_cache

import torch
from torch.nn.functional import linear

from . import single11

SIZES = (3584, 512, 512)
BM = 2
OPTIONS = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)


@lru_cache(maxsize=1)
def kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _dot13(X, W, P, Signs, Bad, rows, N: tl.constexpr, T: tl.constexpr, KV: tl.constexpr):
        lanes = tl.arange(0, 16)
        side = tl.load(Bad + rows)
        stride: tl.constexpr = N * (3584 // 8)
        # Q/O use one 16-lane chain. K/V keep two chains (32 lanes) and
        # combine them before the common 16-lane reduction.
        a = tl.full((T, 16), 0., tl.float32)
        b = tl.full((T, 16), 0., tl.float32)
        if tl.max(side, axis=0) != 0:
            # The packer stores the whole tile for any exceptional row.
            for block in range(28):
                for i in tl.static_range(8):
                    col = (block * 8 + i) * 16 + lanes
                    x = tl.load(X + col).to(tl.float32)
                    w = tl.load(W + (side[:, None] - 1) * 3584 + col[None, :]).to(tl.float32)
                    product = x[None, :] * w
                    if KV and i % 2 == 1:
                        b += product
                    else:
                        a += product
        else:
            for block in range(28):
                pos = (block * N + rows[:, None]) * 16 + lanes[None, :]
                lo = tl.load(P + pos)
                mid = tl.load(P + pos + stride)
                hi = tl.load(P + pos + 2 * stride)
                sign = tl.load(Signs + pos).to(tl.uint32)
                for i in tl.static_range(8):
                    if i < 2:
                        v = lo >> (12 * i)
                    elif i == 2:
                        v = (lo >> 24) | (mid << 8)
                    elif i < 5:
                        v = mid >> (12 * i - 32)
                    elif i == 5:
                        v = (mid >> 28) | (hi << 4)
                    else:
                        v = hi >> (12 * i - 64)
                    bits = ((v & 4095) << 16) | 0x30000000 | ((sign << (31 - i)) & 0x80000000)
                    x = tl.load(X + (block * 8 + i) * 16 + lanes).to(tl.float32)
                    product = x[None, :] * bits.to(tl.uint32).to(tl.float32, bitcast=True)
                    if KV and i % 2 == 1:
                        b += product
                    else:
                        a += product
        if KV:
            a += b
        for level in tl.static_range(4):
            halves = tl.reshape(a, T, 2, 8 >> level)
            lhs, rhs = tl.split(tl.permute(halves, 0, 2, 1))
            a = lhs + rhs
        return tl.reshape(a, T)

    @triton.jit
    def _attention_mv13(X, W, P, Signs, Bad, B1, B2, B3, Y, N: tl.constexpr, T: tl.constexpr):
        start = tl.program_id(0) * T
        rows = start + tl.arange(0, T)
        if N == 4608:
            if start >= 3584:
                result = _dot13(X, W, P, Signs, Bad, rows, N, T, True)
                bias = tl.load(tl.where(start < 4096, B2, B3) + rows % 512)
            else:
                result = _dot13(X, W, P, Signs, Bad, rows, N, T, False)
                bias = tl.load(B1 + rows)
            y = result + bias.to(tl.float32)
        else:
            # O is rounded to BF16 before adding the residual.
            result = _dot13(X, W, P, Signs, Bad, rows, N, T, False)
            y = result.to(tl.bfloat16).to(tl.float32) + tl.load(B1 + rows).to(tl.float32)
        tl.store(Y + rows, y)

    return _attention_mv13


def _check(t, shape, device):
    if (not isinstance(t, torch.Tensor) or t.shape != shape or t.device != device
            or not t.is_cuda or t.dtype != torch.bfloat16 or not t.is_contiguous()
            or not t.data_ptr() or t.is_neg()):
        raise ValueError("expected contiguous BF16 on the active GPU")


class _Projection:
    def __init__(self, weights, biases):
        import triton

        self.device = weights[0].device
        self.biases = biases
        self.n = 4608 if biases else 3584
        matrix = torch.cat(weights) if biases else weights[0]
        self.args, self.side_rows = single11._capture((matrix,), 16, BM)
        self.packed_bytes = sum(t.nbytes for t in self.args)
        if not torch.equal(matrix.view(torch.int16), self.materialize().view(torch.int16)):
            raise RuntimeError("attention packing changed BF16 bits")
        self.checked = len(weights)
        self.checked_bytes = matrix.nbytes
        self.calls = self.restores = 0
        self.grid = (self.n // BM, 1, 1)
        self.run = None
        self.cache = triton.__version__.startswith("3.4.")

    def _validate(self):
        if torch.is_grad_enabled() or torch.cuda.current_device() != self.device.index:
            raise RuntimeError("requires inference on the owning device")
        if self.biases:
            for b, n in zip(self.biases, SIZES, strict=True):
                _check(b, (n,), self.device)

    def materialize(self):
        self._validate()
        out = self.args[0].new_empty((self.n, 3584))
        single11.kernels()[3][(self.n * 3584 // (8 * 256),)](
            *self.args, out.view(torch.uint16), self.n, 3584, 16, 256, num_warps=4)
        return out

    def prefill(self, x):
        if x.ndim != 3 or x.size(1) < 1:
            raise ValueError("expected a nonempty prompt")
        _check(x, (1, x.size(1), 3584), self.device)
        w = self.materialize()
        self.restores += 1
        if self.biases:
            return tuple(linear(x, t, b) for t, b in zip(w.split(SIZES), self.biases, strict=True))
        return linear(x, w)

    def _decode(self, x, residual=None):
        if torch.is_grad_enabled() or torch.cuda.current_device() != self.device.index:
            raise RuntimeError("requires inference on the owning device")
        _check(x, (1, 3584), self.device)
        if self.biases:
            if residual is not None:
                raise ValueError("unexpected QKV residual")
            y = x.new_empty((1, 4608))
            extra = self.biases
        else:
            _check(residual, (1, 1, 3584), self.device)
            y = torch.empty_like(residual)
            extra = (residual,) * 3
        args = (x, *self.args, *extra, y, self.n, BM)
        aligned = self.cache and (x.data_ptr() % 16 == 0 and extra[0].data_ptr() % 16 == 0)
        if self.run is None or not aligned:
            compiled = kernel()[self.grid](*args, **OPTIONS)
            if aligned:
                self.run = compiled[self.grid]
        else:
            self.run(*args)
        self.calls += 1
        return y.split(SIZES, dim=1) if self.biases else y

    def __call__(self, *args):
        self._validate()
        return self._decode(*args)


def convert(attn):
    """Consume one private attention layer only after checking all four matrices."""
    if not torch.is_inference_mode_enabled() or attn.training:
        raise RuntimeError("requires frozen inference")
    qkv = (attn.q_proj, attn.k_proj, attn.v_proj)
    out = attn.o_proj
    device = qkv[0].weight.device
    if device.type != "cuda" or torch.cuda.current_device() != device.index or out.bias is not None:
        raise ValueError("expected Qwen2.5-7B projections on the active GPU")
    for module, n in zip((*qkv, out), (*SIZES, 3584), strict=True):
        _check(module.weight, (n, 3584), device)
        if module is not out:
            _check(module.bias, (n,), device)
    joint = _Projection(tuple(m.weight for m in qkv), tuple(m.bias for m in qkv))
    project = _Projection((out.weight,), ())
    for module in (*qkv, out):
        module.weight = torch.nn.Parameter(module.weight.new_empty(0), requires_grad=False)
    return joint, project
