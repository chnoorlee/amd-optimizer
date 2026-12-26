"""Exact BF16 LM-head packing for frozen Qwen2.5-7B weights.

For ordinary tiles, store the 13 variable bits per weight, reconstructing the
identical widened FP32 bit pattern in registers. Any tile with an outlier
reads original BF16 data instead.
"""
from functools import lru_cache

import torch

from . import qwen_head8

TILE = (16, 8, 4, 8, 2)
VOCAB, WIDTH = 152064, 3584


@lru_cache(maxsize=1)
def _kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _pack(W, Packed, Signs, Invalid, N: tl.constexpr):
        p = tl.program_id(0)
        lane = tl.arange(0, 512)
        linear = p * 512 + lane
        # Plane-major, the same consecutive lanes are used by all output rows.
        row = (linear // 16) % N
        col = (linear // (N * 16)) * 128 + linear % 16
        off = row * 3584 + col
        invalid = tl.full((512,), 0, tl.int32)
        sign = tl.full((512,), 0, tl.int32)
        low = tl.full((512,), 0, tl.uint32)
        mid = tl.full((512,), 0, tl.uint32)
        high = tl.full((512,), 0, tl.uint32)
        for i in tl.static_range(8):
            w = tl.load(W + off + i * 16).to(tl.uint16, bitcast=True).to(tl.uint32)
            invalid = invalid | ((w & 0x7000) ^ 0x3000).to(tl.int32)
            sign = sign | ((w >> 15) << i).to(tl.int32)
            bits = w & 4095
            if i < 3:
                low = low | (bits << (i*12))
            if i == 2:
                mid = mid | (bits >> 8)
            if i >= 3 and i < 6:
                mid = mid | (bits << (i*12-32))
            if i == 5:
                high = high | (bits >> 4)
            if i >= 6:
                high = high | (bits << (i*12-64))
        tl.store(Packed + linear, low)
        tl.store(Packed + linear + N*448, mid)
        tl.store(Packed + linear + N*896, high)
        tl.store(Signs + linear, sign)
        tl.atomic_or(Invalid + row, 1, mask=invalid != 0, sem='relaxed')

    @triton.jit
    def _head9(X, W, Packed, Signs, Bad, Seen, Y, Partial, N: tl.constexpr, B: tl.constexpr,
               U: tl.constexpr, EOS0: tl.constexpr, EOS1: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * B + tl.arange(0, B)
        lanes = tl.arange(0, 16)
        acc = tl.full((B, 16), 0.0, tl.float32)
        if tl.max(tl.load(Bad + rows), axis=0) != 0:
            for start in range(0, 3584, 128):
                for k in tl.static_range(8):
                    col = start + k*16 + lanes
                    x = tl.load(X + col).to(tl.float32)
                    w = tl.load(W + rows[:, None]*3584 + col[None, :]).to(tl.float32)
                    acc = acc + x[None, :]*w
        else:
            for base in range(0, 28, U):
                for j in tl.static_range(U):
                    offset = ((base+j)*N + rows[:, None])*16 + lanes[None, :]
                    sign = tl.load(Signs + offset).to(tl.uint32)
                    a = tl.load(Packed + offset)
                    b = tl.load(Packed + offset + N*448)
                    c = tl.load(Packed + offset + N*896)
                    for i in tl.static_range(8):
                        if i < 2:
                            bits = a >> (i*12)
                        elif i == 2:
                            bits = (a >> 24) | (b << 8)
                        elif i < 5:
                            bits = b >> (i*12-32)
                        elif i == 5:
                            bits = (b >> 28) | (c << 4)
                        else:
                            bits = c >> (i*12-64)
                        word = ((bits & 4095) << 16) | 0x30000000 | ((sign << (31-i)) & 0x80000000)
                        w = word.to(tl.uint32).to(tl.float32, bitcast=True)
                        x = tl.load(X + (base+j)*128 + i*16 + lanes).to(tl.float32)
                        acc = acc + x[None, :]*w
        for level in tl.static_range(4):
            halves = tl.reshape(acc, B, 2, 16 >> (level+1))
            lhs, rhs = tl.split(tl.permute(halves, 0, 2, 1))
            acc = lhs + rhs
        logits = tl.reshape(acc, B).to(tl.bfloat16)
        tl.store(Y + rows, logits)
        banned = (tl.load(Seen + rows) != 0) | (rows == EOS0) | (rows == EOS1)
        score = tl.where(banned, -float("inf"), logits.to(tl.float32))
        bits = score.to(tl.int32, bitcast=True)
        mag = bits & 0x7FFFFFFF
        order = tl.where(mag > 0x7F800000, 0x7FFF0000, tl.where(bits < 0, -mag, mag))
        tl.store(Partial + pid, tl.max(order | (B-1-tl.arange(0, B)), axis=0))

    return _pack, _head9


def _pack_weight(weight):
    n = VOCAB * WIDTH // 8
    packed = weight.new_empty((3, n), dtype=torch.uint32)
    signs = weight.new_empty((n,), dtype=torch.uint8)
    errors = weight.new_zeros((VOCAB,), dtype=torch.int32)
    _kernels()[0][(n//512,)](weight, packed, signs, errors, VOCAB)
    return packed, signs, errors


def make_head(weight, *, tile=TILE, argmax=True, exclude=(151645, 151643), history=True):
    """Prepare once per immutable model. No quantization or altered processor."""
    if argmax is not True or history is not True or tuple(exclude) != (151645, 151643):
        raise ValueError("requires Qwen greedy history and both EOS IDs")
    if tile != TILE:
        raise ValueError("expected the validated LM head tile")
    native = qwen_head8.make_head(weight, tile=tile, exclude=exclude, history=True)
    packed, signs, bad = _pack_weight(weight)
    # Inference tensors have no version counter. This operator requires
    # immutable weights throughout the lifetime of the binding.
    version = None if weight.is_inference() else weight._version
    _, b, warps, u, _ = tile
    import triton

    kernel = _kernels()[1]
    grid = (VOCAB // b, 1, 1)
    params = (VOCAB, b, u//8, 151645, 151643)
    device = weight.device
    launch = None

    def decode(x, seen):
        nonlocal launch
        if torch.is_grad_enabled():
            raise RuntimeError("LM head requires inference mode")
        if (not isinstance(x, torch.Tensor) or x.shape != (1, 1, WIDTH)
                or x.dtype != torch.bfloat16 or x.device != device or x.is_neg()
                or not x.is_contiguous() or not isinstance(seen, torch.Tensor)
                or seen.shape not in ((1, VOCAB), (VOCAB,)) or seen.dtype != torch.bool
                or seen.device != device or not seen.is_contiguous() or seen.is_neg()
                or torch.cuda.current_device() != device.index):
            raise ValueError("expected one contiguous hidden state and a bool history mask")
        y = x.new_empty((1, 1, VOCAB))
        partial = x.new_empty((VOCAB//b,), dtype=torch.int32)
        args = (x, weight, packed, signs, bad, seen, y, partial, *params)
        aligned = not ((x.data_ptr() | seen.data_ptr()) & 15)
        if launch is None or not aligned:
            compiled = kernel[grid](*args, num_warps=warps, num_stages=1, enable_fp_fusion=False)
            if triton.__version__.startswith("3.4.") and aligned:
                launch = compiled[grid]
        else:
            launch(*args)
        forward.calls += 1
        return y, partial

    def validate():
        native._validate()
        if version is not None and version != weight._version:
            raise ValueError("LM weights changed since packing")

    def forward(x, seen):
        validate()
        return decode(x, seen)

    forward._decode = decode
    forward._validate = validate
    forward.finish = native.finish
    forward.packed_bytes = sum(t.numel() * t.element_size() for t in (packed, signs, bad))
    forward.fallback_rows = bad
    forward.calls = 0
    return forward
