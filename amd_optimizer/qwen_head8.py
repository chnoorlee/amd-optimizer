"""Single-token Qwen2.5-7B LM head with optional greedy token selection.

The GEMV uses an explicit FP32 reduction tree. Verify all BF16 logits against
the target model and runtime before enabling a tile in a generation path.
"""

from functools import lru_cache

import torch

_VOCAB = 152064
_WIDTH = 3584
# Lanes per row, rows per block, warps, unroll, optional groups per load.
_DEFAULT = (16, 8, 4, 8)


@lru_cache(maxsize=1)
def _kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _key(score):
        # All NaNs above +inf, both zeros tied. Finite FP32 values retain
        # their full precision, including scores from repetition penalties.
        bits = score.to(tl.int32, bitcast=True)
        magnitude = bits & 0x7FFFFFFF
        ordered = tl.where(bits < 0, -magnitude, magnitude)
        return tl.where(magnitude > 0x7F800000, 0x7FFF0000, ordered)

    @triton.jit
    def _head(
        X, W, Y, Partial, Seen,
        S: tl.constexpr, BM: tl.constexpr, UNROLL: tl.constexpr, LEVELS: tl.constexpr,
        PACK: tl.constexpr, HISTORY: tl.constexpr,
        SELECT: tl.constexpr, SKIP0: tl.constexpr, SKIP1: tl.constexpr,
        SKIP2: tl.constexpr, SKIP3: tl.constexpr,
    ):
        pid = tl.program_id(0)
        local = tl.arange(0, BM)
        rows = pid * BM + local
        lanes = tl.arange(0, S * PACK)
        acc = tl.full((BM, S), 0.0, tl.float32)
        for base in range(0, 3584, S * UNROLL):
            for i in tl.static_range(UNROLL // PACK):
                cols = base + i * S * PACK + lanes
                x = tl.load(X + cols).to(tl.float32)
                w = tl.load(W + rows[:, None] * 3584 + cols[None, :]).to(tl.float32)
                terms = x[None, :] * w
                # Widen the contiguous load without changing the S-lane sums.
                if PACK == 1:
                    acc = terms + acc
                elif PACK == 2:
                    a, b = tl.split(tl.permute(tl.reshape(terms, BM, 2, S), 0, 2, 1))
                    acc = b + (a + acc)
                else:
                    ab, cd = tl.split(tl.permute(tl.reshape(terms, BM, 2, 2 * S), 0, 2, 1))
                    a, b = tl.split(tl.permute(tl.reshape(ab, BM, 2, S), 0, 2, 1))
                    c, d = tl.split(tl.permute(tl.reshape(cd, BM, 2, S), 0, 2, 1))
                    acc = d + (c + (b + (a + acc)))
        for level in tl.static_range(LEVELS):
            halves = tl.reshape(acc, BM, 2, S >> (level + 1))
            lhs, rhs = tl.split(tl.permute(halves, 0, 2, 1))
            acc = lhs + rhs
        logits = tl.reshape(acc, BM).to(tl.bfloat16)
        tl.store(Y + rows, logits)
        if SELECT:
            # Select from rounded BF16 values. Keep Y intact for logits processors.
            score = logits.to(tl.float32)
            if HISTORY:
                score = tl.where(tl.load(Seen + rows) != 0, -float("inf"), score)
            if SKIP0 >= 0:
                score = tl.where(rows == SKIP0, -float("inf"), score)
            if SKIP1 >= 0:
                score = tl.where(rows == SKIP1, -float("inf"), score)
            if SKIP2 >= 0:
                score = tl.where(rows == SKIP2, -float("inf"), score)
            if SKIP3 >= 0:
                score = tl.where(rows == SKIP3, -float("inf"), score)
            # The bottom 16 bits of widened BF16
            # are zero, so a reversed local index fits without widening to i64.
            packed = _key(score) | (BM - 1 - local)
            tl.store(Partial + pid, tl.max(packed, axis=0))

    @triton.jit
    def _unseen(Partial, COUNT: tl.constexpr, BLOCK: tl.constexpr, BM: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        # INT_MIN ranks below the key for -inf. Resolve ties by global ID.
        packed = tl.load(Partial + offsets, offsets < COUNT, other=-2147483648)
        scores = packed & (-BM)
        best = tl.max(scores, axis=0)
        rows = offsets * BM + BM - 1 - (packed & (BM - 1))
        return best, tl.min(tl.where(scores == best, rows, 152064), axis=0)

    @triton.jit
    def _reduce(Partial, Winner, COUNT: tl.constexpr, BLOCK: tl.constexpr, BM: tl.constexpr):
        _, winner = _unseen(Partial, COUNT, BLOCK, BM)
        tl.store(Winner, winner)

    @triton.jit
    def _head_merge(
        Partial, Winner, Scores, Ids, Length,
        COUNT: tl.constexpr, BLOCK: tl.constexpr, BM: tl.constexpr,
    ):
        best, row = _unseen(Partial, COUNT, BLOCK, BM)
        # An 18-bit inverted vocabulary ID makes max independent of the
        # order and multiplicity of the IDs in the prompt and generated text.
        result = best.to(tl.int64) * 262144 + (152063 - row)
        for base in range(0, Length, 1024):
            positions = base + tl.arange(0, 1024)
            tokens = tl.load(Ids + positions, positions < Length, other=152064)
            valid = (tokens >= 0) & (tokens < 152064)
            indices = tl.where(valid, tokens, 152064).to(tl.int32)
            values = tl.load(Scores + indices, valid, other=-float("inf"))
            ranked = _key(values).to(tl.int64) * 262144 + (152063 - indices)
            result = tl.maximum(result, tl.max(ranked, axis=0))
        tl.store(Winner, 152063 - (result & 262143))

    return _head, _reduce, _head_merge


def _config(tile=_DEFAULT, argmax=True, exclude=(), history=False):
    if (
        not isinstance(tile, tuple)
        or len(tile) not in (4, 5)
        or any(type(v) is not int for v in tile)
    ):
        raise ValueError("expected (lanes, rows, warps, unroll[, pack]) tile")
    s, bm, warps, unroll = tile[:4]
    pack = tile[4] if len(tile) == 5 else 1
    if (
        s not in (8, 16, 32, 64, 128)
        or bm not in (2, 4, 8, 16, 32)
        or warps not in (1, 2, 4, 8)
        or not 1 <= unroll <= 56
        or pack not in (1, 2, 4)
        or unroll % pack
        or _WIDTH % (s * unroll)
        or _VOCAB % bm
    ):
        raise ValueError("unsupported or partial LM head tile")
    if type(argmax) is not bool:
        raise ValueError("argmax must be a boolean")
    if type(history) is not bool or (history and not argmax):
        raise ValueError("history must be a boolean and requires argmax")
    if (
        not isinstance(exclude, (tuple, list))
        or len(exclude) > 4
        or any(type(i) is not int or not 0 <= i < _VOCAB for i in exclude)
        or (exclude and not argmax)
    ):
        raise ValueError("exclude requires argmax and up to four vocabulary IDs")
    constants = dict(
        S=s, BM=bm, UNROLL=unroll, LEVELS=s.bit_length() - 1,
        PACK=pack, HISTORY=history, SELECT=argmax,
    )
    constants.update({f"SKIP{i}": exclude[i] if i < len(exclude) else -1 for i in range(4)})
    count = _VOCAB // bm
    return (
        (constants, dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)),
        (dict(COUNT=count, BLOCK=1 << (count - 1).bit_length(), BM=bm), dict(num_warps=8)),
    )


def make_head(weight, *, tile=_DEFAULT, argmax=True, exclude=(), history=False):
    """Bind a BF16 [152064, 3584] weight for [1, 1, 3584] hidden states.

    Returns a function producing (unmodified BF16 logits, int64 winner [1]).
    With argmax=False the second result is None. The winner matches greedy
    argmax after setting exclude IDs to -inf, with first NaN winning, then
    largest value and lowest token ID on ties. Use the logits directly when
    other processors (including NaN removal) or sampling are active.

    With history=True, pass a bool mask [152064] or [1, 152064] marking
    exactly the IDs in the current input_ids. The second result is then
    partial. Call head.finish(partial, scores, input_ids) after processing.
    Only seen IDs may change, except for exclude IDs set to -inf. Use the
    same input history, scores and partial for one inference step.
    """
    (head, options), (reduce, reduce_options) = _config(tile, argmax, exclude, history)
    if not isinstance(weight, torch.Tensor) or not weight.is_cuda:
        raise ValueError("expected a GPU LM head matrix")
    device, ptr = weight.device, weight.data_ptr()
    grid = (reduce["COUNT"], 1, 1)
    final_grid = (1, 1, 1)
    args, final_args = tuple(head.values()), tuple(reduce.values())
    direct = argmax and not history
    run = select_run = None
    merge_runners = {}

    def validate():
        if (
            weight.shape != (_VOCAB, _WIDTH)
            or weight.dtype != torch.bfloat16
            or weight.device != device
            or not weight.is_contiguous()
            or weight.is_neg()
            or not ptr
            or weight.data_ptr() != ptr
            or torch.cuda.current_device() != device.index
        ):
            raise ValueError("expected unchanged contiguous BF16 LM head on active GPU")

    def decode(x, seen=None):
        nonlocal run, select_run
        if torch.is_grad_enabled():
            raise RuntimeError("LM head requires inference mode")
        if (
            not isinstance(x, torch.Tensor)
            or x.shape != (1, 1, _WIDTH)
            or x.dtype != torch.bfloat16
            or x.device != device
            or x.is_neg()
            or not x.is_contiguous()
            or not x.data_ptr()
            or torch.cuda.current_device() != device.index
        ):
            raise ValueError("expected contiguous [1, 1, 3584] BF16 input on active GPU")
        if history:
            if (
                not isinstance(seen, torch.Tensor)
                or seen.shape not in ((_VOCAB,), (1, _VOCAB))
                or seen.dtype != torch.bool
                or seen.device != device
                or not seen.is_contiguous()
                or seen.is_neg()
                or not seen.data_ptr()
            ):
                raise ValueError("expected contiguous bool seen mask for the vocabulary")
        elif seen is not None:
            raise ValueError("seen mask requires history=True")
        y = x.new_empty((1, 1, _VOCAB))
        partial = x.new_empty((grid[0],), dtype=torch.int32) if argmax else None
        winner = x.new_empty((1,), dtype=torch.long) if direct else None
        mask_ptr = seen.data_ptr() if history else 0
        aligned = not ((x.data_ptr() | ptr | y.data_ptr() | mask_ptr) & 15)
        if run is None or not aligned:
            import triton

            gemv, select, _ = _kernels()
            compiled = gemv[grid](x, weight, y, partial, seen, *args, **options)
            if direct:
                final = select[final_grid](partial, winner, *final_args, **reduce_options)
            if triton.__version__.startswith("3.4.") and aligned:
                if direct:
                    select_run = final[final_grid]
                run = compiled[grid]
        else:
            run(x, weight, y, partial, seen, *args)
            if direct:
                select_run(partial, winner, *final_args)
        forward.calls += 1
        return y, partial if history else winner

    def finish(partial, scores, input_ids):
        if torch.is_grad_enabled():
            raise RuntimeError("LM head requires inference mode")
        if (
            torch.cuda.current_device() != device.index
            or any(
                not isinstance(t, torch.Tensor)
                or t.device != device
                or not t.is_contiguous()
                or t.is_neg()
                or not t.data_ptr()
                for t in (partial, scores, input_ids)
            )
            or partial.shape != (grid[0],)
            or partial.dtype != torch.int32
            or scores.shape != (1, _VOCAB)
            or scores.dtype != torch.float32
            or input_ids.ndim != 2
            or input_ids.shape[0] != 1
            or not 0 < input_ids.shape[1] < 2**31 - 1024
            or input_ids.dtype != torch.long
        ):
            raise ValueError("expected matching partial, FP32 scores and int64 input_ids")
        winner = input_ids.new_empty((1,))
        length = input_ids.shape[1]
        aligned = not ((partial.data_ptr() | scores.data_ptr() | input_ids.data_ptr()) & 15)
        # Preserve Triton 3.4's specialization for one and aligned integers.
        key = (length == 1, length % 16 == 0)
        launch = merge_runners.get(key) if aligned else None
        inputs = (partial, winner, scores, input_ids, length, *final_args)
        if launch is None:
            import triton

            compiled = _kernels()[2][final_grid](*inputs, **reduce_options)
            if triton.__version__.startswith("3.4.") and aligned:
                merge_runners[key] = compiled[final_grid]
        else:
            launch(*inputs)
        finish.calls += 1
        return winner

    def forward(x, seen=None):
        validate()
        return decode(x, seen)

    validate()
    forward._validate = validate
    forward._decode = decode
    forward.calls = 0
    if history:
        forward.finish = finish
        finish.calls = 0
    return forward


def offline_compile(target, *, stage="head", tile=_DEFAULT, argmax=True, exclude=(), history=False):
    """Compile one stage without launching kernels or loading the model."""
    head, reduce = _config(tile, argmax, exclude, history)
    if stage == "head":
        index, (constants, options) = 0, head
        signature = dict(X="*bf16", W="*bf16", Y="*bf16", Partial="*i32", Seen="*i1")
    elif argmax and (stage == "reduce" or (history and stage == "merge")):
        index, (constants, options) = 2 if history else 1, reduce
        signature = dict(Partial="*i32", Winner="*i64")
        if history:
            signature.update(Scores="*fp32", Ids="*i64", Length="i32")
    else:
        raise ValueError("expected head or enabled reduce stage")
    import triton
    from triton.compiler import ASTSource

    signature.update(dict.fromkeys(constants, "constexpr"))
    source = ASTSource(_kernels()[index], signature=signature, constexprs=constants)
    return triton.compile(source, target=target, options=options)
