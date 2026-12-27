"""Interpret selected v16-v18 MLP programs against an independent dense CPU reference.

Requires a fresh process with TRITON_INTERPRET=1 and Triton 3.4.0. This exercises
indexing, masks, unpacking, partition boundaries, rounding and epilogues with
synthetic activations. NumPy dots and exp do not model hardware MMA or GPU exp.
No timings, full-model logits or claims about compiled GPU execution.
"""
import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import triton
import triton.language as tl
from triton.runtime import interpreter as interp

from amd_optimizer import gemm14, gemm16, gemm17, gemm18, qwen_down9
from results.onchip17 import weights

BF = torch.bfloat16
SEED = 1801


def digest(bits):
    return hashlib.sha256(bits).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bind(kernel):
    # Interpreter AST rewriting in 3.4 drops lexical closures of nested JITs.
    captures = inspect.getclosurevars(kernel.fn).nonlocals
    kernel.rewrite().__globals__.update(captures)
    for child in captures.values():
        if isinstance(child, interp.InterpretedFunction):
            bind(child)


@contextmanager
def cpu_math():
    """Bridge 3.4's uint16-backed BF16 and NumPy 2.4 single-element arrays."""
    builder = interp.interpreter_builder
    orig_cast, orig_add = builder.cast_impl, builder.create_fadd
    orig_patch = interp._patch_lang_tensor

    def patch_index(*args, **kwargs):
        orig_patch(*args, **kwargs)
        tl.tensor.__index__ = lambda self: int(self.handle.data.item())

    def fp(handle):
        return (handle.data.astype(np.uint32) << 16).view(np.float32)

    def bf(data):
        bits = torch.from_numpy(data).to(BF).view(torch.uint16).numpy()
        return interp.TensorHandle(bits, tl.bfloat16)

    def dot(a, b, d, *args):
        require(a.dtype.scalar == b.dtype.scalar == tl.bfloat16 and d.dtype.scalar == tl.float32,
                "unexpected dot precision")
        return interp.TensorHandle(fp(a) @ fp(b) + d.data, tl.float32)

    def cast(src, dst):
        if src.dtype.scalar == tl.bfloat16 and dst.scalar == tl.float32:
            return interp.TensorHandle(fp(src), tl.float32)
        if src.dtype.scalar == tl.float32 and dst.scalar == tl.bfloat16:
            return bf(src.data)
        return orig_cast(src, dst)

    def add(a, b):
        if a.dtype.scalar == b.dtype.scalar == tl.bfloat16:
            return bf(fp(a) + fp(b))
        return orig_add(a, b)

    with (patch.object(interp, "_patch_lang_tensor", patch_index),
          patch.object(builder, "cast_impl", cast),
          patch.object(builder, "create_dot", dot),
          patch.object(builder, "create_fadd", add)):
        yield


def run(kernel, pids, parts, args, output, stores):
    """Interpret only selected program IDs, bounding active pointers before dereferencing."""
    bind(kernel)
    builder = interp.interpreter_builder
    load, store = builder.create_masked_load, builder.create_masked_store
    written = 0
    inputs = [arg for arg in args if isinstance(arg, torch.Tensor) and arg is not output]
    require(all(t.is_contiguous() and t.device.type == "cpu" for t in [*inputs, output]),
            "contiguous CPU tensors required")

    def set_idx(x, y, z):
        builder.grid_idx = (int(pids[x]), y, z)

    def check(ptrs, mask, tensors):
        width = ptrs.get_element_ty().primitive_bitwidth // 8
        addresses = ptrs.data[mask.data.astype(bool)]
        if not addresses.size:
            return 0
        valid = np.zeros(addresses.shape, dtype=bool)
        for t in tensors:
            if t.element_size() == width:
                valid |= (addresses >= t.data_ptr()) & (addresses <= t.data_ptr() + t.nbytes - width)
        require(valid.all(), f"{kernel.__name__} active pointer outside buffers")
        return addresses.size

    def bounded_load(ptrs, mask, *rest):
        check(ptrs, mask, inputs)
        return load(ptrs, mask, *rest)

    def bounded_store(ptrs, value, mask, *rest):
        nonlocal written
        written += check(ptrs, mask, [output])
        return store(ptrs, value, mask, *rest)

    with (patch.object(builder, "set_grid_idx", set_idx),
          patch.object(builder, "create_masked_load", bounded_load),
          patch.object(builder, "create_masked_store", bounded_store)):
        kernel[(len(pids), parts)](*args)
    require(written == stores, f"{kernel.__name__} store count {written} != {stores}")


def prepare(root, mapping, gate, hashes):
    n, k = (18944, 3584) if gate else (3584, 18944)
    matrices = []
    flags = np.zeros(n, dtype=bool)
    for slot in (("gate", "up") if gate else ("down",)):
        name = f"model.layers.0.mlp.{slot}_proj.weight"
        bits = weights.get_matrix(root, mapping, name, (n, k))
        hashes[name] = digest(bits)
        flags |= ((bits & 0x7000) != 0x3000).any(axis=1)
        matrices.append(bits)
    if not gate:
        flags = np.repeat(flags.reshape(-1, 2).any(axis=1), 2)
    side = np.where(flags, flags.cumsum(), 0).astype(np.int32)
    args = []
    for bits in matrices:
        packed = np.empty((3, k // 256, n, 32), dtype=np.uint32)
        signs = np.empty((k // 256, n, 16), dtype=np.uint16)
        for i in range(0, n, 256):
            rows = bits[i:i + 256]
            a, b, c, s = weights.planes(rows)
            for target, value in zip((*packed, signs), (a, b, c, s), strict=True):
                target[:, i:i + len(rows)] = value.reshape(len(rows), k // 256, -1).transpose(1, 0, 2)
        args.extend((torch.from_numpy(bits[flags]).view(BF), torch.from_numpy(packed), torch.from_numpy(signs)))
    return matrices, (*args, torch.from_numpy(side)), side


def rounded(f):
    return torch.from_numpy(f).to(BF).float().numpy()


def reference(matrices, x, residual, gate, long, rows, cols):
    """Use dense checkpoint rows, independent of packed planes and exceptional rows."""
    x = x[rows].float().numpy()
    w = np.concatenate([bits[cols] for bits in matrices])
    w = torch.from_numpy(w).view(BF).float().numpy()
    stride = (3584 if long else 768) if gate else (3840 if long else 2112)
    total = np.zeros((len(x), len(w)), dtype=np.float32)
    for start in range(0, w.shape[1], stride):
        a, b = np.zeros_like(total), np.zeros_like(total)
        for k in range(start, min(start + stride, w.shape[1]), 32):
            product = x[:, k:k + 32] @ w[:, k:k + 32].T
            if (gate and not long) or (k - start) % 64 == 0:
                a += product
            else:
                b += product
        total = rounded(total + (a + b)) if long or gate else total + rounded(a + b)
    if gate:
        g, u = np.split(total, 2, axis=1)
        result = rounded(g / (np.float32(1) + np.exp(-g))) * u
    else:
        result = rounded(total) + residual[rows, cols].float().numpy()
    return torch.from_numpy(result).to(BF)


def stage(args, gate, start, offset, width, matrices):
    """Execute the actual v16 unpacking programs for the chosen output columns."""
    n, k = matrices[0].shape
    chunk = gemm16.GATE_CHUNK if gate else gemm16.DOWN_CHUNK
    copies = len(matrices)
    staged = torch.full((copies * chunk, k), torch.nan, dtype=BF)
    pids = [block * (chunk // 16) + j // 16
            for block in range(k // 256) for j in range(offset, offset + width, 16)]
    launch = args if gate else (*args[:3], *args)
    run(gemm16.kernels()[0], pids, copies, (*launch, staged, start, n, k, chunk, 16),
        staged, copies * width * k)
    for i, bits in enumerate(matrices):
        y = i * chunk + offset
        raw = bits[start + offset:start + offset + width]
        require(np.array_equal(staged[y:y + width].view(torch.uint16).numpy(), raw), "v16 stage mismatch")
    return staged

def trial(module, m, mixed, gate, matrices, args, side, x, residual):
    long = m == 2033
    n = matrices[0].shape[0]
    old = module is gemm16
    if old:
        config = (gemm16.GATE if gate else gemm16.DOWN) if long else (
            gemm16.SHORT_GATE if gate else gemm16.SHORT_DOWN)
    else:
        config = (module.GATE if gate else module.DOWN)[long]
    a, b = config[:2]
    height = 2 * a if long and not old else a
    tiles = (m + height - 1) // height
    tile = tiles - 1 if mixed else 0
    rows = slice(tile * height, min((tile + 1) * height, m))
    # All versions include the same exceptional row or last column.
    at = int(np.flatnonzero(side)[-1]) if mixed else n - 1
    begin = at // b * b
    cols = slice(begin, begin + b)
    special = int(np.count_nonzero(side[cols]))
    require((0 < special < b) if mixed else not special, "unexpected layer 0 side rows")
    entries = (rows.stop - rows.start) * b
    output = torch.full((m, n), torch.nan, dtype=BF)
    if old and long:
        chunk = gemm16.GATE_CHUNK if gate else gemm16.DOWN_CHUNK
        start, offset = begin // chunk * chunk, begin % chunk
        buf = stage(args, gate, start, offset, b, matrices)
        kernel = gemm16.kernels()[1 if gate else 2]
        launch = (x, buf, output, start, chunk, a, b) if gate else (x, buf, residual, output, start, a, b)
        run(kernel, [offset // b * tiles + tile], 1, launch, output, entries)
    else:
        split = not gate and not long and module is not gemm18
        kernel = (gemm14 if old else gemm17).kernels()[0 if gate else 1]
        if module is gemm18 and not gate and not long:
            kernel = gemm18.fused_down()
        target = torch.zeros((9, m, n), dtype=BF) if split else output
        inputs = (x, *args) if gate else (x, *args, residual)
        parts = 9 if split else 1
        run(kernel, [begin // b * tiles + tile], parts, (*inputs, target, m, a, b), target, entries * parts)
        if split:
            pids = range(begin // 256, m * 14, 14)
            run(qwen_down9.kernels()[2], pids, 1, (target, residual, output, m, 256), output, m * 256)
    actual = output[rows, cols].contiguous()
    expected = reference(matrices, x, residual, gate, long, rows, cols)
    require(torch.isfinite(actual).all(), "non-finite result")
    diff = int((actual.view(torch.int16) != expected.view(torch.int16)).sum())
    tag = f"{module.__name__} {kernel.__name__} m={m} mixed={mixed}"
    print(tag, entries, "checked", diff, "different", flush=True)
    require(diff == 0, f"{tag} {diff} BF16 mismatches")
    # Digest the common subset, so differing tile sizes can be compared directly.
    overlap = actual[-49:] if long and mixed else actual[:64]
    left = at // 16 * 16 - begin
    overlap = overlap[:, left:left + 16]
    return dict(version=int(module.__name__[-2:]), op="gate" if gate else "down", kernel=kernel.__name__,
                m=m, rows=[rows.start, rows.stop], columns=[cols.start, cols.stop], side_rows=special,
                elements=entries, mismatches=diff, output_sha256=digest(actual.view(torch.uint16).numpy()),
                common_sha256=digest(overlap.contiguous().view(torch.uint16).numpy()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    require(os.getenv("TRITON_INTERPRET") == "1" and triton.__version__ == "3.4.0",
            "start a fresh process with TRITON_INTERPRET=1 and Triton 3.4.0")
    require(not options.output.exists(), "choose a new output path")
    mapping = json.loads((options.model / "model.safetensors.index.json").read_text())["weight_map"]
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(SEED)
    hashes, records = {}, []
    with cpu_math():
        for gate in (True, False):
            matrices, args, side = prepare(options.model, mapping, gate, hashes)
            for m in (52, 64, 2033):
                x = torch.randn((m, matrices[0].shape[1]), generator=rng).to(BF)
                residual = torch.randn((m, 3584), generator=rng).to(BF)
                for mixed in (False, True):
                    batch = [trial(mod, m, mixed, gate, matrices, args, side, x, residual)
                             for mod in (gemm16, gemm17, gemm18)]
                    require(len({r["common_sha256"] for r in batch}) == 1, "different common outputs")
                    records.extend(batch)
            del matrices, args, side, x, residual
    paths = [Path(__file__), *(Path(mod.__file__) for mod in
                              (gemm14, gemm16, gemm17, gemm18, qwen_down9, weights))]
    sources = {p.name: digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in paths}
    data = dict(mode="cpu_interpreted_mlp_tiles", hardware_timings=False, gpu_execution=False,
                model_generation=False, triton=triton.__version__, torch=torch.__version__, numpy=np.__version__,
                activations="torch.randn rounded to BF16", seed=SEED, weights_sha256=hashes,
                math="NumPy FP32 dot and exp, torch BF16 rounding", sources_sha256=sources,
                elements=sum(r["elements"] for r in records), trials=records)
    with options.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
