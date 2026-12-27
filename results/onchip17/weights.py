"""Check v17 field extraction on the actual BF16 MLP weights, on CPU only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from amd_optimizer import gemm17
from amd_optimizer.storage import write_json


def planes(bits):
    """Reference pack. Combine two 12-bit magnitudes at a time."""
    chunks = bits.reshape(-1, 8, 32)
    first = (chunks[:, ::2] & 4095).astype(np.uint32)
    second = (chunks[:, 1::2] & 4095).astype(np.uint32)
    pairs = first | (second << 12)
    a, b, c, d = (pairs[:, i] for i in range(4))
    signs = np.packbits((chunks >> 15).astype(np.uint8), axis=1, bitorder="little")[:, 0]
    paired = signs[:, :16].astype(np.uint16) | (signs[:, 16:].astype(np.uint16) << 8)
    return a | (b << 24), (b >> 8) | (c << 16), (c >> 16) | (d << 8), paired


def check_projection(tensors, tile):
    # Gate and Up share a side-row mask. One outlier in Down saves both
    # rows of its decode tile. Never convert the checkpoint through FP32.
    flags = np.zeros(len(tensors[0]), dtype=bool)
    for bits in tensors:
        flags |= ((bits & 0x7000) != 0x3000).any(axis=1)
    side = np.repeat(flags.reshape(-1, tile).any(axis=1), tile)
    selected = np.flatnonzero(side)
    index = np.cumsum(side) - 1
    for matrix in tensors:
        table = matrix[selected]
        for start in range(0, len(matrix), 256):
            block = matrix[start:start + 256]
            lo, mid, hi, signs = planes(block)
            sign_bytes = np.concatenate((signs & 255, signs >> 8), axis=1).astype(np.uint32)
            out = np.empty_like(block)
            stripes = out.reshape(-1, 8, 32)
            if tile == 1:
                # Both Gate and Up use 128-column half-stripes.
                for half, (u, v) in enumerate(((lo, mid), (mid, hi))):
                    a, b, sign = gemm17.align_half(u, v, sign_bytes, half)
                    for i in range(4):
                        stripes[:, half * 4 + i] = gemm17.unpack_bits(a, b, b, sign, i)
            else:
                # Short Down consumes all 256 columns. Long Down reads two
                # windows from the same planes. Both must give identical bits.
                for i in range(8):
                    stripes[:, i] = gemm17.unpack_bits(lo, mid, hi, sign_bytes, i)
                for half, (u, v) in enumerate(((lo, mid), (mid, hi))):
                    a, b, sign = gemm17.align_half(u, v, sign_bytes, half)
                    for i in range(4):
                        other = gemm17.unpack_bits(a, b, b, sign, i)
                        if not np.array_equal(other, stripes[:, half * 4 + i]):
                            raise ValueError("disagreement between Down layouts")
            loc = np.flatnonzero(side[start:start + len(block)])
            out[loc] = table[index[start + loc]]
            if not np.array_equal(out, block):
                raise ValueError(f"BF16 field mismatch at row block {start}")
    return len(selected)


def get_matrix(root, mapping, key, shape):
    name = mapping[key]
    if name != Path(name).name:
        raise ValueError("expected a shard filename")
    with safe_open(root / name, framework="pt", device="cpu") as file:
        w = file.get_tensor(key)
    if w.dtype != torch.bfloat16 or w.shape != shape or not w.is_contiguous():
        raise ValueError(f"unexpected tensor specification for {key}")
    return w.view(torch.uint16).numpy()


def check_layer(root, mapping, layer):
    hashes = {}
    total = 0
    packed = 0
    row = {}
    for kind, slots, shape, tile in (("gate", ("gate", "up"), (18944, 3584), 1),
                                     ("down", ("down",), (3584, 18944), 2)):
        matrices = []
        for slot in slots:
            name = f"model.layers.{layer}.mlp.{slot}_proj.weight"
            bits = get_matrix(root, mapping, name, shape)
            hashes[name] = hashlib.sha256(bits).hexdigest()
            matrices.append(bits)
            total += bits.size
        row[kind] = check_projection(matrices, tile)
        packed += (shape[0] - row[kind]) * shape[1] * len(slots)
        del matrices, bits
    return row, hashes, total, packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    mapping = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    if args.workers < 1:
        parser.error("expected a positive worker count")
    hashes, side = {}, []
    total = packed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(check_layer, args.model, mapping, i) for i in range(28)]
        for i, future in enumerate(futures):
            row, digests, size, count = future.result()
            hashes.update(digests)
            side.append(row)
            total += size
            packed += count
            print(i, row, flush=True)
    sources = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for p in (Path(gemm17.__file__), Path(__file__))}
    write_json(args.output, dict(mode="cpu_reference_pack_and_field_check", kernel_executed=False,
        hardware_timings=False, numpy=np.__version__, torch=torch.__version__, sources_sha256=sources,
        weights_sha256=hashes, side_rows=side, elements=total, packed_elements=packed,
        exception_elements=total-packed, mismatches=0))


if __name__ == "__main__":
    main()
