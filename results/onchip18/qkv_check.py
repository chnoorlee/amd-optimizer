"""CPU-only interpretation of paired short QKV tiles, including real biases."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import triton

from amd_optimizer import attention13, attention15, attention18
from results.onchip18 import interpret as cpu

SEED = 1802
SIZES = attention13.SIZES


def prepare(root, mapping, layer, hashes):
    projections, biases = [], []
    for name, n in zip("qkv", SIZES, strict=True):
        key = f"model.layers.{layer}.self_attn.{name}_proj."
        w = cpu.weights.get_matrix(root, mapping, key + "weight", (n, 3584))
        bias = cpu.weights.get_matrix(root, mapping, key + "bias", (n,))
        hashes[key + "weight"] = cpu.digest(w)
        hashes[key + "bias"] = cpu.digest(bias)
        projections.append(w)
        biases.append(torch.from_numpy(bias.copy()).view(cpu.BF))

    bits = np.concatenate(projections)
    flags = ((bits & 0x7000) != 0x3000).any(axis=1)
    flags = np.repeat(flags.reshape(-1, 2).any(axis=1), 2)
    side = np.where(flags, flags.cumsum(), 0).astype(np.int32)
    raw = torch.from_numpy(bits[flags]).view(cpu.BF)
    # Independent dense-to-packed CPU encoding of 16-lane QKV stripes.
    stripes = bits.reshape(len(bits), 28, 8, 16).transpose(1, 0, 2, 3)
    signs = np.packbits((stripes >> 15).astype(np.uint8), axis=2, bitorder="little")
    signs = np.ascontiguousarray(signs[:, :, 0]).view(np.uint16)
    planes = np.zeros((3, 28, len(bits), 16), dtype=np.uint32)
    for field in range(8):
        word, shift = divmod(field * 12, 32)
        value = (stripes[:, :, field] & 4095).astype(np.uint32)
        planes[word] |= value << shift
        if shift > 20:
            planes[word + 1] |= value >> (32 - shift)
    args = (raw, torch.from_numpy(planes), torch.from_numpy(signs), torch.from_numpy(side), *biases)
    return torch.from_numpy(bits).view(cpu.BF), torch.cat(biases), args, side


def reference(x, w, bias, kv):
    x, w, bias = (t.float().numpy() for t in (x, w, bias))
    step = 256 if kv else 1792
    total = np.zeros((len(x), len(w)), dtype=np.float32)
    for start in range(0, 3584, step):
        acc = np.zeros_like(total)
        for k in range(start, start + step, 16):
            acc += x[:, k:k + 16] @ w[:, k:k + 16].T
        if kv:
            total += cpu.rounded(acc)
        else:
            total = cpu.rounded(total) + (acc + bias if start else acc)
    if kv:
        total = cpu.rounded(total) + bias
    return torch.from_numpy(total).to(cpu.BF)


def case(x, w, bias, args, side, layer, start):
    m = len(x)
    slot = 0 if start < 3584 else 1 if start < 4096 else 2
    col = start - sum(SIZES[:slot])
    region = slice(start, start + 32)
    expected = reference(x, w[region], bias[region], slot > 0)
    hashes = {"dense": cpu.digest(expected.view(torch.uint16).numpy())}
    for name, config in (("v15", attention15.TILES[False]), ("v18", attention18.TILE)):
        a, b = config[:2]
        row_tiles = (m + a - 1) // a
        first = start // b * row_tiles
        count = 32 // b * row_tiles
        cpu.require(count == 2, "expected two programs per 32-column region")
        outputs = [torch.full((m, n), torch.nan, dtype=cpu.BF) for n in SIZES]
        launch = (x, *args, *outputs, m, sum(SIZES), a, b, bool(side.any()))
        cpu.run(attention15.kernel(), range(first, first + count), 1, launch, outputs[slot], m * 32)
        actual = outputs[slot][:, col:col + 32].contiguous()
        cpu.require(torch.isfinite(actual).all(), "missing QKV output")
        hashes[name] = cpu.digest(actual.view(torch.uint16).numpy())
        cpu.require(torch.equal(actual.view(torch.int16), expected.view(torch.int16)),
                    f"{name} mismatch at layer {layer} m={m} column {start}")
    print("checked", layer, m, start, m * 32, flush=True)
    return dict(layer=layer, projection="qkv"[slot], m=m, start=start, elements=m * 32,
                side_rows=int(np.count_nonzero(side[region])), outputs_sha256=hashes, mismatches=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    cpu.require(os.getenv("TRITON_INTERPRET") == "1" and triton.__version__ == "3.4.0",
                "use TRITON_INTERPRET=1 and Triton 3.4.0")
    cpu.require(not opts.output.exists(), "choose a fresh output path")
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(SEED)
    mapping = json.loads((opts.model / "model.safetensors.index.json").read_text())["weight_map"]
    hashes, records = {}, []
    with cpu.cpu_math():
        for layer in (0, 1):
            w, bias, args, side = prepare(opts.model, mapping, layer, hashes)
            cpu.require(np.count_nonzero(side) == 4 * layer, "unexpected layer side rows")
            starts = ([3552, 4064, 4576] if not layer else
                      sorted({int(i // 32 * 32) for i in np.flatnonzero(side)}))
            for m in (52, 64):
                x = torch.randn((m, 3584), generator=rng).to(cpu.BF)
                for start in starts:
                    records.append(case(x, w, bias, args, side, layer, start))
    paths = [Path(__file__), *(Path(mod.__file__) for mod in
                              (cpu, cpu.weights, attention13, attention15, attention18))]
    sources = {p.name: cpu.digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in paths}
    data = dict(mode="cpu_interpreted_qkv_tiles", hardware_timings=False, gpu_execution=False,
                model_generation=False, triton=triton.__version__, torch=torch.__version__, numpy=np.__version__,
                activations="torch.randn rounded to BF16", seed=SEED, weights_sha256=hashes,
                math="NumPy FP32 dot, torch BF16 rounding", sources_sha256=sources,
                tiles=dict(v15=attention15.TILES[False][:2], v18=attention18.TILE[:2]),
                common_elements=sum(r["elements"] for r in records), trials=records)
    with opts.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
