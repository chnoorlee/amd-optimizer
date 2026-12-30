"""Lossless per-tensor storage for idle BF16 KV. No attention or model hooks."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class PackedKV:
    """A self-contained flat byte tensor plus geometry. The caller owns the payload."""

    shape: tuple[int, ...]
    payload: torch.Tensor

    @property
    def nbytes(self):
        return self.payload.untyped_storage().nbytes()

    def restore(self):
        n = math.prod(self.shape)
        p = self.payload
        if (p.ndim != 1 or p.dtype != torch.uint8 or not p.is_contiguous()
                or len(self.shape) != 4 or any(type(d) is not int or d < 1 for d in self.shape)):
            raise ValueError("invalid KV metadata")
        # A full-size buffer is the verbatim fallback, including odd lengths.
        if p.numel() == 2 * n:
            return p.clone().view(torch.bfloat16).reshape(self.shape)
        stop = 1 + n + n // 2
        if n % 2 or not stop <= p.numel() < 2 * n:
            raise ValueError("invalid packed length")
        signs = p[1:1+n].to(torch.int16)
        pairs = p[1+n:stop]
        codes = torch.stack((pairs & 15, pairs >> 4), dim=1).flatten()
        escaped = codes == 15
        if int(escaped.sum()) != p.numel() - stop or int(p[0]) > 241:
            raise ValueError("invalid exponent stream")
        exponents = codes + p[0]
        exponents[escaped] = p[stop:]
        words = ((signs & 128) << 8) | (exponents.to(torch.int16) << 7) | (signs & 127)
        return words.view(torch.bfloat16).reshape(self.shape)


def pack(tensor):
    """Keep sign and fraction verbatim, storing two exponent indices per byte.

    The 15 most densely populated consecutive exponents share a base. Index 15
    escapes to a verbatim byte. No BF16 arithmetic or special-value conversion.
    """
    if (tensor.ndim != 4 or tensor.dtype != torch.bfloat16 or not tensor.numel()
            or tensor.layout != torch.strided or tensor.requires_grad):
        raise ValueError("expected nonempty BF16 inference KV")
    flat = tensor.contiguous().view(torch.int16).flatten()
    n = flat.numel()
    shape = tuple(tensor.shape)
    if n % 2 == 0:
        e = ((flat >> 7) & 255).to(torch.uint8)
        counts = torch.bincount(e.long(), minlength=256)
        peak, base = counts.unfold(0, 15, 1).sum(dim=1).max(dim=0)
        if 1 + n + n // 2 + n - int(peak) < 2 * n:
            # Unsigned wraparound maps exponents below the base to escape codes.
            base = base.to(torch.uint8).reshape(1)
            code = (e - base).clamp_max_(15)
            signs = (((flat >> 8) & 128) | (flat & 127)).to(torch.uint8)
            pairs = code[::2] | (code[1::2] << 4)
            return PackedKV(shape, torch.cat((base, signs, pairs, e[code == 15])))
    # A length-one view may be contiguous while its stride is still > 1.
    raw = flat.clone(memory_format=torch.contiguous_format)
    return PackedKV(shape, raw.view(torch.uint8))
