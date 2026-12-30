"""Single-thread, single-stream BF16 prefix ownership for trusted schedulers.

Each request owns a distinct allocation. The scheduler supplies only valid rows
after RoPE. It must discard all borrowed views before the next mutation.
"""

from dataclasses import dataclass
import re

import torch


@dataclass(frozen=True, slots=True)
class Scope:
    owner: str
    session: str
    model: str
    weights: str
    template: str
    device: str
    layers: int
    heads: int
    head_dim: int
    max_length: int
    dtype: torch.dtype = torch.bfloat16
    layout: str = "BHSD"

    def __post_init__(self):
        for name in ("owner", "session", "model", "weights", "template"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"empty or invalid {name}")
        if type(self.device) is not str or not re.fullmatch(r"cpu|cuda:(0|[1-9][0-9]*)", self.device):
            raise ValueError("expected cpu or a specific cuda:N device")
        for n in (self.layers, self.heads, self.head_dim, self.max_length):
            if type(n) is not int or n < 1:
                raise ValueError("invalid cache dimensions")
        if self.dtype is not torch.bfloat16 or self.layout != "BHSD":
            raise ValueError("only BF16 BHSD prefixes are supported")


@dataclass(frozen=True, slots=True, eq=False)
class Handle:
    request_id: str


@dataclass(frozen=True, slots=True)
class Usage:
    length: int
    allocated_tokens: int
    live_bytes: int
    peak_bytes: int
    reallocations: int
    copied_bytes: int


@dataclass(slots=True)
class _Entry:
    handle: Handle
    scope: Scope
    tokens: tuple[int, ...] = ()
    bank: torch.Tensor | None = None
    peak: int = 0
    reallocations: int = 0
    copied: int = 0

    @property
    def capacity(self):
        return 0 if self.bank is None else self.bank.size(-2)

    @property
    def live(self):
        return 0 if self.bank is None else self.bank.untyped_storage().nbytes()

    def clear(self):
        self.bank = None
        self.tokens = ()


def _validate_inputs(scope, start, token_ids, position_ids, attention_mask):
    """Only a zero-based contiguous sequence with no padding can be a prefix."""
    for seq in (token_ids, position_ids, attention_mask):
        if type(seq) not in (list, tuple, range):
            raise ValueError("expected a flat integer sequence")
    end = start + len(token_ids)
    if end > scope.max_length:
        raise ValueError("context length exceeded")
    ids = tuple(token_ids)
    if any(type(t) is not int or t < 0 for t in ids):
        raise ValueError("invalid token ID")
    if len(position_ids) != len(ids) or any(
        type(p) is not int or p != i for i, p in enumerate(position_ids, start)
    ):
        raise ValueError("invalid absolute positions")
    if len(attention_mask) != end or any(type(m) is not int or m != 1 for m in attention_mask):
        raise ValueError("expected an unpadded full attention mask")
    return ids


def _validate_pairs(scope, pairs, count):
    if type(pairs) not in (tuple, list) or len(pairs) != scope.layers:
        raise ValueError("wrong layer count")
    expected = (1, scope.heads, count, scope.head_dim)
    for pair in pairs:
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError("expected one key and one value per layer")
        for x in pair:
            if (not isinstance(x, torch.Tensor) or x.layout != torch.strided or x.is_nested
                    or x.shape != expected or x.dtype is not scope.dtype
                    or str(x.device) != scope.device or x.is_neg() or not x.data_ptr()):
                raise ValueError("expected valid post-RoPE BF16 KV rows on the bound device")


class PrefixStore:
    """A bounded pool. Peak capacity includes both allocations during growth."""

    def __init__(self, max_bytes: int, block_size: int = 16):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("invalid byte budget")
        if type(block_size) is not int or block_size < 1:
            raise ValueError("invalid block size")
        self.max_bytes = max_bytes
        self.block_size = block_size
        self.peak_bytes = 0
        self._entries: dict[str, _Entry] = {}

    @property
    def live_bytes(self):
        return sum(item.live for item in self._entries.values())

    def create(self, request_id: str, scope: Scope) -> Handle:
        if type(request_id) is not str or not request_id.strip() or type(scope) is not Scope:
            raise ValueError("invalid request ID or scope")
        if request_id in self._entries:
            raise ValueError("request already active")
        h = Handle(request_id)
        self._entries[request_id] = _Entry(h, scope)
        return h

    def _entry(self, h):
        if type(h) is not Handle or type(h.request_id) is not str:
            raise KeyError("invalid handle")
        entry = self._entries.get(h.request_id)
        if entry is None or entry.handle is not h:
            raise KeyError("unknown or stale handle")
        return entry

    def release(self, h: Handle) -> None:
        try:
            entry = self._entry(h)
        except KeyError:
            return
        entry.clear()
        del self._entries[h.request_id]

    cancel = release

    def reset(self, h: Handle) -> None:
        self._entry(h).clear()

    def fork(self, h: Handle, new_request_id: str):
        self._entry(h)
        raise NotImplementedError("create a new request and recompute the branch")

    def measure(self, h: Handle) -> Usage:
        e = self._entry(h)
        return Usage(len(e.tokens), e.capacity, e.live, e.peak, e.reallocations, e.copied)

    def view(self, h: Handle) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Borrow valid rows for internal read-only use until the next mutation."""
        e = self._entry(h)
        if e.bank is None:
            return ()
        valid = e.bank[..., :len(e.tokens), :]
        return tuple((layer[0], layer[1]) for layer in valid)

    def match(self, h: Handle, scope: Scope, token_ids, *, position_ids, attention_mask) -> int:
        """Either reuse the complete stored prefix or invalidate it before recompute."""
        e = self._entry(h)
        try:
            if type(scope) is not Scope:
                raise ValueError("invalid scope")
            if (scope.owner, scope.session) != (e.scope.owner, e.scope.session):
                self.release(h)
                return 0
            ids = _validate_inputs(scope, 0, token_ids, position_ids, attention_mask)
            if scope != e.scope or ids[:len(e.tokens)] != e.tokens:
                e.clear()
                e.scope = scope
            return len(e.tokens)
        except Exception:
            e.clear()
            raise

    def _grow(self, e, end):
        s = e.scope
        blocks = (end + self.block_size - 1) // self.block_size
        capacity = min(blocks * self.block_size, s.max_length)
        shape = (s.layers, 2, 1, s.heads, capacity, s.head_dim)
        size = s.layers * 2 * s.heads * capacity * s.head_dim * s.dtype.itemsize
        live = self.live_bytes
        if live + size > self.max_bytes:
            raise MemoryError("KV budget exhausted during growth")
        bank = torch.empty(shape, device=s.device, dtype=s.dtype)
        actual = bank.untyped_storage().nbytes()
        e.peak = max(e.peak, e.live + actual)
        self.peak_bytes = max(self.peak_bytes, live + actual)
        if e.bank is not None:
            old = e.bank[..., :len(e.tokens), :]
            bank[..., :len(e.tokens), :].copy_(old)
            e.copied += old.nbytes
            e.reallocations += 1
        e.bank = bank

    @torch.inference_mode()
    def append(self, h: Handle, token_ids, pairs, *, position_ids, attention_mask) -> None:
        """Copy a complete suffix. On failure no cache for this request is usable."""
        e = self._entry(h)
        try:
            start = len(e.tokens)
            ids = _validate_inputs(e.scope, start, token_ids, position_ids, attention_mask)
            if not ids:
                raise ValueError("empty append")
            _validate_pairs(e.scope, pairs, len(ids))
            end = start + len(ids)
            if end > e.capacity:
                self._grow(e, end)
            for i, pair in enumerate(pairs):
                for j, src in enumerate(pair):
                    e.bank[i, j, :, :, start:end, :].copy_(src)
                    e.copied += src.nbytes
            e.tokens += ids
        except torch.OutOfMemoryError as exc:
            e.clear()
            raise MemoryError("device KV allocation failed") from exc
        except Exception:
            e.clear()
            raise
