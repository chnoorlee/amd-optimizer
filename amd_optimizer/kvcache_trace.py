"""Per-layer measurements for one stock Qwen2 BF16 DynamicCache.

This is an append-only HF adapter. DecodePlan._attention checks exact cache
types and can bypass update(), so the v17/v18 custom decode paths stay separate.
"""
from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, TypedDict

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

if TYPE_CHECKING:
    from transformers import Qwen2Config

KVPair = tuple[torch.Tensor, torch.Tensor]
Prefix = tuple[KVPair, ...]


class TraceReport(TypedDict):
    events: list[dict[str, Any]]
    live_bytes: int | None
    peak_bytes: int | None
    reallocations: int | None
    copied_bytes: int | None
    peak_scope: str


def _describe(key: torch.Tensor, value: torch.Tensor) -> dict[str, dict[str, Any]]:
    return {
        name: dict(shape=list(t.shape), stride=list(t.stride()),
                   storage_bytes=t.untyped_storage().nbytes(),
                   valid_bytes=t.numel() * t.element_size())
        for name, t in (("key", key), ("value", value))
    }


class TracedCache(DynamicCache):
    """Borrow read-only prefix views, then let HF allocate each concatenation.

    live_bytes and peak_bytes sample only HF-owned K/V after each layer update.
    No old tensors are retained to measure intermediate allocator peaks. The
    owner accounts for borrowed storage. Copy counts describe the two cat
    operations in DynamicLayer, not measured memory-bus traffic.
    """

    def __init__(self, config: Qwen2Config, prefix: Prefix = (), *, trace: bool = True) -> None:
        super().__init__(config=config)
        decoder = config.get_text_config(decoder=True)
        if (not self.layers or len(self.layers) != decoder.num_hidden_layers
                or any(type(layer) is not DynamicLayer for layer in self.layers)):
            raise ValueError("requires one full-attention DynamicLayer per decoder layer")
        self._heads = decoder.num_key_value_heads
        self._width = (getattr(decoder, "head_dim", None)
                       or decoder.hidden_size // decoder.num_attention_heads)
        self._limit = decoder.max_position_embeddings
        self._kv_device = None
        self._trace = trace
        self._events: list[dict[str, Any]] = []
        self._owned = [0] * len(self.layers)
        self._live = self._peak = self._reallocations = self._copies = 0
        if prefix:
            if len(prefix) != len(self.layers):
                raise ValueError("prefix layer count mismatch")
            length = None
            for layer, (key, value) in zip(self.layers, prefix, strict=True):
                self._validate_pair(key, value, 0)
                if length is not None and length != key.shape[2]:
                    raise ValueError("inconsistent prefix lengths")
                length = key.shape[2]
                layer.lazy_initialization(key, value)
                layer.keys, layer.values = key, value

    def _validate_pair(self, key: torch.Tensor, value: torch.Tensor, previous: int) -> None:
        if (not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor)
                or key.ndim != 4 or key.shape != value.shape
                or key.shape != (1, self._heads, key.shape[2], self._width)
                or not 0 < key.shape[2] <= self._limit - previous
                or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16
                or key.layout != torch.strided or value.layout != torch.strided
                or key.device.type not in ("cpu", "cuda") or key.device != value.device
                or self._kv_device not in (None, key.device)):
            raise ValueError("invalid BF16 KV shape, context length, dtype or device")
        self._kv_device = key.device

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int,
               *args: Any, **kwargs: Any) -> KVPair:
        if type(layer_idx) is not int or not 0 <= layer_idx < len(self.layers):
            raise ValueError("invalid layer index")
        layer = self.layers[layer_idx]
        self._validate_pair(key_states, value_states, layer.get_seq_length())
        if not self._trace:
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)

        old = pointers = None
        if layer.is_initialized:
            old = _describe(layer.keys, layer.values)
            pointers = (layer.keys.untyped_storage().data_ptr(),
                        layer.values.untyped_storage().data_ptr())
        added = _describe(key_states, value_states)
        pair = super().update(key_states, value_states, layer_idx, *args, **kwargs)
        new = _describe(*pair)
        changed = {
            name: None if pointers is None else pointers[i] != pair[i].untyped_storage().data_ptr()
            for i, name in enumerate(("key", "value"))
        }
        replacements = sum(flag is True for flag in changed.values())
        old_bytes = sum(t["valid_bytes"] for t in (old or {}).values())
        added_bytes = sum(t["valid_bytes"] for t in added.values())
        size = sum(t["storage_bytes"] for t in new.values())
        borrowed = old is not None and self._owned[layer_idx] == 0
        self._live += size - self._owned[layer_idx]
        self._owned[layer_idx] = size
        self._peak = max(self._peak, self._live)
        self._reallocations += replacements
        self._copies += old_bytes + added_bytes
        self._events.append(dict(
            layer=layer_idx, old=old, borrowed=borrowed, added=added, new=new,
            changed=changed, reallocations=replacements, old_copied_bytes=old_bytes,
            added_bytes=added_bytes, copied_bytes=old_bytes + added_bytes,
            live_bytes=self._live,
        ))
        return pair

    def report(self) -> TraceReport:
        """Count pointer replacements separately for K and V, excluding first writes."""
        return TraceReport(
            events=deepcopy(self._events), live_bytes=self._live if self._trace else None,
            peak_bytes=self._peak if self._trace else None,
            reallocations=self._reallocations if self._trace else None,
            copied_bytes=self._copies if self._trace else None,
            peak_scope="owned_kv_after_layer_update",
        )

    def tail(self, start: int) -> Prefix:
        """Borrow only committed rows for a synchronous copy into PrefixStore."""
        length = self.layers[0].get_seq_length()
        if type(start) is not int or not 0 <= start <= length:
            raise ValueError("invalid tail position")
        if any(layer.get_seq_length() != length or
               (layer.is_initialized and layer.keys.shape != layer.values.shape)
               for layer in self.layers):
            raise ValueError("incomplete layer updates")
        if length == 0:
            return ()
        return tuple((layer.keys[:, :, start:], layer.values[:, :, start:])
                     for layer in self.layers)

    def _unsupported(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("append-only cache: discard it and create a new request")

    # In particular, HF reset() can zero tensors still owned by the prefix pool.
    reset = crop = reorder_cache = batch_select_indices = batch_repeat_interleave = _unsupported
