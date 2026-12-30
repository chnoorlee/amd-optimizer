"""Single-owner, append-only BF16 cache for the paired Qwen2 experiment."""
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer


class _Tail(DynamicLayer):
    """Reserve one bounded K/V pair per layer. Attention sees only written rows."""

    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity
        self.end = 0
        self.buffers = None

    def update(self, key_states, value_states, *args, **kwargs):
        k, v = key_states, value_states
        if (torch.is_grad_enabled() or k.requires_grad or v.requires_grad
                or k.ndim != 4 or k.shape[0] != 1 or k.shape != v.shape
                or k.device != v.device or k.dtype != v.dtype or k.dtype != torch.bfloat16):
            raise ValueError("expected single-request BF16 inference")
        n = k.size(-2)
        stop = self.end + n
        if n < 1 or stop > self.capacity:
            raise ValueError("invalid append length")
        size = (1, k.size(1), self.capacity, k.size(-1))
        if self.buffers is None:
            self.device = k.device
            self.buffers = (k.new_empty(size), v.new_empty(size))
        if self.device != k.device or self.buffers[0].shape != size:
            raise ValueError("KV geometry changed")
        for dst, src in zip(self.buffers, (k, v)):
            dst[:, :, self.end:stop].copy_(src)
        self.end = stop
        self.is_initialized = True
        self.keys, self.values = (t[:, :, :stop] for t in self.buffers)
        return self.keys, self.values

    def get_seq_length(self):
        return self.end

    def reset(self):
        self.end = 0
        self.buffers = self.keys = self.values = None
        self.is_initialized = False

    def _unsupported(self, *args, **kwargs):
        raise RuntimeError("single-owner append-only cache")

    crop = batch_repeat_interleave = batch_select_indices = reorder_cache = _unsupported


def new_tail(config, capacity):
    """Internal benchmark helper. Discard the whole object after any failure."""
    cache = DynamicCache(config=config)
    if (type(capacity) is not int or not 0 < capacity <= config.max_position_embeddings
            or config.model_type != "qwen2" or len(cache.layers) != config.num_hidden_layers
            or not all(type(layer) is DynamicLayer for layer in cache.layers)):
        raise ValueError("expected full-attention Qwen2 and bounded capacity")
    cache.layers = [_Tail(capacity) for _ in cache.layers]
    return cache
