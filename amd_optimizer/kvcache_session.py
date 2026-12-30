"""Checked, single-session reuse for a frozen native HF Qwen2 model.

A system experiment only. Each round has a separate fresh DynamicCache reference.
The public result always comes from the reference if any raw logit bit differs.
"""
from dataclasses import asdict, dataclass
import hashlib
import inspect
import time

import torch

from .kvcache_store import PrefixStore, Scope
from .kvcache_trace import TracedCache


@dataclass
class _Arm:
    rows: list
    ids: tuple
    text: str
    stats: dict

    def record(self):
        return dict(self.stats, ids=list(self.ids), text=self.text,
                    logits_shape=[len(self.rows), self.rows[0].numel()],
                    logits_dtype=str(self.rows[0].dtype),
                    logits_sha256=[hashlib.sha256(_bits(x).numpy().tobytes()).hexdigest()
                                   for x in self.rows])


def _bits(row):
    return row.detach().contiguous().view(torch.uint8).cpu()


def _first(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(a, b):
    """Compare every generated vocabulary row, including signed zero."""
    first, count = None, 0
    for step, (x, y) in enumerate(zip(a.rows, b.rows)):
        if x.dtype != y.dtype or x.shape != y.shape:
            raise ValueError("incompatible logits")
        different = (_bits(x) != _bits(y)).view(x.numel(), x.element_size()).any(1)
        count += int(different.sum())
        if first is None and bool(different.any()):
            col = int(different.nonzero()[0, 0])
            first = dict(step=step, vocab_index=col,
                         full_bits=_bits(x[col:col+1]).tolist(),
                         reuse_bits=_bits(y[col:col+1]).tolist())
    if first is None and len(a.rows) != len(b.rows):
        first = dict(step=min(len(a.rows), len(b.rows)), reason="missing_step")
    token = _first(a.ids, b.ids)
    char = _first(a.text, b.text)
    return dict(exact=first is None and token is None and char is None,
                first_logit=first, differing_logits_in_common_steps=count,
                first_token=token, first_character=char)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _stamp(model):
    # Never infer identity from a model name alone. Mutating through .data or
    # swapping adapters is outside this frozen inference contract.
    tensors = (*model.parameters(), *model.buffers())
    if any(t.is_inference() for t in tensors):
        raise ValueError("load model outside inference_mode for version tracking")
    return tuple((id(t), t.data_ptr(), t._version) for t in tensors)


class CheckedSession:
    """One trusted owner and one session. Cancellation is polled between forwards."""

    def __init__(self, model, decode, scope: Scope, *, enabled=False, max_bytes=64 << 20,
                 block_size=16):
        self.model, self.decode, self.scope = model, decode, scope
        self._enabled = enabled
        self.pool = PrefixStore(max_bytes, block_size)
        self._h = self.pool.create("single", scope)
        self._closed = False
        self._history = ()
        c = model.config
        if (type(enabled) is not bool or c.model_type != "qwen2" or model.training
                or c._attn_implementation != "sdpa"
                or any(t != "full_attention" for t in c.layer_types)
                or getattr(c, "use_sliding_window", False)
                or (scope.layers, scope.heads, scope.head_dim) !=
                (c.num_hidden_layers, c.num_key_value_heads, c.hidden_size // c.num_attention_heads)
                or scope.max_length > c.max_position_embeddings
                or any(p.dtype != torch.bfloat16 or str(p.device) != scope.device
                       for p in model.parameters())):
            raise ValueError("expected a frozen, full-attention BF16 Qwen2 SDPA model")
        self._stamp = _stamp(model)
        self._config = c.to_json_string(use_diff=False)
        self._cache_arg = ("cache" if "cache" in inspect.signature(model.forward).parameters
                           else "past_key_values")
        self.device = torch.device(scope.device)

    def close(self):
        self._closed = True
        self._history = ()
        self.pool.release(self._h)

    cancel = close

    def _reset(self):
        self._history = ()
        if not self._closed:
            self.pool.reset(self._h)

    def _poll(self, cancelled):
        if self._closed or (cancelled is not None and cancelled()):
            self.cancel()
            raise InterruptedError("request cancelled")

    @torch.inference_mode()
    def generate(self, prompt, *, max_new_tokens, eos_ids=(), cancelled=None, trace=True):
        """Run a full recompute and, if enabled, a checked candidate on the same IDs."""
        if self._closed:
            raise RuntimeError("session closed")
        try:
            self._poll(cancelled)
            c = self.model.config
            if (any(m.training for m in self.model.modules()) or _stamp(self.model) != self._stamp
                    or c.to_json_string(use_diff=False) != self._config):
                self.close()
                raise RuntimeError("model changed, create a fresh session")
            if (type(prompt) not in (tuple, list) or not prompt or type(max_new_tokens) is not int
                    or max_new_tokens < 1 or len(prompt) + max_new_tokens > self.scope.max_length
                    or type(eos_ids) not in (tuple, list)
                    or any(type(i) is not int or not 0 <= i < c.vocab_size
                           for i in (*prompt, *eos_ids))):
                raise ValueError("bad token IDs or context limit")
            prompt = tuple(prompt)
            opts = (prompt, max_new_tokens, tuple(eos_ids), cancelled, trace)
            full = self._run(False, *opts)
            record = dict(prompt=list(prompt), full=full.record(), reuse=None,
                          comparison=None, fallback=None, selected="full")
            if self._enabled:
                try:
                    other = self._run(True, *opts)
                except (MemoryError, torch.OutOfMemoryError):
                    self._reset()
                    record["fallback"] = "capacity"
                except FloatingPointError:
                    self._reset()
                    record["fallback"] = "nonfinite"
                else:
                    record["reuse"] = other.record()
                    verdict = compare(full, other)
                    record["comparison"] = verdict
                    if verdict["exact"]:
                        record["selected"] = "reuse"
                    else:
                        self._reset()
                        record["fallback"] = "divergence"
            self._poll(cancelled)
            return record
        except BaseException:
            self._reset()
            raise

    def _run(self, reuse, prompt, count, eos, cancelled, trace):
        self._poll(cancelled)
        _sync(self.device)
        start = time.perf_counter_ns()
        n = len(prompt)
        hit = shared = 0
        reason = "disabled"
        entry = self.pool.measure(self._h) if reuse else None
        if reuse:
            shared = _first(self._history, prompt)
            shared = len(prompt) if shared is None else shared
            hit = self.pool.match(self._h, self.scope, prompt, position_ids=range(n),
                                  attention_mask=[1] * n)
            reason = ("cold" if not self._history else "extension" if hit else
                      "partial" if shared else "miss")
            if hit == n:
                # KV alone cannot produce next logits without a new query.
                self._reset()
                hit, reason = 0, "no_suffix"
            before = self.pool.measure(self._h)
        cache = TracedCache(self.model.config, self.pool.view(self._h) if hit else (),
                            trace=trace)
        next_ids, past = prompt[hit:], hit
        rows, times, generated = [], [], []
        last = start
        for _ in range(count):
            self._poll(cancelled)
            end = past + len(next_ids)
            outputs = self.model(input_ids=torch.tensor([next_ids], device=self.device),
                                 position_ids=torch.arange(past, end, device=self.device)[None],
                                 attention_mask=torch.ones((1, end), dtype=torch.long,
                                                           device=self.device),
                                 logits_to_keep=1, use_cache=True,
                                 **{self._cache_arg: cache})
            if getattr(outputs, self._cache_arg) is not cache or cache.get_seq_length() != end:
                raise RuntimeError("cache update mismatch")
            row = outputs.logits[0, -1].detach()
            if row.shape != (self.model.config.vocab_size,) or row.dtype != torch.bfloat16:
                raise RuntimeError("unexpected logits geometry or dtype")
            rows.append(row)
            token = int(row.argmax().item())
            now = time.perf_counter_ns()
            times.append((now - last) / 1e6)
            last, past, next_ids = now, end, (token,)
            generated.append(token)
            if token in eos:
                break
        self._poll(cancelled)
        if reuse:
            # The last predicted token (including early EOS) has no KV yet.
            consumed = prompt + tuple(generated[:-1])
            self.pool.append(self._h, consumed[hit:], cache.tail(hit),
                             position_ids=range(hit, past), attention_mask=[1] * past)
            self._history = consumed
        text = self.decode(generated)
        _sync(self.device)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if not isinstance(text, str):
            raise ValueError("invalid text")
        if not all(bool(torch.isfinite(x).all()) for x in rows):
            raise FloatingPointError("non-finite logits")
        dyn = cache.report()
        after = self.pool.measure(self._h) if reuse else None
        stored = after.live_bytes if reuse else 0
        retained = before.live_bytes if reuse else 0
        if reuse and after.reallocations > before.reallocations:
            stored += retained  # previous bank coexists during growth
        peak = (max(entry.live_bytes if reuse else 0, retained + dyn["peak_bytes"],
                    stored + dyn["live_bytes"])
                if trace else None)
        return _Arm(rows, tuple(generated), text, dict(
            reason=reason, common=shared, reused=hit, prefill=n-hit, ttft_ms=times[0],
            decode_ms=times[1:], turn_ms=elapsed, peak_kv_sampled_bytes=peak,
            dynamic=dyn, bank_entry=asdict(entry) if reuse else None,
            bank_before=asdict(before) if reuse else None,
            bank_after=asdict(after) if reuse else None))
