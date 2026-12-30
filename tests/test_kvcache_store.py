"""CPU-only contract tests for isolated, lossless BF16 prefixes."""

from dataclasses import FrozenInstanceError, replace
import unittest
from unittest.mock import patch

import torch

from amd_optimizer.kvcache_store import Handle, PrefixStore, Scope


SCOPE = Scope("alice", "chat", "tiny", "revision", "template", "cpu", 2, 2, 4, 9)
ROW = 2 * SCOPE.layers * SCOPE.heads * SCOPE.head_dim * 2


def rows(n, scope=SCOPE):
    # Mimic one unpadded row sliced from transposed batched QKV tensors.
    shape = (3, n, scope.heads, scope.head_dim)
    rng = torch.Generator(device="cpu").manual_seed(987 + n)

    def tensor():
        bits = torch.randint(-32768, 32768, shape, generator=rng, dtype=torch.int16)
        bits[1, 0, 0, 0] = -32768  # negative zero
        bits[1, 0, 0, 1] = 32705  # NaN with payload
        return bits.view(torch.bfloat16)[1:2].transpose(1, 2)

    return [(tensor(), tensor()) for _ in range(scope.layers)]


def append(pool, h, tokens, pairs=None):
    start = pool.measure(h).length
    end = start + len(tokens)
    pool.append(h, tokens, rows(len(tokens)) if pairs is None else pairs,
                position_ids=range(start, end), attention_mask=[1] * end)


def match(pool, h, tokens, scope=SCOPE):
    return pool.match(h, scope, tokens, position_ids=range(len(tokens)),
                      attention_mask=[1] * len(tokens))


class PrefixOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.pool = PrefixStore(64 * ROW, block_size=4)
        self.h = self.pool.create("r", SCOPE)

    def test_invalid_configuration(self):
        for args in ((-1,), (True,), (1, 0), (1, 1.5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                PrefixStore(*args)
        for change in (dict(owner=" "), dict(session=1), dict(weights=""), dict(layers=0),
                       dict(head_dim=False), dict(max_length=-1), dict(layout="BSHD"),
                       dict(dtype=torch.float16), dict(device="cuda"), dict(device="meta")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(SCOPE, **change)
        with self.assertRaises(FrozenInstanceError):
            SCOPE.weights = "new"
        with self.assertRaises(FrozenInstanceError):
            self.pool.measure(self.h).live_bytes = 1

    def test_empty_and_exact(self):
        self.assertEqual(self.pool.view(self.h), ())
        self.assertEqual(match(self.pool, self.h, []), 0)
        self.assertEqual(match(self.pool, self.h, [1]), 0)
        append(self.pool, self.h, [0, 12])
        self.assertEqual(match(self.pool, self.h, [0, 12]), 2)
        self.assertEqual(match(self.pool, self.h, [0, 12, 97]), 2)
        self.assertEqual(match(self.pool, self.h, []), 0)
        self.assertEqual(self.pool.live_bytes, 0)

    def test_branch_shortening_and_miss(self):
        for prompt in ([1, 2, 4, 5], [1, 2], [9, 10, 11]):
            with self.subTest(prompt=prompt):
                append(self.pool, self.h, [1, 2, 3])
                self.assertEqual(match(self.pool, self.h, prompt), 0)
                self.assertEqual(self.pool.view(self.h), ())
                self.assertEqual(match(self.pool, self.h, [1, 2, 3]), 0)

    def test_fork_is_rejected_without_side_effects(self):
        append(self.pool, self.h, [1])
        with self.assertRaises(NotImplementedError):
            self.pool.fork(self.h, "child")
        child = self.pool.create("child", SCOPE)
        self.assertEqual(match(self.pool, child, [1]), 0)
        self.assertEqual(match(self.pool, self.h, [1]), 1)

    def test_owner_and_session_switch_revoke(self):
        for scope in (replace(SCOPE, owner="bob"), replace(SCOPE, session="chat-2")):
            with self.subTest(scope=scope):
                h = self.pool.create("switch", SCOPE)
                append(self.pool, h, [7])
                self.assertEqual(match(self.pool, h, [7], scope), 0)
                with self.assertRaises(KeyError):
                    self.pool.view(h)
                self.assertEqual(self.pool.live_bytes, 0)

    def test_context_change_invalidates(self):
        for change in (dict(model="other"), dict(weights="v2"), dict(template="v2"),
                       dict(max_length=12), dict(layers=1), dict(heads=1),
                       dict(head_dim=2), dict(device="cuda:1")):
            with self.subTest(change=change):
                append(self.pool, self.h, [7])
                self.assertEqual(match(self.pool, self.h, [7], replace(SCOPE, **change)), 0)
                self.assertEqual(self.pool.view(self.h), ())
                self.assertEqual(match(self.pool, self.h, [7]), 0)

    def test_cancel_and_stale_handles(self):
        with self.assertRaises(ValueError):
            self.pool.create("r", replace(SCOPE, session="other"))
        append(self.pool, self.h, [7])
        self.pool.cancel(self.h)
        self.assertEqual(self.pool.live_bytes, 0)
        active = self.pool.create("r", SCOPE)
        append(self.pool, active, [42])
        other = PrefixStore(32 * ROW).create("r", SCOPE)
        for stale in (self.h, other, Handle("r"), "r"):
            with self.subTest(stale=stale):
                self.pool.release(stale)
                self.pool.cancel(stale)
                with self.assertRaises(KeyError):
                    self.pool.view(stale)
                with self.assertRaises(KeyError):
                    self.pool.append(stale, [1], rows(1), position_ids=[0], attention_mask=[1])
                self.assertEqual(match(self.pool, active, [42]), 1)
        self.pool.release(active)
        self.pool.release(active)
        self.assertEqual(self.pool.live_bytes, 0)

    @torch.inference_mode()
    def test_bitwise_copy_growth_and_final_tail(self):
        expected = [[] for _ in range(2 * SCOPE.layers)]
        pos = 0
        for count, capacity in ((3, 4), (1, 4), (2, 8), (3, 9)):
            pairs = rows(count)
            flat = [x for pair in pairs for x in pair]
            for parts, tensor in zip(expected, flat, strict=True):
                parts.append(tensor.view(torch.int16).clone())
            append(self.pool, self.h, range(pos, pos + count), pairs)
            for tensor in flat:
                tensor.zero_()
            pos += count
            usage = self.pool.measure(self.h)
            self.assertEqual((usage.length, usage.allocated_tokens), (pos, capacity))
            self.assertEqual(usage.live_bytes, capacity * ROW)
            self.assertEqual(self.pool.live_bytes, usage.live_bytes)
            actual = [x for pair in self.pool.view(self.h) for x in pair]
            for parts, tensor in zip(expected, actual, strict=True):
                self.assertEqual(tensor.shape, (1, SCOPE.heads, pos, SCOPE.head_dim))
                self.assertTrue(torch.equal(torch.cat(parts, dim=2), tensor.view(torch.int16)))
            del actual, tensor
        self.assertEqual(usage.reallocations, 2)
        self.assertEqual(usage.copied_bytes, (9 + 4 + 6) * ROW)
        self.assertEqual(usage.peak_bytes, (8 + 9) * ROW)
        self.assertEqual(self.pool.peak_bytes, usage.peak_bytes)
        self.pool.reset(self.h)
        self.assertEqual(self.pool.measure(self.h),
                         replace(usage, length=0, live_bytes=0, allocated_tokens=0))

    def test_budget_counts_overlapping_allocations_and_peers(self):
        # Final 4 + 8 rows would fit. During growth 4 + 4 + 8 are resident.
        pool = PrefixStore(15 * ROW, block_size=4)
        a = pool.create("a", SCOPE)
        b = pool.create("b", replace(SCOPE, owner="bob"))
        append(pool, a, [1, 2, 3, 4])
        append(pool, b, [9])
        with self.assertRaises(MemoryError):
            append(pool, a, [5])
        self.assertEqual(pool.view(a), ())
        self.assertEqual(pool.live_bytes, 4 * ROW)
        self.assertEqual(pool.peak_bytes, 8 * ROW)
        self.assertEqual(match(pool, b, [9], replace(SCOPE, owner="bob")), 1)
        append(pool, a, [6])
        self.assertEqual(match(pool, a, [6]), 1)

    def test_mask_position_and_id_failure_clear(self):
        for tokens, positions, mask in (([2], [0], [1, 1]), ([2], [1], [0, 1]),
                                        ([2], [1], [1]), ([], [], [1]),
                                        ([True], [1], [1, 1]), ([-1], [1], [1, 1])):
            with self.subTest(tokens=tokens, positions=positions, mask=mask):
                append(self.pool, self.h, [1])
                with self.assertRaises(ValueError):
                    self.pool.append(self.h, tokens, rows(1), position_ids=positions,
                                     attention_mask=mask)
                self.assertEqual(self.pool.view(self.h), ())
        for positions, mask in (([1], [1]), ([0], [0]), ([0], [])):
            append(self.pool, self.h, [1])
            with self.assertRaises(ValueError):
                self.pool.match(self.h, SCOPE, [1], position_ids=positions, attention_mask=mask)
            self.assertEqual(self.pool.view(self.h), ())

    def test_context_limit_never_slides(self):
        append(self.pool, self.h, range(9))
        with self.assertRaisesRegex(ValueError, "context"):
            append(self.pool, self.h, [9])
        self.assertEqual(self.pool.live_bytes, 0)
        append(self.pool, self.h, [1])
        with self.assertRaisesRegex(ValueError, "context"):
            match(self.pool, self.h, range(10))
        self.assertEqual(self.pool.live_bytes, 0)

    def test_bad_last_layer_invalidates_and_allows_recovery(self):
        good = rows(2)
        k, v = good[-1]
        for invalid in ([], [good[0]], [good[0], (k,)], [good[0], (k, v.float())],
                        [good[0], (k, v[:, :, :1])], [good[0], (k, v.to("meta"))]):
            append(self.pool, self.h, [1])
            with self.assertRaises(ValueError):
                append(self.pool, self.h, [2, 3], invalid)
            self.assertEqual(self.pool.view(self.h), ())
        append(self.pool, self.h, [2, 3], good)
        self.assertEqual(match(self.pool, self.h, [2, 3]), 2)

    def test_runtime_failure_discards_partial_state(self):
        append(self.pool, self.h, range(4))
        data = rows(1)
        with patch("torch.empty", side_effect=torch.OutOfMemoryError("injected")):
            with self.assertRaises(MemoryError):
                append(self.pool, self.h, [4], data)
        self.assertEqual(self.pool.live_bytes, 0)
        append(self.pool, self.h, [6])
        with patch.object(torch.Tensor, "copy_", side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                append(self.pool, self.h, [7], data)
        self.assertEqual(self.pool.view(self.h), ())
        append(self.pool, self.h, [8])
        self.assertEqual(match(self.pool, self.h, [8]), 1)


if __name__ == "__main__":
    unittest.main()
