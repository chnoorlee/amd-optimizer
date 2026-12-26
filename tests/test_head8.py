import importlib.util
import unittest

import torch

from amd_optimizer.qwen_head8 import _config, make_head, offline_compile


class LMHeadTests(unittest.TestCase):
    def test_tile_and_reduction_bounds(self):
        self.assertEqual(_config()[0][0]["S"], 16)
        for tile in ((32, 8, 4, 8), (16, 4, 2, 7), (128, 16, 8, 4), (16, 8, 4, 28, 4)):
            (head, options), (reduce, _) = _config(tile, exclude=[1, 152063])
            self.assertEqual(3584 % (head["S"] * head["UNROLL"]), 0)
            self.assertEqual(head["UNROLL"] % head["PACK"], 0)
            self.assertEqual(head["BM"], reduce["BM"])
            self.assertEqual(1 << head["LEVELS"], head["S"])
            self.assertEqual(reduce["COUNT"] * head["BM"], 152064)
            self.assertLessEqual(reduce["COUNT"], reduce["BLOCK"])
            self.assertLess(reduce["BLOCK"], reduce["COUNT"] * 2)
            self.assertFalse(options["enable_fp_fusion"])
            self.assertEqual([head[f"SKIP{i}"] for i in range(4)], [1, 152063, -1, -1])

    def test_rejected_configurations(self):
        for tile in (
            None, (32, 8), (32, 3, 4, 8), (32, 8, True, 8), (32, 8, 4, 3),
            (16, 8, 4, 7, 2), (16, 8, 4, 8, 3),
        ):
            with self.assertRaisesRegex(ValueError, "tile"):
                _config(tile)
        for exclude in ((-1,), (152064,), (True,), range(3), (1, 2, 3, 4, 5)):
            with self.assertRaisesRegex(ValueError, "exclude"):
                _config(exclude=exclude)
        with self.assertRaisesRegex(ValueError, "exclude"):
            _config(argmax=False, exclude=[1])
        with self.assertRaisesRegex(ValueError, "history"):
            _config(argmax=False, history=True)
        with self.assertRaisesRegex(ValueError, "history"):
            _config(history=1)
        with self.assertRaisesRegex(ValueError, "stage"):
            offline_compile(None, stage="reduce", argmax=False)
        with self.assertRaisesRegex(ValueError, "GPU"):
            make_head(torch.empty(1))


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class LMHeadGPUTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 1400 * 2**20:
            self.skipTest("requires BF16 and memory for a full LM head")
        self.w = torch.zeros((152064, 3584), device="cuda", dtype=torch.bfloat16)
        self.x = torch.ones((1, 1, 3584), device="cuda", dtype=torch.bfloat16)

    @torch.inference_mode()
    def test_order_rounding_ties_and_cached_launch(self):
        w = self.w
        w[0, 0], w[0, 16], w[0, 32] = 2**30, 1, -(2**30)
        w[1, 0], w[1, 1], w[1, 16] = 2**30, 1, -(2**30)
        w[2, 0], w[2, 1], w[2, 8] = 2**30, 1, -(2**30)
        # Rounding to BF16 creates ties within a tile and across tiles.
        w[4, 0], w[7, 0], w[7, 1] = 2, 2, 2**-8
        w[-1, -2], w[-1, -1] = 2, 2**-8
        expected = self.x.new_zeros((1, 1, 152064))
        expected[..., 1:3], expected[..., [4, 7, -1]] = 1, 2
        shifted = self.x.new_ones((1, 1, 3585))[..., 1:]
        for select in (True, False):
            op = make_head(w, argmax=select)
            for x in (self.x, self.x, shifted):
                logits, winner = op(x)
                self.assertTrue(torch.equal(logits.view(torch.int16), expected.view(torch.int16)))
                if select:
                    self.assertEqual(winner.shape, (1,))
                    self.assertEqual(winner.dtype, torch.long)
                    self.assertEqual(winner.item(), 4)
                else:
                    self.assertIsNone(winner)
            self.assertEqual(op.calls, 3)
        logits, winner = make_head(w, exclude=(4, 7))(self.x)
        self.assertTrue(torch.equal(logits, expected))
        self.assertEqual(winner.item(), 152063)
        for pack in (2, 4):
            logits, winner = make_head(w, tile=(16, 8, 4, 8, pack))(self.x)
            self.assertTrue(torch.equal(logits, expected))
            self.assertEqual(winner.item(), 4)

    @torch.inference_mode()
    def test_negative_scores_nan_infinity_and_mask(self):
        w = self.w
        op = make_head(w)
        w[:, 0] = -4
        w[-1, 0] = -1
        _, winner = op(self.x)
        self.assertEqual(winner.item(), 152063)
        w[0, 0], w[9, 0], w[-1, 0] = float("inf"), float("nan"), float("nan")
        for excluded in ((), (9,), (9, 152063)):
            logits, winner = make_head(w, exclude=excluded)(self.x)
            self.assertTrue(torch.isnan(logits[..., 9]).item())
            self.assertTrue(torch.isnan(logits[..., -1]).item())
            scores = logits.float().reshape(1, -1)
            scores[:, list(excluded)] = -torch.inf
            self.assertTrue(torch.equal(winner, scores.argmax(-1)))
        w[:, 0] = -torch.inf
        _, winner = op(self.x)
        self.assertEqual(winner.item(), 0)

    @torch.inference_mode()
    def test_history_repetition_penalty_eos_and_duplicates(self):
        w = self.w
        eos = (151645, 151643)
        op = make_head(w, tile=(16, 8, 4, 8, 2), history=True, exclude=eos)
        w[5, 0], w[7, 0], w[16, 0], w[40, 0] = 1, 1.03125, 1.0390625, -2
        w[eos[0], 0], w[eos[1], 0] = 16, 32
        seen = torch.zeros((1, 152064), dtype=torch.bool, device=w.device)
        for history in ([7], [7, 7, 40, eos[0]], [7] * 15 + [16], [7] * 1024 + [16, 40, 7]):
            ids = torch.tensor([history], device=w.device)
            seen.zero_().scatter_(1, ids, True)
            logits, partial = op._decode(self.x, seen)
            self.assertEqual(partial.dtype, torch.int32)
            self.assertEqual(logits[0, 0, eos[0]].item(), 16)
            scores = logits[:, 0].float()
            selected = scores.gather(1, ids)
            scores.scatter_(1, ids, torch.where(selected < 0, selected * 1.05, selected / 1.05))
            scores[:, list(eos)] = -torch.inf
            self.assertEqual(scores.argmax(-1).item(), 5 if 16 in history else 16)
            for _ in range(2):
                self.assertTrue(torch.equal(op.finish(partial, scores, ids), scores.argmax(-1)))
        self.assertEqual(op.calls, 4)
        self.assertEqual(op.finish.calls, 8)

    @torch.inference_mode()
    def test_history_ties_full_precision_nan_and_all_negative_infinity(self):
        w = self.w
        ids = torch.tensor([[15, 3, 15, 0, 3]], device=w.device)
        seen = torch.zeros(152064, dtype=torch.bool, device=w.device)
        seen[ids.flatten()] = True
        op = make_head(w, history=True)
        w[:, 0] = -torch.inf
        for unseen, first, last in (
            (-torch.inf, -torch.inf, -torch.inf),
            (-2.0, -2.0, -2.0),
            (1.0, 1.0, 1.0 + 2**-23),
            (1.0, 1.0 - 2**-24, 1.0),
            (float("nan"), float("nan"), float("nan")),
            (float("nan"), torch.inf, float("nan")),
            (torch.inf, -1.0, float("nan")),
        ):
            w[8, 0] = unseen
            logits, partial = op(self.x, seen)
            scores = logits[:, 0].float()
            scores[0, 3], scores[0, 15] = first, last
            self.assertTrue(torch.equal(op.finish(partial, scores, ids), scores.argmax(-1)))

    @torch.inference_mode()
    def test_history_guards(self):
        op = make_head(self.w, history=True)
        seen = torch.zeros(152064, dtype=torch.bool, device=self.w.device)
        for bad in (None, seen.byte(), seen[:-1], seen.cpu()):
            with self.assertRaisesRegex(ValueError, "seen"):
                op(self.x, bad)
        with self.assertRaisesRegex(ValueError, "seen"):
            make_head(self.w)(self.x, seen)
        logits, partial = op(self.x, seen)
        scores = logits[:, 0].float()
        ids = torch.tensor([[4]], device=self.w.device)
        for p, s, i in (
            (partial[:-1], scores, ids),
            (partial, scores.bfloat16(), ids),
            (partial, scores, ids.int()),
            (partial, scores, ids[:, :0]),
        ):
            with self.assertRaisesRegex(ValueError, "partial"):
                op.finish(p, s, i)
        self.assertEqual(op.finish.calls, 0)

    def test_guards(self):
        op = make_head(self.w)
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            op(self.x)
        with torch.inference_mode():
            for bad in (self.x.float(), self.x[0], self.x.cpu(), self.x[..., :1]):
                with self.assertRaises(ValueError):
                    op(bad)
            self.w.transpose_(0, 1)
            with self.assertRaisesRegex(ValueError, "unchanged"):
                op(self.x)
        self.assertEqual(op.calls, 0)
