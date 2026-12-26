import os
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from amd_optimizer.replay import GreedyGraph, _check_prompt, _choose, _quality, _run


class ReplayTests(unittest.TestCase):
    def test_nonfinite_or_different_logits_in_last_chunk_are_detected(self):
        ids = torch.zeros(1, 17, dtype=torch.long)
        expected = [torch.ones(1, 10)] * 17
        changed = [*expected[:16], torch.zeros(1, 10)]
        self.assertFalse(_quality((ids, changed), (ids, expected))["exact_logits"])
        changed[-1].fill_(float("inf"))
        self.assertFalse(_quality((ids, changed), (ids, expected))["finite"])

    def test_greedy_kv_and_exactness(self):
        calls = []

        def step(x, kv):
            calls.append((x.size(1), kv))
            return torch.tensor([[1.0, 2.0]]), (kv or 0) + 1

        result = _run(step, torch.tensor([[0, 1, 1]]), 3)
        self.assertEqual(calls, [(3, None), (1, 1), (1, 2)])
        self.assertEqual(result[0].tolist(), [[1, 1, 1]])
        self.assertTrue(_quality(result, result)["valid"])
        for changed in (1e-6, float("nan"), float("inf")):
            modified = (result[0], [x + changed for x in result[1]])
            self.assertFalse(_quality(modified, result)["valid"])
        self.assertFalse(_quality((1 - result[0], result[1]), result)["valid"])

    def test_selection_requires_eligible_guard_and_strict_gain(self):
        def record(latency, valid=True):
            return dict(guard=dict(valid=valid), calibration_ms=[latency, latency, 1])

        records = dict(eager=record(100), graph=record(97), tuned_graph=record(5, False))
        self.assertEqual(_choose(records, 0.03), "eager")
        records["graph"] = record(96)
        self.assertEqual(_choose(records, 0.03), "graph")
        records["tuned_graph"] = record(96)
        self.assertEqual(_choose(records, 0.03), "graph")
        records["eager"] = record(100, False)
        with self.assertRaises(RuntimeError):
            _choose(records, 0.03)

    def test_exact_prompt_contract(self):
        x = torch.tensor([[1, 2, 3, 4]])
        _check_prompt(x, x.shape, x.device)
        for invalid in (x[0], x[:, :2], x.repeat(2, 1), x.int(), x.repeat(1, 2)[:, ::2]):
            with self.assertRaises(ValueError):
                _check_prompt(invalid, x.shape, x.device)


class TinyCache(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen2", max_position_embeddings=32)
        self.embed = nn.Embedding(8, 8)
        with torch.no_grad():
            self.embed.weight.copy_(torch.eye(8))

    def forward(self, input_ids, past_key_values, **kwargs):
        return SimpleNamespace(logits=self.embed(input_ids), past_key_values=1)


@unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
@unittest.skipIf(
    os.environ.get("AMD_OPTIMIZER_TEST_MODE")
    in {"suite", "direct", "qwen", "demo", "eager", "chat"},
    "graph capture is optional for direct execution, tested in smoke and graph modes",
)
class ReplayGPU(unittest.TestCase):
    def test_multiple_prompts_independent_buffers_and_stream_guard(self):
        a = torch.tensor([[0, 1, 2]], device="cuda")
        b = torch.tensor([[2, 3, 4]], device="cuda")
        model = TinyCache().eval().cuda()
        backend = "rocm" if torch.version.hip else "cuda"
        with self.assertRaisesRegex(ValueError, "distinct"):
            GreedyGraph(model, a, a, new_tokens=3, backend=backend)
        graph = GreedyGraph(model, a, b, new_tokens=3, backend=backend)
        first = graph(a)
        second = graph(b)
        self.assertEqual(first.tolist(), [[2, 2, 2]])
        self.assertEqual(second.tolist(), [[4, 4, 4]])
        with self.assertRaises(ValueError):
            graph(a[:, 1:])
        with torch.cuda.stream(torch.cuda.Stream()), self.assertRaises(RuntimeError):
            graph(b)
        model.train()
        with self.assertRaises(RuntimeError):
            graph(a)
