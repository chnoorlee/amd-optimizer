import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import torch

from amd_optimizer import chat, eager


def samples():
    return [
        dict(
            prompt=i,
            first=first,
            native=dict(total_ms=100, ttft_ms=25, decode_tokens_s=40, matched=True),
            custom=dict(total_ms=80, ttft_ms=20, decode_tokens_s=50, matched=True),
        )
        for i, first in eager.schedule(12, 123)
    ]


class EagerTests(unittest.TestCase):
    def test_prompts(self):
        tokenizer = SimpleNamespace(encode=lambda s, **kw: list(s.encode()))
        a = eager.prompts(tokenizer, 256, 1)
        self.assertEqual([len(i) for i in a], [256] * 3)
        self.assertEqual(a, eager.prompts(tokenizer, 256, 1))
        self.assertNotEqual(a, eager.prompts(tokenizer, 256, 2))
        with self.assertRaises(ValueError):
            eager.prompts(tokenizer, 4, 1)
        with self.assertRaisesRegex(ValueError, "empty"):
            eager.prompts(SimpleNamespace(encode=lambda *a, **kw: []), 128, 1)

    def test_schedule(self):
        with self.assertRaises(ValueError):
            eager.schedule(10, 73)
        a = eager.schedule(18, 73)
        self.assertEqual(a, eager.schedule(18, 73))
        self.assertNotEqual(a, eager.schedule(18, 150))
        for i in range(3):
            for name in ("native", "custom"):
                self.assertEqual(a.count((i, name)), 3)

    def test_gate(self):
        quality = [dict(valid=True, logits=dict(max_abs=0)) for _ in range(3)]
        rows = samples()
        self.assertTrue(eager.analyze(quality, rows)["accepted"])
        quality[0]["logits"]["max_abs"] = 0.001
        self.assertFalse(eager.analyze(quality, rows)["exact_logits"])
        quality[0]["valid"] = False
        self.assertFalse(eager.analyze(quality, rows)["accepted"])
        quality[0]["valid"] = True
        for row in rows:
            if row["prompt"] == 2:
                row["custom"]["total_ms"] = 105
        self.assertFalse(eager.analyze(quality, rows)["accepted"])
        rows = samples()
        rows[0]["native"]["matched"] = False
        self.assertFalse(eager.analyze(quality, rows)["accepted"])

    def test_missing_hook_or_restoration(self):
        ops = SimpleNamespace(
            activate=nullcontext,
            rope=SimpleNamespace(calls=0),
            slots=[1],
            norms=[],
            restored=lambda: True,
        )
        with patch.object(eager, "_time", return_value={"matched": True}):
            with self.assertRaises(RuntimeError):
                eager._checked_time(None, None, 8, None, ops, "custom")
            ops.restored = lambda: False
            with self.assertRaises(RuntimeError):
                eager._checked_time(None, None, 8, None, ops, "native")

    def test_capture_rejected(self):
        with (
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            self.assertRaisesRegex(RuntimeError, "capture"),
        ):
            eager._time(None, None, 2, None)

    def test_chat_verifies_timed_text_and_raw_logits(self):
        def simulate(error):
            def run(text, custom, *, inspect=False):
                row = dict(total_ms=80 if custom else 100, ids=[1, 2], text="ok", input_length=42)
                if inspect:
                    scores = torch.ones(2, 3)
                    if custom and error == "scores":
                        scores[0, 0] -= 0.001
                    return row, scores
                if custom and error:
                    if error == "text":
                        row["text"] = "changed"
                    if error == "ids":
                        row["ids"] = [1, 3]
                return row

            with redirect_stdout(StringIO()):
                return chat._case(run, "test", "hello", 12, 42)

        self.assertTrue(simulate(None)["accepted"])
        for error in ("text", "ids", "scores"):
            self.assertFalse(simulate(error)["accepted"])
