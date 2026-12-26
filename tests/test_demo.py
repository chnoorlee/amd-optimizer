import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from amd_optimizer import demo
from amd_optimizer.model import AddNorm, SwiGLUBlock


class DemoTests(unittest.TestCase):
    def test_baseline_keeps_its_original_children(self):
        model = demo.FeedForward(SwiGLUBlock(8, 16), AddNorm(8)).eval()
        baseline = demo.FeedForward(model.block, model.final).eval()
        x, residual = torch.randn(2, 3, 8).unbind()
        expected = baseline(x, residual)
        self.assertEqual(expected.shape, x.shape)
        torch.testing.assert_close(model(x, residual), expected)
        model.final = nn.Identity()
        torch.testing.assert_close(baseline(x, residual), expected)

    def test_exit_status_checks_holdout_and_restoration_and_writes_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "output.json")
            for restored, valid, status in ((False, True, 1), (True, False, 1), (True, True, 0)):
                report = dict(
                    selected="optimized",
                    applied=["block"],
                    layers={"block": {"selected": "combined"}},
                    ranking=[{"name": "block", "median_us": 1}],
                    restored=restored,
                    heldout={
                        "native": {"valid": True, "median_us": 2},
                        "selected": {"valid": valid, "median_us": 1},
                    },
                )
                with (
                    patch("sys.argv", ["demo", "--out", str(path)]),
                    patch.object(demo, "benchmark", return_value=report) as run,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(demo.main(), status)
                    run.assert_called_once_with("rocm")
                self.assertEqual(json.loads(path.read_bytes()), report)
