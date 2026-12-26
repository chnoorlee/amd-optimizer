import unittest
from unittest.mock import patch

import torch
from torch import nn

from amd_optimizer.kernels import Config, reference
from amd_optimizer.model import AddNorm, SwiGLUBlock, fuse_add_norm


class GraphTests(unittest.TestCase):
    def test_both_outputs_and_weights_preserved(self):
        for module in (AddNorm(13), SwiGLUBlock(13, 24)):
            module.eval()
            x, residual = torch.randn(3, 13), torch.randn(3, 13)
            before = module(x, residual)
            graph = fuse_add_norm(module, Config(1, 4))
            with patch(
                "amd_optimizer.model.fused", side_effect=lambda *args: reference(*args[:-1])
            ) as f:
                after = graph(x, residual)
                f.assert_called_once()
            torch.testing.assert_close(after, before)
            torch.testing.assert_close(module(x, residual), before)
            self.assertEqual(list(module.state_dict()), list(graph.state_dict()))
            self.assertIs(graph.norm.weight, module.norm.weight)

    def test_unsupported_patterns(self):
        class Shared(AddNorm):
            def forward(self, x, residual):
                a, s = super().forward(x, residual)
                return self.norm(a), s

        class Scaled(AddNorm):
            def forward(self, x, residual):
                return self.norm(torch.add(x, residual, alpha=2))

        for model in (AddNorm(3), Shared(3).eval(), Scaled(3).eval(), nn.Identity().eval()):
            with self.assertRaises(ValueError):
                fuse_add_norm(model, Config(1, 4))
