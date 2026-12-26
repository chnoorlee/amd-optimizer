import json
import unittest
from unittest.mock import patch

import torch
from torch import nn

from amd_optimizer import pipeline
from amd_optimizer.layers import CausalAttention
from amd_optimizer.model import AddNorm, SwiGLUBlock


class Event:
    """A deterministic clock to test aggregation and cleanup without a GPU."""

    def __init__(self, enable_timing):
        self.recorded = False

    def record(self):
        self.recorded = True

    def elapsed_time(self, other):
        assert self.recorded and other.recorded
        return 0.01


class Repeated(nn.Module):
    def __init__(self):
        super().__init__()
        self.repeat = nn.Linear(4, 4, bias=False)
        self.mixed = nn.Linear(4, 4, bias=False)
        self.single = nn.Linear(4, 4, bias=False)
        self.unused = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        self.mixed(x[:1])
        return self.single(self.mixed(self.repeat(self.repeat(x))))


def fixture():
    return dict(
        protocol=dict(
            top_k=1,
            budget=2,
            min_gain=0.03,
            profile_rounds=3,
            repeats=1,
            rounds=3,
            graph=False,
            seed=73,
        ),
        device=dict(backend="rocm"),
        selected="native",
        layers={},
        measurements={},
        applied=[],
    )


class PipelineTests(unittest.TestCase):
    def test_outermost_only_and_exclude_aliases(self):
        shared = nn.Linear(4, 4, bias=False)
        model = nn.Sequential(
            shared,
            shared,
            SwiGLUBlock(4, 8),
            nn.Linear(4, 4),
            nn.Softmax(0),
            nn.Softmax(-1),
            AddNorm(4),
            CausalAttention(),
            nn.Linear(4, 6, bias=False),
        )
        self.assertEqual(list(pipeline._targets(model)), ["2", "5", "6", "7", "8"])

    def test_rank_and_clean_up_hooks(self):
        model = Repeated().eval()
        inputs = (torch.randn(3, 4),)
        with patch("torch.cuda.Event", Event), patch("torch.cuda.synchronize"):
            ranking, _ = pipeline._rank(model, inputs, pipeline._targets(model), 3)
            with self.assertRaises(RuntimeError):
                pipeline._rank(model, (torch.randn(3, 5),), pipeline._targets(model), 3)
        self.assertEqual([r["median_us"] for r in ranking], [20, 20, 10, 0])
        self.assertEqual(ranking[0]["calls"], [2, 2, 2])
        self.assertIsNone(ranking[0]["skipped"])
        self.assertEqual(ranking[1]["skipped"], "dynamic_calls_or_layouts")
        self.assertEqual(ranking[-1]["skipped"], "not_called")
        for layer in model.modules():
            self.assertFalse(layer._forward_hooks or layer._forward_pre_hooks)

    def test_dispatch_and_restore_after_partial_install(self):
        model = nn.Sequential(nn.Sequential(nn.Identity())).eval()
        original = model[0][0]
        x = torch.randn(4, 4)
        proposal = pipeline._Dispatch(original, nn.ReLU(), pipeline._signature((x,)))
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with pipeline._installed(model, {"0.0": proposal}):
                torch.testing.assert_close(model(x), x.relu())
                self.assertIs(model(x.T)._base, x)
                self.assertTrue(torch.equal(model(x[:1]), x[:1]))
                self.assertIs(model[0][0](input=x), x)
                raise RuntimeError("abort")
        self.assertIs(model[0][0], original)
        with self.assertRaises(AttributeError):
            with pipeline._installed(model, {"0.0": proposal, "missing": proposal}):
                self.fail("missing path accepted")
        self.assertIs(model[0][0], original)

    @torch.inference_mode()
    def test_parent_validation_and_latency_gate(self):
        model = Repeated().half().eval()
        original = model.repeat
        args = (torch.rand(3, 4).half(),)
        validation = (torch.rand(3, 4).half(),)

        def trial(proposal, time_us, selected):
            report = fixture()

            def clock(fn, protocol):
                return 100 if model.repeat is original else time_us

            with (
                patch("torch.cuda.Event", Event),
                patch("torch.cuda.synchronize"),
                patch("amd_optimizer.pipeline.sample", side_effect=clock),
                patch(
                    "amd_optimizer.pipeline.optimize",
                    return_value=(proposal, dict(selected=selected)),
                ) as tune,
            ):
                changes = pipeline._plan(model, args, validation, report, None)
            tune.assert_called_once()
            self.assertIs(tune.call_args.args[0], original)
            torch.testing.assert_close(tune.call_args.args[1][0], args[0])
            self.assertIs(model.repeat, original)
            json.dumps(report, allow_nan=False)
            return changes, report

        changes, result = trial(original, 1, "native")
        self.assertEqual(changes, {})
        self.assertEqual(result["reason"], "no_proposals")
        changes, result = trial(nn.Identity(), 1, "triton")
        self.assertEqual(changes, {})
        self.assertEqual(result["reason"], "validation_failed")
        changes, result = trial(original, 97, "compile")
        self.assertEqual(changes, {})
        self.assertEqual(result["reason"], "insufficient_gain")
        changes, result = trial(original, 96, "compile")
        self.assertEqual(list(changes), ["repeat"])
        self.assertEqual(result["selected"], "optimized")
        self.assertEqual(result["measurements"]["native"]["samples_us"], [100] * 3)

    def test_validation_must_exercise_proposal(self):
        model = nn.Sequential(nn.Identity()).eval()
        x = torch.rand(3, 4).half()
        replacement = pipeline._Dispatch(model[0], nn.Identity(), pipeline._signature((x,)))
        for inputs, count in [((x,), 2), ((x[:1],), 1)]:
            results = pipeline._compare(
                model, inputs, {"0": replacement}, {"0": count}, fixture()["protocol"]
            )
            self.assertFalse(results["optimized"]["valid"])
            self.assertFalse(replacement._forward_pre_hooks)
            self.assertIs(model[0], replacement.original)

    def test_reject_training_layout_and_cpu(self):
        model = nn.Sequential(nn.Linear(4, 4, bias=False))
        x = torch.rand(3, 4)
        for module, validation, reason in [
            (model, x, "eval"),
            (nn.Identity().eval(), x.T, "matching"),
            (nn.Identity().eval(), x + 1, "GPU"),
        ]:
            with self.assertRaisesRegex(ValueError, reason):
                with pipeline.optimize_model(module, (x,), (validation,)):
                    self.fail("invalid request accepted")


@unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
class PipelineGPU(unittest.TestCase):
    def test_profile_and_calibrate_two_layers(self):
        backend = "rocm" if torch.version.hip else "cuda"
        model = nn.Sequential(nn.Linear(64, 96, bias=False), nn.Softmax(-1)).half().cuda().eval()
        originals = list(model)
        x, validation = torch.randn(2, 8, 64, device="cuda", dtype=torch.float16).unbind()
        with torch.inference_mode():
            expected = model(validation)
        with self.assertRaisesRegex(RuntimeError, "user abort"):
            with pipeline.optimize_model(
                model, (x,), (validation,), backend=backend, top_k=2, budget=2
            ) as (optimized, report):
                self.assertIs(optimized, model)
                self.assertTrue(torch.is_inference_mode_enabled())
                self.assertEqual(set(report["layers"]), {"0", "1"})
                for record in report["layers"].values():
                    self.assertIn("selected", record)
                self.assertEqual(
                    set(report["applied"]),
                    {str(i) for i, original in enumerate(originals) if model[i] is not original},
                )
                from amd_optimizer.bench import check

                self.assertTrue(check(optimized(validation), expected)["valid"])
                json.dumps(report, allow_nan=False)
                raise RuntimeError("user abort")
        self.assertEqual(list(model), originals)
        with self.assertRaisesRegex(ValueError, "distinct"):
            with pipeline.optimize_model(model, (x,), (x.clone(),), backend=backend):
                self.fail("identical validation data accepted")
