import unittest
from copy import deepcopy

from amd_optimizer.eager import analyze, schedule
from amd_optimizer.eager_audit import verify


def example():
    protocol = dict(
        revision=1,
        graph=False,
        compile=False,
        attention="sdpa",
        batch=1,
        cache="dynamic",
        precision="bf16",
        variant="exact_mean",
        new_tokens=2,
        lengths=[128],
        panel=1,
        seed=73,
        pairs=12,
        prompts=3,
        warmup=1,
        synchronized_ttft=True,
    )
    quality = [
        dict(
            valid=True,
            logits=dict(valid=True, max_relative_l2=0.0, max_peak_ratio=0.0, max_abs=0.0),
            greedy_ids=[2, 3],
            greedy_matches=2,
            greedy_agreement=1.0,
        )
        for _ in range(3)
    ]
    rows = [
        dict(
            prompt=i,
            first=name,
            native=dict(
                total_ms=100,
                ttft_ms=50,
                decode_tokens_s=20.0,
                matched=True,
                rope_calls=0,
                norm_calls=0,
            ),
            custom=dict(
                total_ms=80,
                ttft_ms=40,
                decode_tokens_s=25.0,
                matched=True,
                rope_calls=56,
                norm_calls=114,
            ),
        )
        for i, name in schedule(12, 201)
    ]
    case = dict(
        length=128,
        input_ids=[[i] * 128 for i in range(3)],
        native_ids=[[2, 3] for _ in range(3)],
        quality=quality,
        samples=rows,
        restored=True,
        **analyze(quality, rows),
    )
    return dict(
        mode="qwen2_eager_pairs",
        complete=True,
        all_accepted=True,
        protocol=protocol,
        device=dict(backend="cuda"),
        model=dict(layers=28, weights_sha256="a" * 64, config_sha256="b" * 64),
        cases=[case],
    )


class EagerAuditTests(unittest.TestCase):
    def test_accept_and_documented_rejection(self):
        report = example()
        self.assertTrue(verify(report))
        case = report["cases"][0]
        case["samples"][2]["custom"]["matched"] = False
        with self.assertRaises(ValueError):
            verify(report)
        case.update(analyze(case["quality"], case["samples"]))
        report["all_accepted"] = False
        self.assertFalse(verify(report))

    def test_detect_inconsistent_records(self):
        baseline = example()
        for field, value in (
            (("complete",), False),
            (("protocol", "graph"), True),
            (("protocol", "compile"), True),
            (("protocol", "lengths"), [128, 512]),
            (("cases", 0, "native_ids", 0, 0), 12),
            (("cases", 0, "quality", 0, "logits", "max_relative_l2"), 0.04),
            (("cases", 0, "samples", 0, "prompt"), -1),
            (("cases", 0, "samples", 1, "custom", "norm_calls"), 0),
            (("cases", 0, "samples", 2, "native", "rope_calls"), 56),
            (("cases", 0, "samples", 3, "native", "total_ms"), 200),
            (("cases", 0, "timing", "median_gain_pct"), 42.0),
            (("all_accepted",), False),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                report = deepcopy(baseline)
                entry = report
                for key in field[:-1]:
                    entry = entry[key]
                entry[field[-1]] = value
                verify(report)
