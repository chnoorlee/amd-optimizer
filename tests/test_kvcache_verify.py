"""Reject incomplete reports or an unsafe selection of the cached arm."""
import copy
import importlib.util
from types import SimpleNamespace
import unittest

from tools.kvcache.run import GROUPS, trial
from tools.kvcache.verify import verify


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Inter-op threads can only be configured once per process.
        import torch
        from unittest.mock import patch
        from tools.kvcache.run import prepare

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        with patch.object(torch, "set_num_interop_threads"):
            model, decode, m = prepare(SimpleNamespace(device="cpu", repeats=1, last_only=False))
        cls.report = dict(schema="kvcache-checked-v1", meta=m,
                          trials=[trial(model, decode, m, g, trace)
                                  for trace in (True, False) for g in GROUPS])

    def test_aggregates_and_bank_after_guard(self):
        out = verify(self.report)
        self.assertEqual(out["cold"]["total"], 2)
        ext = self.report["trials"][1]["turn"]
        self.assertEqual(out["extension"]["reuse"]["kept_after_check_bytes"],
                         0 if ext["fallback"] else ext["reuse"]["bank_after"]["live_bytes"])

    def test_rejected_timing_not_in_pairs(self):
        report = copy.deepcopy(self.report)
        # Force a logit-only mismatch in the untraced cold sample.
        t = report["trials"][4]["turn"]
        t["reuse"]["logits_sha256"][0] = "0"*64
        t["comparison"].update(exact=False, differing_logits_in_common_steps=1,
                               first_logit=dict(step=0, vocab_index=0,
                                                full_bits=[0, 0], reuse_bits=[0, 128]))
        t.update(selected="full", fallback="divergence")
        out = verify(report)["cold"]
        self.assertEqual(out["exact_timing_pairs"], 0)
        for arm in ("full", "reuse"):
            self.assertGreater(out[arm]["observed"]["ttft_ms"], 0)
            self.assertIsNone(out[arm]["exact_pairs"]["ttft_ms"])

    def test_inconsistent_reference_or_bank(self):
        for key in ("history", "hashes", "text", "peak"):
            with self.subTest(key=key):
                report = copy.deepcopy(self.report)
                t = report["trials"][1]["turn"]
                if key == "history":
                    for field in ("bank_entry", "bank_before", "bank_after"):
                        t["reuse"][field]["copied_bytes"] += 1
                elif key == "peak":
                    t["reuse"]["bank_after"]["peak_bytes"] += 1
                else:
                    for arm in ("full", "reuse"):
                        a = report["trials"][4]["turn"][arm]
                        if key == "hashes":
                            a["logits_sha256"][0] = "b"*64
                        else:
                            a["text"] += "x"
                with self.assertRaises(ValueError):
                    verify(report)

    def test_missing_trial_or_corrupt_layer(self):
        report = copy.deepcopy(self.report)
        report["trials"].pop()
        with self.assertRaises(ValueError):
            verify(report)
        report = copy.deepcopy(self.report)
        report["trials"][2]["turn"]["reuse"]["dynamic"]["events"][1]["new"]["key"]["shape"][2] = 0
        with self.assertRaises(ValueError):
            verify(report)

    def test_reject_tampered_logits_text_or_selection(self):
        for key in ("text", "ids", "logits_sha256", "selected", "ttft_ms", "prompt"):
            with self.subTest(key=key):
                report = copy.deepcopy(self.report)
                turn = report["trials"][4]["turn"]
                a = turn["reuse"]
                if key == "text":
                    a["text"] += "x"
                elif key == "ids":
                    a["ids"][0] ^= 1
                elif key == "logits_sha256":
                    a[key][0] = "a"*64
                elif key == "selected":
                    turn[key] = "full"
                elif key == "prompt":
                    turn["prompt"][0] += 1
                else:
                    a[key] = float("nan")
                with self.assertRaises(ValueError):
                    verify(report)
