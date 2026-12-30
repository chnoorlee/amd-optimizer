"""Synthetic records only. No model or device needed to audit the paired report."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.kvcache.turn_report import main, verify as audit


def verify(*data):
    return audit(*data, synthetic=True)


def fixture(device="cpu"):
    meta = dict(protocol="fixture", device=device, model="fixture", weights="a" * 64, config_sha256="b" * 64,
                template="raw", hardware="fixture", torch="test", transformers="test",
                vocab=32, layers=2, heads=2, head_dim=8, eos=[31], max_length=16)
    trials = []
    for i, (a, b) in enumerate(((1, 3), (10, 4), (11, 12))):
        order = ["reuse", "full"] if i % 2 else ["full", "reuse"]
        full = dict(ids=[5, 6], text="ab", logits=["c" * 64, "d" * 64],
                    kv=[["e" * 64] * 4, ["f" * 64] * 4], ttft_ms=a, wall_ms=a+1,
                    peak_bytes=None if device == "cpu" else 8192, retained_bytes=0)
        reuse = dict(deepcopy(full), ttft_ms=b, wall_ms=b+1, retained_bytes=256,
                     peak_bytes=None if device == "cpu" else 7168)
        trials.append(dict(order=order, full=full, reuse=reuse, selected="reuse"))
    case = dict(name="append", prefix=[1, 2], prompt=[1, 2, 3], hit=2, limit=2, trials=trials)
    native = dict(mode="native", meta=meta, repeats=3, cases=[case])
    return native, dict(deepcopy(native), mode="compact")


class TurnReportTests(unittest.TestCase):
    def test_paired_median_and_memory_units(self):
        for device, delta in (("cpu", None), ("cuda:0", -1024)):
            report = verify(*fixture(device))
            self.assertEqual(report["scope"], "system_only")
            self.assertTrue(report["all_exact"])
            stats = report["cases"]["append"]["compact"]["observed"]
            self.assertEqual(stats["full"]["ttft_ms"], 10)
            self.assertEqual(stats["reuse"]["ttft_ms"], 4)
            self.assertEqual(stats["reuse_minus_full"],
                             dict(ttft_ms=1, wall_ms=1, peak_bytes=delta, retained_bytes=256))

    def test_mismatch_and_fallback_are_retained(self):
        native, compact = fixture()
        trials = native["cases"][0]["trials"]
        trials[0]["reuse"]["kv"][1][3] = "0" * 64
        trials[1]["reuse"].update(ids=[31], text="z", logits=["1" * 64],
                                  kv=trials[1]["reuse"]["kv"][:1])
        for trial in trials[:2]:
            trial["selected"] = "full"
        report = verify(native, compact)
        result = report["cases"]["append"]["native"]
        self.assertFalse(report["all_exact"])
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["matched"], dict(ids=2, text=2, logits=2, kv=1))
        self.assertEqual(result["first"]["kv"], dict(trial=0, index=1, layer=1, tensor="V"))
        self.assertEqual(result["first"]["logits"], dict(trial=1, index=0))
        self.assertEqual(result["pairs"][1]["differences"]["kv"], dict(index=1))
        self.assertEqual(result["pairs"][1]["reuse_minus_full"]["ttft_ms"], -6)
        self.assertEqual(result["strict_rate"], 1/3)
        self.assertEqual(report["totals"]["native"]["strict_hit_pairs"], 1)
        self.assertEqual(report["cases"]["append"]["compact"]["status"], "exact_hit")
        trials[0]["selected"] = "reuse"
        with self.assertRaisesRegex(ValueError, "selection"):
            verify(native, compact)

    def test_zero_hits_are_controls(self):
        for prefix in ([], [1, 9], [9], [1, 2, 3], [1, 2, 3, 4]):
            data = fixture()
            for record in data:
                case = record["cases"][0]
                case.update(prefix=prefix, hit=0)
                for trial in case["trials"]:
                    trial["selected"] = "full"
            report = verify(*data)
            self.assertTrue(report["all_exact"])
            self.assertEqual(report["totals"]["native"]["hit_pairs"], 0)
            self.assertEqual(report["cases"]["append"]["native"]["status"], "no_hit")

    def test_full_must_match_across_modes_and_repeats(self):
        for mode, i in ((0, 1), (1, 0), (1, 2)):
            data = fixture()
            data[mode]["cases"][0]["trials"][i]["full"]["kv"][0][0] = "9" * 64
            with self.assertRaisesRegex(ValueError, "reference drift"):
                verify(*data)

    def test_reject_impossible_peak(self):
        data = fixture("cuda:0")
        data[0]["cases"][0]["trials"][0]["reuse"]["peak_bytes"] = 255
        with self.assertRaisesRegex(ValueError, "memory"):
            verify(*data)

    def test_invalid_inputs(self):
        for edit in (
            lambda d, c, t: d["meta"].update(hardware="other"),
            lambda d, c, t: d["cases"].append(c),
            lambda d, c, t: c.update(hit=1),
            lambda d, c, t: c.update(prompt=[1, 2, 4]),
            lambda d, c, t: c["trials"].pop(),
            lambda d, c, t: t.update(order=["reuse", "full"]),
            lambda d, c, t: t["reuse"].update(ttft_ms=float("nan")),
            lambda d, c, t: t["reuse"].update(peak_bytes=0),
            lambda d, c, t: t["reuse"]["kv"][0].pop(),
            lambda d, c, t: t["reuse"].update(logits=["bad"] * 2),
            lambda d, c, t: t["reuse"].update(ids=[31, 5]),
        ):
            native, compact = fixture()
            case = compact["cases"][0]
            edit(compact, case, case["trials"][0])
            with self.assertRaises(ValueError):
                verify(native, compact)

    def test_protocol_is_required(self):
        data = fixture()
        for record in data:
            del record["meta"]["protocol"]
        with self.assertRaisesRegex(ValueError, "protocol"):
            audit(*data)

    def test_cli_prints_rejection_before_strict_exit(self):
        data = fixture()
        for record in data:
            record["meta"].update(protocol="tail-v1", model="tiny-qwen2-seed13", seed=[3, 4, 5, 7],
                                  vocab=128, max_length=128, eos=[],
                                  template="raw-ids:one-codepoint-per-id-U+4E00",
                                  extra=[9], prior_id=5, prior_hashes=["f"*64]*5, limit=2,
                                  dtype="bfloat16", graph=False, attention="sdpa", threads=1,
                                  hits_only=True)
            single = record["cases"][0]
            single.update(name="single", prefix=[3, 4, 5, 7], prompt=[3, 4, 5, 7, 5], hit=4)
            multi = deepcopy(single)
            multi.update(name="multi", prompt=[3, 4, 5, 7, 5, 9])
            record["cases"].append(multi)
            for case in record["cases"]:
                for pair in case["trials"]:
                    for side in ("full", "reuse"):
                        pair[side].update(decode_ms=[0.5], retained_bytes=128*(len(case["prompt"])+1))
        trial = data[1]["cases"][0]["trials"][0]
        trial["reuse"]["logits"][0] = "0" * 64
        trial["selected"] = "full"
        with TemporaryDirectory() as root:
            paths = [str(Path(root) / d["mode"]) for d in data]
            for path, record in zip(paths, data):
                Path(path).write_text(json.dumps(record), encoding="utf-8")
            for flags, code in (([], 0), (["--require-exact"], 1)):
                with redirect_stdout(StringIO()) as out:
                    self.assertEqual(main(paths + flags), code)
                self.assertFalse(json.loads(out.getvalue())["all_exact"])


if __name__ == "__main__":
    unittest.main()
