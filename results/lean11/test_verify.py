"""Negative controls using in-memory fixtures from the v10 data format."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lean11 import verify as v11


def storage_fixture():
    return {
        "head": [{"side_rows": 8, "bytes": 886286336}],
        "gate": [{"side_rows": 0, "bytes": 220735492} for _ in range(28)],
        "down": [{"side_rows": 2, "bytes": 110419968} for _ in range(28)],
    }


def memory_fixture(mode):
    rows = {n: v11.packed.read(f"main_stock{n}.json")["cases"] for n in (1, 24, 48)}
    snap = dict(allocated=100, reserved=110, peak_allocated=100, peak_reserved=110)
    trials = []
    for i, task in enumerate(v11.base.TASKS):
        for n, cases in rows.items():
            row = cases[i]["custom"]
            if mode != "packed":
                row["restores"] = 84 if mode == "single" else 0
            if mode == "single" and task == "logs":
                row["prefill_down_calls"] = 28
            trials.append(dict(task=task, new_tokens=n, row=row, before=snap.copy(),
                               after=dict(snap, peak_allocated=115, peak_reserved=120)))
    return dict(custom=mode, long_down=mode == "single", memory=dict(setup=snap, trials=trials))


class VerifyTests(unittest.TestCase):
    def test_round_trip_and_restore_coverage(self):
        report = dict(checked=85, checked_bytes=2 * 3584 * (84 * 18944 + 152064),
                      long_gate=True, long_down=False, custom="single", pairs=1,
                      storage=storage_fixture())
        self.assertEqual(v11.check_storage(report), (True, False))
        for key in ("checked", "checked_bytes", "long_gate"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                v11.check_storage({**report, key: 0})
        case = dict(reference={"restores": 0}, replacement={"restores": 84},
                    samples=[dict(native={"restores": 0}, custom={"restores": 84})])
        v11.check_restores(case, report)
        case["samples"][0]["custom"]["restores"] = 83
        with self.assertRaisesRegex(ValueError, "restores"):
            v11.check_restores(case, report)
        stock = dict(native={"restores": 0}, custom={"restores": 0})
        v11.check_restores(stock, dict(custom="fast", pairs=-1))
        with self.assertRaisesRegex(ValueError, "restores"):
            v11.check_restores(stock, dict(custom="single", pairs=-1))

    def test_each_layer_accounts_for_rows_and_bytes(self):
        report = dict(checked=85, checked_bytes=12496404480, long_gate=True, long_down=True)
        for kind, field, value in (
            ("head", "side_rows", 7),
            ("down", "side_rows", 1),
            ("gate", "side_rows", 18945),
            ("gate", "side_rows", False),
            ("down", "side_rows", -2),
            ("gate", "bytes", 220735488),
            ("head", "bytes", 886286336.0),
        ):
            store = storage_fixture()
            store[kind][-1][field] = value
            with self.subTest(kind=kind, field=field), self.assertRaisesRegex(ValueError, field):
                v11.check_storage(dict(report, storage=store))
        store = storage_fixture()
        store["down"].pop()
        with self.assertRaisesRegex(ValueError, "down layers"):
            v11.check_storage(dict(report, storage=store))

    def test_memory_checks_every_row_against_stock(self):
        stock = v11.reference()
        for mode in ("single", "fast", "packed"):
            report = memory_fixture(mode)
            self.assertEqual(v11.check_memory(report, stock), 9)
            for trial in report["memory"]["trials"]:
                row = trial["row"]
                for field, value in (("ids", [1] * trial["new_tokens"]), ("text", "different")):
                    old, row[field] = row[field], value
                    with self.subTest(mode=mode, field=field), self.assertRaisesRegex(ValueError, "stock"):
                        v11.check_memory(report, stock)
                    row[field] = old

    def test_memory_rejects_partial_coverage_or_invalid_snapshots(self):
        stock = v11.reference()
        report = memory_fixture("single")
        for section, field, value in (
            ("before", "peak_allocated", 101),
            ("after", "peak_reserved", 114),
            ("after", "allocated", 0),
            ("row", "restores", 0),
            ("row", "prefill_down_calls", 0),
        ):
            changed = copy.deepcopy(report)
            changed["memory"]["trials"][-1][section][field] = value
            with self.subTest(section=section, field=field), self.assertRaises(ValueError):
                v11.check_memory(changed, stock)
        report["memory"]["trials"].pop()
        with self.assertRaises(ValueError):
            v11.check_memory(report, stock)

    def test_manifest_requires_both_cards_and_rounds(self):
        self.assertEqual(len(list(v11.jobs())), 18)
        jobs = v11.packed.read("jobs.json")
        jobs["replica"] = " ".join(j for j in jobs["replica"].split() if not j.endswith(",48b"))
        with patch.object(v11.packed, "read", return_value=jobs):
            with self.assertRaisesRegex(ValueError, "missing replica jobs"):
                list(v11.jobs())

    def test_down_calls_are_required_only_for_the_selected_shape(self):
        report = v11.packed.read("main_stock24.json")
        stock = v11.reference()
        report.update(custom="single", long_down=True)
        short, _, long = report["cases"]
        v11.base.exact(short, v11.counter_spec(report, 52), 52, stock)
        with self.assertRaisesRegex(ValueError, "prefill_down_calls"):
            v11.base.exact(long, v11.counter_spec(report, 2033), 2033, stock)
        long["custom"]["prefill_down_calls"] = 28
        v11.base.exact(long, v11.counter_spec(report, 2033), 2033, stock)
        report["long_down"] = False
        with self.assertRaisesRegex(ValueError, "prefill_down_calls"):
            v11.base.exact(long, v11.counter_spec(report, 2033), 2033, stock)

    def test_stock_checks_both_arms_even_if_they_match_each_other(self):
        report = v11.packed.read("replica_stock1.json")
        stock = v11.reference()
        report.update(custom="fast", long_down=False)
        spec = v11.counter_spec(report, 52)
        case = report["cases"][0]
        v11.base.exact(case, spec, 52, stock)
        for field in ("text", "ids", "logits_sha256"):
            changed = copy.deepcopy(case)
            if field == "logits_sha256":
                changed[field] = ["0" * 64] * 2
            else:
                for key in ("native", "custom"):
                    changed[key][field] = "different" if field == "text" else [1]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "stock"):
                v11.base.exact(changed, spec, 52, stock)

    def test_recompute_gate_and_pair_checks(self):
        report = v11.packed.read("main_24a.json")
        report.update(custom="single", long_down=True)
        spec = v11.counter_spec(report, 2033)
        case = report["cases"][2]
        for pair in case["samples"]:
            pair["custom"]["prefill_down_calls"] = 28
        v11.base.timing(case, spec, 2033, 2)
        failures = [
            (("meets_60",), not case["meets_60"]),
            (("timing", "ci_low_pct"), 99.99),
            (("samples", 0, "custom", "prefill_down_calls"), 0),
            (("samples", 0, "native", "matched"), False),
        ]
        for path, value in failures:
            changed = copy.deepcopy(case)
            item = changed
            for field in path[:-1]:
                item = item[field]
            item[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                v11.base.timing(changed, spec, 2033, 2)

    def test_duplicate_arm_rejected_across_reordered_pairs(self):
        case = v11.packed.read("main_24b.json")["cases"][0]
        seen = set()
        v11.check_fresh(case, seen)
        case["samples"].reverse()
        case["samples"][0]["native"]["total_ms"] += 1
        with self.assertRaisesRegex(ValueError, "copied custom"):
            v11.check_fresh(case, seen)


if __name__ == "__main__":
    unittest.main()
