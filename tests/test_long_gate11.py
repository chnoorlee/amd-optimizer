"""Check the long Gate-Up kernel geometry, input contract and measured trials."""

import hashlib
import itertools
import json
import statistics
import unittest
from collections import Counter
from pathlib import Path

import torch

from amd_optimizer import long_gate11


class TestLongGate(unittest.TestCase):
    def test_full_grid_and_m_tail(self):
        a, b, _, _, group = long_gate11.TILE
        self.assertEqual(2048 % (group * a), 0)
        self.assertEqual(18944 % b, 0)
        self.assertLess(2048 - a, 2033)
        rows, cols = 2048 // a, 18944 // b
        visited = {(pid // (group * cols) * group + pid % group, pid // group % cols)
                   for pid in range(rows * cols)}
        self.assertEqual(visited, set(itertools.product(range(rows), range(cols))))

    @torch.inference_mode()
    def test_rejects_unsupported_inputs(self):
        weight = torch.empty(18944, 3584, dtype=torch.bfloat16, device="meta")
        for shape in ((1, 64, 3584), (2, 2033, 3584), (1, 2033, 3584)):
            with self.assertRaisesRegex(ValueError, "aligned BF16"):
                long_gate11.gate_up(weight.new_empty(shape), weight, weight)

    def test_recorded_microbenchmarks(self):
        source = Path(long_gate11.__file__).read_bytes()
        directory = Path(__file__).resolve().parents[1] / "results" / "lean11"
        methods = ("previous", "reference", "candidate")
        expected = Counter({keys: 4 for keys in itertools.permutations(methods)})
        variants = {
            "gate": long_gate11.TILE,
            "gate_tuning_2stages": (64, 64, 4, 2, 32),
            "gate_tuning_3stages": (64, 64, 4, 3, 32),
        }
        for label, tile in variants.items():
            with self.subTest(label=label):
                data = json.loads((directory / f"{label}.json").read_text(encoding="utf-8"))
                tested = source.replace(f"TILE = {long_gate11.TILE}".encode(),
                                        f"TILE = {tile}".encode())
                self.assertEqual(data["source_sha256"], hashlib.sha256(tested).hexdigest())
                self.assertEqual(tuple(data["tile"]), tile)
                self.assertIs(data["graph"], False)
                checks = data["bitwise_checks"]
                self.assertEqual([c["scale"] for c in checks], [0.125, 1., 8.])
                for check in checks:
                    self.assertEqual(check["mismatches"], {"previous": 0, "candidate": 0})
                rows = data["pairs_us"]
                self.assertEqual(Counter(tuple(row) for row in rows), expected)
                for key in methods:
                    self.assertTrue(all(row[key] > 0 for row in rows))
                    self.assertEqual(statistics.median(row[key] for row in rows),
                                     data["median_us"][key])
                for key in ("previous", "reference"):
                    gain = statistics.median(100 * (1 - row["candidate"] / row[key])
                                             for row in rows)
                    self.assertEqual(gain, data["paired_reduction_pct"][key])
