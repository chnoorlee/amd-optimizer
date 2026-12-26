import unittest

from amd_optimizer.search import next_index


class SearchTests(unittest.TestCase):
    line = [(float(i),) for i in range(5)]

    def test_initial_points_spread_out_and_skip_failures(self):
        self.assertEqual(next_index(self.line, {}, set()), 2)
        self.assertEqual(next_index(self.line, {2: 1.0}, set()), 0)
        self.assertEqual(next_index(self.line, {2: 1.0}, {0}), 4)
        self.assertEqual(next_index(self.line, {2: 1.0, 4: 1.1}, {0}), 1)

    def test_measured_latency_changes_next_trial(self):
        left_fast = {0: 1.0, 2: 2.0, 4: 4.0}
        right_fast = {0: 4.0, 2: 2.0, 4: 1.0}
        self.assertEqual(next_index(self.line, left_fast, set()), 1)
        self.assertEqual(next_index(self.line, right_fast, set()), 3)
        self.assertEqual(next_index(self.line, left_fast, {1}), 3)
        rescaled = {i: t * 1000 for i, t in reversed(left_fast.items())}
        self.assertEqual(next_index(self.line, rescaled, set()), 1)

    def test_deterministic_coverage_with_flat_latencies_and_duplicate_rows(self):
        features = [(float(i // 2), float(i % 2), 4.0) for i in range(8)]
        features += [features[0]] * 3

        def sequence():
            seen, failed = {}, {2, 5}
            for _ in range(len(features) - len(failed)):
                i = next_index(features, seen, failed)
                self.assertIsInstance(i, int)
                self.assertNotIn(i, seen.keys() | failed)
                seen[i] = 3.0
            self.assertIsNone(next_index(features, seen, failed))
            return list(seen)

        self.assertEqual(sequence(), sequence())
        self.assertIsNone(next_index([], {}, set()))
        self.assertIsNone(next_index([(1.0,)], {}, {0}))

    def test_invalid_inputs(self):
        for t in [0.0, -1.0, float("inf"), float("nan")]:
            with self.subTest(t=t), self.assertRaises(ValueError):
                next_index(self.line, {0: t}, set())
        for observed, failed in [({-1: 1.0}, set()), ({}, {5}), ({1: 1.0}, {1})]:
            with self.subTest(observed=observed, failed=failed), self.assertRaises(ValueError):
                next_index(self.line, observed, failed)
        for features in [[()], [(float("nan"),)], [(1.0,), (2.0, 3.0)]]:
            with self.subTest(features=features), self.assertRaises(ValueError):
                next_index(features, {}, set())
