import unittest

from amd_optimizer.paired import summarize


def pairs(custom):
    return [
        dict(native=100, custom=ms, first="custom" if i % 2 else "native")
        for i, ms in enumerate(custom)
    ]


class PairedTests(unittest.TestCase):
    def test_gain_and_balanced_orders(self):
        for count in (10, 11):
            result = summarize(pairs([90] * count))
            self.assertTrue(result["stable"])
            self.assertEqual(result["count"], count)
            self.assertEqual(result["wins"], count)
            self.assertEqual(result["native_ms"], 100)
            self.assertEqual(result["custom_ms"], 90)
            for key, value in result.items():
                if key.endswith("_pct"):
                    self.assertEqual(value, 10)

    def test_pilot_and_missing_order(self):
        result = summarize(pairs([90]))
        self.assertIsNone(result["custom_first_gain_pct"])
        self.assertFalse(result["stable"])
        self.assertFalse(summarize(pairs([90] * 9))["stable"])
        unbalanced = pairs([90] * 10)
        unbalanced[0]["first"] = "custom"
        self.assertFalse(summarize(unbalanced)["stable"])

    def test_ties_losses_and_uncertainty(self):
        data = pairs([90, 90, 90, 90, 90, 90, 100, 111, 108, 108])
        result = summarize(data)
        self.assertEqual(result, summarize(data[::-1]))
        self.assertEqual(result["wins"], 6)
        self.assertEqual(result["median_gain_pct"], 10)
        self.assertLess(result["ci_low_pct"], 0)
        self.assertFalse(result["stable"])

    def test_strict_threshold_and_distinct_estimators(self):
        self.assertFalse(summarize(pairs([97] * 10))["stable"])
        data = pairs([90, 90, 90, 90, 96, 101, 180, 180, 180, 180])
        for pair in data[-4:]:
            pair["native"] = 200
        result = summarize(data)
        self.assertEqual(result["median_gain_pct"], 10)
        self.assertAlmostEqual(result["median_ratio_gain_pct"], 1.5)
        self.assertFalse(result["stable"])

    def test_order_effect_even_with_positive_interval(self):
        data = pairs([90, 100] * 11 + [90, 90] * 9)
        result = summarize(data)
        self.assertGreater(result["ci_low_pct"], 0)
        self.assertEqual(result["custom_first_gain_pct"], 0)
        self.assertFalse(result["stable"])

    def test_reject_invalid(self):
        for bad in [[], None, [None], [{}], [dict(native=10, first="native")]]:
            with self.subTest(data=bad), self.assertRaises(ValueError):
                summarize(bad)
        for key in ("native", "custom", "first"):
            for invalid in [True, -1, 0, float("nan"), float("inf"), "x", None]:
                data = pairs([90])
                data[0][key] = invalid
                with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                    summarize(data)
