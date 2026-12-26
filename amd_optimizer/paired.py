"""Order-aware comparisons for matched, end-to-end request timings."""

import math
import random
from statistics import median, quantiles


def _gain(native, custom):
    # Subtract before dividing so that a 100 -> 97 ms change stays exactly 3%.
    gain = ((native - custom) / native) * 100
    if not math.isfinite(gain):
        raise ValueError("non-finite latency gain")
    return gain


def summarize(samples):
    """Summarize one workload. Validate numerical equivalence separately.

    The interval resamples whole pairs within this run. It does not account
    for correlated scheduling noise or variation between machines.
    """
    if not isinstance(samples, list) or not samples:
        raise ValueError("expected a nonempty list of timed pairs")
    by_first = {"native": [], "custom": []}
    for pair in samples:
        if not isinstance(pair, dict) or pair.get("first") not in ("native", "custom"):
            raise ValueError("expected first to be native or custom")
        for key in by_first:
            ms = pair.get(key)
            if type(ms) not in (float, int) or not math.isfinite(ms) or ms <= 0:
                raise ValueError("timings must be finite positive milliseconds")
        by_first[pair["first"]].append(_gain(pair["native"], pair["custom"]))

    native = median(pair["native"] for pair in samples)
    custom = median(pair["custom"] for pair in samples)
    ratio_gain = _gain(native, custom)
    a, b = by_first["native"], by_first["custom"]
    native_first = median(a) if a else None
    custom_first = median(b) if b else None
    gains = sorted(a + b)
    count = len(gains)
    paired_gain = median(gains)
    rng = random.Random(73)
    draws = [median(rng.choices(gains, k=count)) for _ in range(5000)]
    cutoffs = quantiles(draws, n=40, method="inclusive")
    low, high = cutoffs[0], cutoffs[-1]
    return dict(
        native_ms=native,
        custom_ms=custom,
        median_gain_pct=paired_gain,
        median_ratio_gain_pct=ratio_gain,
        ci_low_pct=low,
        ci_high_pct=high,
        wins=sum(gain > 0 for gain in gains),
        count=count,
        native_first_gain_pct=native_first,
        custom_first_gain_pct=custom_first,
        stable=(
            count >= 10
            and abs(len(a) - len(b)) <= 1
            and native_first > 0
            and custom_first > 0
            and paired_gain > 3
            and ratio_gain > 3
            and low > 0
        ),
    )
