"""Sequential latency minimization over a finite set of kernel configurations."""

import numpy as np


def _dist2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)


def next_index(
    features: list[tuple[float, ...]], observed: dict[int, float], failed: set[int]
) -> int | None:
    """Return the next candidate index, or None if every candidate was tried.

    Each row describes one configuration for the same workload and device.
    Latencies must be positive and use a common unit. Failed trials are excluded
    without assigning them artificial latency values. Ties favor earlier rows.
    """
    n = len(features)
    tried = observed.keys() | failed
    if any(type(i) is not int or not 0 <= i < n for i in tried):
        raise ValueError("trial index out of range")
    if observed.keys() & failed:
        raise ValueError("a trial cannot both succeed and fail")
    indices = sorted(observed)
    latency = np.asarray([observed[i] for i in indices], dtype=float)
    if not np.isfinite(latency).all() or (latency <= 0).any():
        raise ValueError("latencies must be finite and positive")
    if not n:
        return None

    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("features must be a finite matrix with at least one column")
    pending = [i for i in range(n) if i not in tried]
    if not pending:
        return None
    span = np.ptp(x, axis=0)
    x = (x - x.min(axis=0)) / np.where(span > 0, span, 1.0)
    pool = x[pending]

    # Start near the center, then fill the largest gaps until three successes.
    if not indices:
        return pending[np.argmin(_dist2(pool, x.mean(axis=0, keepdims=True))[:, 0])]
    train = x[indices]
    d2 = _dist2(pool, train)
    if len(indices) < 3:
        return pending[np.argmax(d2.min(axis=1))]

    # A Gaussian process over standardized log latency. The RBF length scale
    # is half a feature range. A small noise term stabilizes repeated features.
    y = np.log(latency)
    y = (y - y.mean()) / max(y.std(), 1e-8)
    gram = np.exp(-2 * _dist2(train, train)) + 1e-4 * np.eye(len(train))
    factor = np.linalg.cholesky(gram)
    cross = np.linalg.solve(factor, np.exp(-2 * d2.T))
    mean = cross.T @ np.linalg.solve(factor, y)
    std = np.sqrt(np.maximum(0.0, 1.0 - np.sum(cross**2, axis=0)))
    # Minimize the lower confidence bound to explore uncertain configurations.
    return pending[np.argmin(mean - std)]
