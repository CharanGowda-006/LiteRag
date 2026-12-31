"""Paired question-level bootstrap and descriptive variation across PPO seeds."""
import math
import statistics

import numpy as np


def mean_std(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return {"mean": statistics.mean(values) if values else None,
            "std": statistics.stdev(values) if len(values) > 1 else (0. if values else None),
            "n": len(values)}


def paired_bootstrap(left, right, samples=2000, seed=42, confidence=.95):
    """Estimate left minus right using identical resampled question IDs."""
    if samples < 1 or not 0 < confidence < 1 or set(left) != set(right):
        raise ValueError("Expected aligned IDs, positive samples and valid confidence")
    ids = sorted(q for q in left if left[q] is not None and right[q] is not None)
    if not ids:
        return {"n": 0, "difference": None, "ci_low": None, "ci_high": None}
    delta = np.array([float(left[q]) - float(right[q]) for q in ids])
    if not np.isfinite(delta).all():
        raise ValueError("Bootstrap values must be finite")
    rng = np.random.default_rng(seed)
    draws = np.empty(samples)
    # Bound temporary memory for larger evaluation sets.
    chunk = max(1, min(128, 1_000_000 // len(ids)))
    for start in range(0, samples, chunk):
        count = min(chunk, samples - start)
        draws[start:start + count] = delta[rng.integers(0, len(ids), (count, len(ids)))].mean(axis=1)
    tail = (1 - confidence) / 2
    return {"n": len(ids), "difference": float(delta.mean()),
            "ci_low": float(np.quantile(draws, tail)),
            "ci_high": float(np.quantile(draws, 1 - tail))}
