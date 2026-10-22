"""Bounded Hoeffding intervals, simultaneous over all integer task counts.

Coordinate intervals allocate delta/2 collectively to the N mean streams and
delta/2 collectively to the N score streams.
Direct subset inference uses delta/2 for means and delta/2 for all C(N,k)
gradient averages. The latter requires equal counts and independent task streams.
"""
import numpy as np


def _counts(counts):
    counts = np.asarray(counts)
    if counts.ndim != 1 or np.any(counts < 1) or np.any(counts != np.floor(counts)):
        raise ValueError("positive integer task counts are required")
    return counts


def coordinate_radius(counts, ranges, delta):
    counts = _counts(counts)
    if not 0 < delta < 1:
        raise ValueError("delta must lie in (0,1)")
    ranges = np.asarray(ranges)
    if np.any(ranges < 0):
        raise ValueError("known ranges must be nonnegative")
    return ranges * np.sqrt(np.log(2 * len(counts) * np.pi**2 * counts**2 / (3 * delta)) / (2 * counts))


def coordinate_intervals(mr, mg, counts, bounds, delta):
    rl, ru, gl, gu = (np.asarray(x) for x in bounds)
    counts = _counts(counts)
    if any(x.shape != counts.shape for x in (rl, ru, gl, gu, np.asarray(mr), np.asarray(mg))):
        raise ValueError("task arrays must have identical shapes")
    if np.any(rl > ru) or np.any(gl > gu):
        raise ValueError("invalid known observation ranges")
    rm, rg = coordinate_radius(counts, ru - rl, delta), coordinate_radius(counts, gu - gl, delta)
    return {"mean_lower": np.maximum(rl, mr - rm), "mean_upper": np.minimum(ru, mr + rm),
            "gradient_lower": np.maximum(gl, mg - rg), "gradient_upper": np.minimum(gu, mg + rg)}


def direct_subset_radius(counts, gradient_range, k, n_subsets, delta):
    counts = _counts(counts)
    if not np.all(counts == counts[0]):
        raise ValueError("direct subset confidence requires equal task counts")
    if not 0 < delta < 1 or not 1 <= k < len(counts) or n_subsets < 1 or gradient_range < 0:
        raise ValueError("invalid subset confidence parameters")
    return float(gradient_range * np.sqrt(np.log(2 * n_subsets * np.pi**2 * counts[0]**2 / (3 * delta)) / (2 * k * counts[0])))
