"""Conditional-pilot, deterministic-checkpoint aggregate confidence.

The pilot selects a fixed count schedule before any fresh observations. At
checkpoint m>=1, subset score averages use fresh observations only. Hoeffding
with V_S=sum_{i in S} range_i**2/n_i/k**2 and a union over all subsets and m
spends delta/2. Pooled returns use the existing all-count mean family, delta/2.
This does not license arbitrary fresh-data-dependent schedule changes.
"""
import numpy as np

from .confidence import coordinate_radius
from .risk import possible_tail_subsets


def scheduled_bounds(pooled_mr, fresh_mg, total_counts, fresh_counts, bounds, k, delta, round_index):
    total_counts, fresh_counts = np.asarray(total_counts), np.asarray(fresh_counts)
    mr, mg = np.asarray(pooled_mr), np.asarray(fresh_mg)
    rl, ru, gl, gu = (np.asarray(x) for x in bounds)
    if any(x.shape != total_counts.shape for x in (fresh_counts, mr, mg, rl, ru, gl, gu)):
        raise ValueError("all task arrays must match")
    if np.any(fresh_counts < 1) or np.any(fresh_counts != np.floor(fresh_counts)) or np.any(fresh_counts > total_counts):
        raise ValueError("positive integer fresh counts within total counts are required")
    if round_index < 1 or int(round_index) != round_index or not 0 < delta < 1:
        raise ValueError("positive checkpoint index and valid delta are required")
    if not all(np.isfinite(x).all() for x in (mr, mg, rl, ru, gl, gu)):
        raise ValueError("finite observations and bounds are required")
    mean_radius = coordinate_radius(total_counts, ru-rl, delta)
    lm, um = np.maximum(rl, mr-mean_radius), np.minimum(ru, mr+mean_radius)
    subsets, feasible = possible_tail_subsets(lm, um, k)
    points = mg[subsets].mean(axis=1)
    variance_proxy = np.sum(((gu-gl)**2/fresh_counts)[subsets], axis=1)/(k*k)
    logarithm = np.log(2*len(subsets)*np.pi**2*round_index**2/(3*delta))
    radii = np.sqrt(.5*variance_proxy*logarithm)
    lower, upper = points-radii, points+radii
    return {"mean_lower": lm, "mean_upper": um, "subsets": subsets, "feasible": feasible,
            "score_points": points, "subset_radii": radii, "subset_lower": lower, "subset_upper": upper,
            "lower": float(lower[feasible].min()), "upper": float(upper[feasible].max())}
