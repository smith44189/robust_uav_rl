"""Small-pool ranked-gradient intervals; no true task values are inputs."""
from functools import lru_cache
from itertools import combinations

import numpy as np


@lru_cache(maxsize=32)
def subset_indices(n: int, k: int):
    if not 1 <= k < n:
        raise ValueError("tail count must satisfy 1 <= k < number of tasks")
    subsets = np.asarray(list(combinations(range(n), k)), dtype=int)
    complements = np.asarray([[i for i in range(n) if i not in s] for s in subsets], dtype=int)
    subsets.setflags(write=False)
    complements.setflags(write=False)
    return subsets, complements


def possible_tail_subsets(lm, um, k):
    lm, um = np.asarray(lm), np.asarray(um)
    if lm.ndim != 1 or lm.shape != um.shape or np.any(lm > um):
        raise ValueError("invalid mean intervals")
    subsets, complements = subset_indices(len(lm), k)
    feasible = np.max(lm[subsets], axis=1) <= np.min(um[complements], axis=1)
    if not feasible.any():
        raise ValueError("no feasible tail subset")
    return subsets, feasible


def box_bounds(lm, um, lg, ug, k=2):
    lg, ug = np.asarray(lg), np.asarray(ug)
    if lg.shape != np.asarray(lm).shape or lg.shape != ug.shape or np.any(lg > ug):
        raise ValueError("invalid gradient intervals")
    subsets, feasible = possible_tail_subsets(lm, um, k)
    low, high = np.mean(lg[subsets], axis=1), np.mean(ug[subsets], axis=1)
    return float(np.min(low[feasible])), float(np.max(high[feasible]))
