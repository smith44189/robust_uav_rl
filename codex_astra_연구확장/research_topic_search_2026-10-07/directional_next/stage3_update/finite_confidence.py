"""Bounded, independent-rollout confidence for one fixed policy update.

Target: Delta = bottom_k_mean(mu_candidate) - bottom_k_mean(mu_current).
The candidate/current policies and the complete per-route/per-task count
schedule must be fixed before the evaluation observations. Stopping at any
checkpoint is allowed. Samples are independent across tasks and between the
two policies (no common-random-number variance claim). Known return supports
must be valid for both policies. A proposal and a directional gate chosen from
independent data are OK: condition on those observations, then freeze the
entire finite-evaluation schedule (including the remaining-budget partial
round) before observing any finite-evaluation return.

For each statically possible candidate tail S and current tail T, the direct
mean difference D_ST has Hoeffding proxy
  V_ST = (sum_S range_c**2/n_c + sum_T range_o**2/n_o)/k**2.
With P pairs, r_ST(m)=sqrt(V_ST/2 * log(P*pi**2*m**2/(3*delta))).
Its two-sided failure probability is at most 6*delta/(P*pi**2*m**2), so a
union over every pair and m>=1 spends delta in total. Static support pruning
is deterministic and spends no additional confidence budget.

D is additive in S,T, hence Delta=min_S max_T D_ST=max_T min_S D_ST.
Entrywise valid intervals [L,U] imply
  min_S max_T L_ST <= Delta <= max_T min_S U_ST.
Unequal fixed counts are allowed. This is a standard bounded-mean functional
confidence construction, not a new theorem or a Gaussian/MDP-KL certificate.

The coordinate option is a separate comparator using its own total delta;
combining both methods' intervals would require another joint budget argument.
"""
from __future__ import annotations

import itertools

import numpy as np


def _supports(bounds, name):
    if len(bounds) != 2:
        raise ValueError(name + " must contain lower and upper return supports")
    lower, upper = (np.asarray(value, dtype=float) for value in bounds)
    if lower.ndim != 1 or lower.size == 0 or upper.shape != lower.shape:
        raise ValueError(name + " supports must be matching nonempty vectors")
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower > upper):
        raise ValueError(name + " supports must be finite and ordered")
    return lower, upper


def possible_tail_subsets(return_lower, return_upper, k):
    """All k-subsets and their static weak-rank feasibility masks.

    S is possible iff max(lower[S]) <= min(upper[not S]); ties are retained.
    For k=N, the sole full subset is feasible. No observations are accepted.
    """
    lower, upper = _supports((return_lower, return_upper), "return")
    n = len(lower)
    if isinstance(k, (bool, np.bool_)) or int(k) != k or not 1 <= k <= n:
        raise ValueError("k must be an integer between one and the task count")
    k = int(k)
    subsets = np.asarray(list(itertools.combinations(range(n), k)), dtype=int)
    feasible = np.ones(len(subsets), dtype=bool)
    if k < n:
        for index, inside in enumerate(subsets):
            outside = [i for i in range(n) if i not in inside]
            feasible[index] = lower[inside].max() <= upper[outside].min()
    return subsets, feasible


def static_tail_design(candidate_bounds, current_bounds, k):
    """Expose possible subsets and active unions for pre-evaluation allocation."""
    lc, uc = _supports(candidate_bounds, "candidate")
    lo, uo = _supports(current_bounds, "current")
    if lc.shape != lo.shape:
        raise ValueError("Both policies must use the same fixed task pool")
    candidate_all, candidate_mask = possible_tail_subsets(lc, uc, k)
    current_all, current_mask = possible_tail_subsets(lo, uo, k)
    candidate_subsets = candidate_all[candidate_mask]
    current_subsets = current_all[current_mask]
    candidate_active, current_active = np.zeros(len(lc), dtype=bool), np.zeros(len(lc), dtype=bool)
    candidate_active[np.unique(candidate_subsets)] = True
    current_active[np.unique(current_subsets)] = True
    return {
        "all_subsets": candidate_all,
        "candidate_feasible_mask": candidate_mask, "current_feasible_mask": current_mask,
        "candidate_subsets": candidate_subsets, "current_subsets": current_subsets,
        "candidate_active_mask": candidate_active, "current_active_mask": current_active,
        "union_active_mask": candidate_active | current_active,
        "pair_count": int(len(candidate_subsets)*len(current_subsets)),
        "selection_scope": "Known return supports only, before evaluation observations; weak ties included",
    }


def _observations(means, counts, lower, upper, name):
    means, counts = np.asarray(means, dtype=float), np.asarray(counts, dtype=float)
    if means.shape != lower.shape or counts.shape != lower.shape:
        raise ValueError(name + " observations and counts must match the task pool")
    if not np.isfinite(means).all() or not np.isfinite(counts).all():
        raise ValueError(name + " observations/counts must be finite")
    if np.any(counts < 1) or np.any(counts != np.floor(counts)):
        raise ValueError(name + " counts must be positive integers")
    # Prefix-sum arithmetic can leave a sample mean a few ulps outside support.
    tolerance = 1e-12*np.maximum(1.0, np.maximum(np.abs(lower), np.abs(upper)))
    if np.any(means < lower-tolerance) or np.any(means > upper+tolerance):
        raise ValueError(name + " sample means fall outside the declared support")
    return means, counts


def finite_difference_bounds(candidate_means, current_means, candidate_counts,
                             current_counts, candidate_bounds, current_bounds,
                             k, delta, round_index, method="pair_aggregate",
                             improvement_threshold=0.0):
    """Compute one fixed-schedule checkpoint's finite-update confidence.

    The caller guarantees independent current/candidate/task streams and a
    fully precommitted count schedule, optionally conditional on an independent
    proposal/gate. Counts may be unequal but may not be adapted to these
    evaluation returns under this checkpoint-index bound.

    Returned `decision` is accept if lower > threshold, reject if upper <=
    threshold, else undecided. An undecided endpoint at the caller's maximum
    budget is censored. `certified` means an improvement was accepted, while
    `nonimprovement_certified` means the upper bound supports rejection.
    """
    lc, uc = _supports(candidate_bounds, "candidate")
    lo, uo = _supports(current_bounds, "current")
    design = static_tail_design((lc, uc), (lo, uo), k)
    mc, nc = _observations(candidate_means, candidate_counts, lc, uc, "candidate")
    mo, no = _observations(current_means, current_counts, lo, uo, "current")
    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("delta must be strictly between zero and one")
    if isinstance(round_index, (bool, np.bool_)) or not np.isfinite(round_index) or int(round_index) != round_index or round_index < 1:
        raise ValueError("round_index must be a positive integer starting at one")
    if not np.isfinite(improvement_threshold):
        raise ValueError("improvement_threshold must be finite")
    if method not in ("pair_aggregate", "coordinate"):
        raise ValueError("Unknown finite difference confidence method")
    sc, so = design["candidate_subsets"], design["current_subsets"]
    k, round_index = int(k), int(round_index)
    candidate_subset_means = mc[sc].mean(axis=1)
    current_subset_means = mo[so].mean(axis=1)
    differences = candidate_subset_means[:, None]-current_subset_means[None, :]
    # Public-support bounds can safely intersect either statistical interval.
    support_lower = float(lc[sc].mean(axis=1).min()-uo[so].mean(axis=1).min())
    support_upper = float(uc[sc].mean(axis=1).min()-lo[so].mean(axis=1).min())
    output = dict(design)
    if method == "pair_aggregate":
        candidate_proxy = ((uc-lc)**2/nc)[sc].sum(axis=1)/(k*k)
        current_proxy = ((uo-lo)**2/no)[so].sum(axis=1)/(k*k)
        variance_proxy = candidate_proxy[:, None]+current_proxy[None, :]
        logarithm = np.log(design["pair_count"]*np.pi**2*round_index**2/(3*delta))
        radii = np.sqrt(.5*variance_proxy*logarithm)
        pair_lower, pair_upper = differences-radii, differences+radii
        lower = float(np.min(np.max(pair_lower, axis=1)))
        upper = float(np.max(np.min(pair_upper, axis=0)))
        output.update(pair_estimates=differences, pair_variance_proxy=variance_proxy,
                      pair_radii=radii, pair_lower=pair_lower, pair_upper=pair_upper,
                      simultaneous_statistics=design["pair_count"])
    else:
        # There are 2N coordinates. Each two-sided failure is at most
        # 6 delta/(2N*pi^2*m^2), unioning to delta over coordinates and m.
        logarithm = np.log((2*len(lc))*np.pi**2*round_index**2/(3*delta))
        candidate_radii = (uc-lc)*np.sqrt(logarithm/(2*nc))
        current_radii = (uo-lo)*np.sqrt(logarithm/(2*no))
        candidate_lower, candidate_upper = np.maximum(lc, mc-candidate_radii), np.minimum(uc, mc+candidate_radii)
        current_lower, current_upper = np.maximum(lo, mo-current_radii), np.minimum(uo, mo+current_radii)
        candidate_risk_lower = float(candidate_lower[sc].mean(axis=1).min())
        candidate_risk_upper = float(candidate_upper[sc].mean(axis=1).min())
        current_risk_lower = float(current_lower[so].mean(axis=1).min())
        current_risk_upper = float(current_upper[so].mean(axis=1).min())
        lower, upper = candidate_risk_lower-current_risk_upper, candidate_risk_upper-current_risk_lower
        output.update(candidate_coordinate_lower=candidate_lower, candidate_coordinate_upper=candidate_upper,
                      current_coordinate_lower=current_lower, current_coordinate_upper=current_upper,
                      candidate_coordinate_radii=candidate_radii, current_coordinate_radii=current_radii,
                      simultaneous_statistics=2*len(lc))
    lower, upper = max(lower, support_lower), min(upper, support_upper)
    if lower > upper+1e-12:
        raise ArithmeticError("Inconsistent finite-update confidence interval")
    decision = "accept" if lower > improvement_threshold else "reject" if upper <= improvement_threshold else "undecided"
    output.update(lower=lower, upper=upper, decision=decision, certified=decision == "accept",
                  nonimprovement_certified=decision == "reject", method=method,
                  delta=float(delta), round_index=round_index,
                  improvement_threshold=float(improvement_threshold),
                  estimate=float(candidate_subset_means.min()-current_subset_means.min()),
                  support_lower=support_lower, support_upper=support_upper,
                  candidate_counts=nc.astype(np.int64), current_counts=no.astype(np.int64),
                  evaluation_samples=int(nc.sum()+no.sum()),
                  contract="Fixed policies and full count schedule before evaluation; independent task and policy rollout streams; valid known supports; time union over m>=1",
                  finite_update_certificate=True)
    return output
