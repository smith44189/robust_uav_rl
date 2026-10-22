"""Static known-support comparator; no pilot or population-value allocation.

Every task belonging to any weak bottom-k set compatible with the public
return supports receives equal weight. Other tasks retain the one-sample
minimum per complete block required by the unchanged six-subset certificate.
"""
from __future__ import annotations

import numpy as np

from .allocation_stage2 import integer_allocation, make_schedule
from .risk import possible_tail_subsets
from .schedule_confidence import scheduled_bounds

METHOD = "support_pruned_schedule"


def static_support_allocation(bounds, k, block_budget):
    """Use only public return lower/upper supports, before observing the pilot."""
    subsets, feasible = possible_tail_subsets(bounds[0], bounds[1], k)
    active = np.zeros(len(bounds[0]), dtype=bool)
    active[np.unique(subsets[feasible])] = True
    weights = active.astype(float) / int(active.sum())
    return {
        "static_active_mask": active.tolist(),
        "support_feasible_subsets": subsets[feasible].tolist(),
        "weights": weights.tolist(),
        "batch_allocation": integer_allocation(weights, block_budget, minimum=1).tolist(),
        "inactive_complete_block_minimum": 1,
        "trace": [], "fallback": None, "solver_verified": None,
        "scope": "Static public return-support pruning, equal active-task weights; no pilot outcomes, exact means, exact gradients or Gaussian surrogate used. Inactive tasks still get one fresh observation per complete block to preserve the existing confidence contract.",
    }


def run_support_pruned(streams, bounds, k, settings):
    """Return (endpoint row, pooled common history, allocation/checkpoint details)."""
    n, delta = len(bounds[0]), float(settings["delta"])
    pilot_counts = np.full(n, settings["initial_samples_per_task"], dtype=np.int64)
    # Both the mask and full schedule precede every observation, including pilot.
    allocation = static_support_allocation(bounds, k, settings["block_budget"])
    schedule = make_schedule(pilot_counts, allocation["batch_allocation"], settings["max_total_samples"])
    pilot_mr, pilot_mg = streams.observe(pilot_counts)
    history, checkpoints, sign = [], [], 0
    for m, total_counts in enumerate(schedule, 1):
        mr, mg = streams.observe(total_counts)
        fresh_counts = total_counts - pilot_counts
        fresh_mg = (mg * total_counts - pilot_mg * pilot_counts) / fresh_counts
        ci = scheduled_bounds(mr, fresh_mg, total_counts, fresh_counts, bounds, k, delta, m)
        lo, hi = ci["lower"], ci["upper"]
        order = np.argsort(mr)
        tail_known = bool(ci["mean_upper"][order[:k]].max() < ci["mean_lower"][order[k:]].min())
        sign = 1 if lo > 0 else -1 if hi < 0 else 0
        history.append(np.r_[total_counts, mr, mg, lo, hi, int(tail_known)])
        checkpoints.append({"round": m, "fresh_counts": fresh_counts.tolist(),
                            "fresh_gradient_means": fresh_mg.tolist(),
                            "subset_radii": ci["subset_radii"].tolist(), "feasible": ci["feasible"].tolist(),
                            "lower": lo, "upper": hi, "total_charged": int(total_counts.sum())})
        if sign:
            break
    samples = int(total_counts.sum())
    row = {
        "method": METHOD, "sign": sign, "samples": samples, "counts": total_counts.tolist(),
        "lower": lo, "upper": hi, "tail_identified": tail_known,
        "tail_identified_ever": bool(np.any(np.asarray(history)[:, -1])), "censored": sign == 0,
        "delta": delta, "privileged": False, "local_certificate_only": True,
        "return_estimates": mr.tolist(), "gradient_estimates": mg.tolist(),
        "fresh_gradient_estimates": fresh_mg.tolist(), "pilot_cost": int(pilot_counts.sum()),
        "fresh_cost": samples - int(pilot_counts.sum()), "checkpoint": m, "planned_rounds": len(schedule),
        "stop_reason": "budget_exhausted" if not sign else "positive_certificate" if sign > 0 else "negative_certificate",
        "interval_scope": "Unchanged pooled all-count mean bounds plus pilot-excluded fixed-schedule six-subset score bounds",
        "static_active_mask": allocation["static_active_mask"],
        "post_confirmation_additional_comparator": True,
    }
    details = {
        "pilot_counts": pilot_counts.tolist(), "pilot_return_means": pilot_mr.tolist(),
        "pilot_gradient_means": pilot_mg.tolist(), "static_active_mask": allocation["static_active_mask"],
        "allocation": allocation, "planned_counts": [counts.tolist() for counts in schedule],
        "checkpoints": checkpoints,
    }
    return row, np.asarray(history), details
