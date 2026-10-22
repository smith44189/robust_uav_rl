"""Feasible proposal, directional screen and finite-update routes.

No population expectation enters these decisions. The screen uses separate
rollouts from proposal and value evaluation. Its negative endpoint only means
locally negative, not a proof that the finite policy update is harmful.
"""
from __future__ import annotations

import numpy as np

from ..allocation_stage2 import integer_allocation
from ..schedule_confidence import scheduled_bounds
from .finite_confidence import finite_difference_bounds, static_tail_design
from .update_sampling import known_bounds


def fixed_schedule(active, block_size, budget):
    """Precommit every positive-count checkpoint, including final partial."""
    active = np.asarray(active, dtype=bool)
    if not active.any() or block_size < len(active) or budget < len(active):
        raise ValueError("positive active set and sufficient schedule budget required")
    weights = active.astype(float)/active.sum()
    counts = np.zeros(len(active), dtype=np.int64)
    schedule = []
    while int(counts.sum()) < budget:
        amount = min(block_size, budget-int(counts.sum()))
        increment = integer_allocation(weights, amount, minimum=1 if amount >= len(active) else 0)
        counts = counts+increment
        if np.any(counts < 1):
            raise ValueError("initial positive counts required")
        schedule.append(counts.copy())
    return schedule


def run_direction_screen(pool, stream, cfg):
    public = known_bounds(pool, stream.theta, stream.d)
    design = static_tail_design(public[:2], public[:2], pool.tail_count)
    schedule = fixed_schedule(design["union_active_mask"], cfg["screen_block"], cfg["screen_budget"])
    history = []
    for m, counts in enumerate(schedule, 1):
        mr, mg = stream.observe(counts)
        ci = scheduled_bounds(mr, mg, counts, counts, public, pool.tail_count, cfg["screen_delta"], m)
        sign = 1 if ci["lower"] > 0 else -1 if ci["upper"] < 0 else 0
        order = np.argsort(mr, kind="stable")
        tail_known = bool(ci["mean_upper"][order[:pool.tail_count]].max() <
                          ci["mean_lower"][order[pool.tail_count:]].min())
        history.append(np.r_[counts, mr, mg, ci["lower"], ci["upper"], int(tail_known)])
        if sign:
            break
    return {"sign": sign, "samples": int(counts.sum()), "lower": ci["lower"], "upper": ci["upper"],
            "counts": counts.tolist(), "checkpoints": m, "delta": cfg["screen_delta"],
            "tail_identified_ever": bool(np.any(np.asarray(history)[:, -1])),
            "action": "local_screen_out" if sign < 0 else "proceed_positive" if sign > 0 else "fallback_undecided",
            "finite_nonimprovement_certificate": False,
            "planned_counts": [x.tolist() for x in schedule]}, np.asarray(history)


def run_finite_value(pool, candidate, current, cfg, budget, delta):
    public_c, public_o = known_bounds(pool, candidate.theta, candidate.d), known_bounds(pool, current.theta, current.d)
    design = static_tail_design(public_c[:2], public_o[:2], pool.tail_count)
    # The two policies receive the same deterministic counts. Their uniforms
    # are independent; sharing prefixes across comparison methods is separate.
    per_policy_budget = budget//2
    schedule = fixed_schedule(design["union_active_mask"], cfg["finite_block"]//2, per_policy_budget)
    history = []
    for m, counts in enumerate(schedule, 1):
        mc, _ = candidate.observe(counts)
        mo, _ = current.observe(counts)
        ci = finite_difference_bounds(mc, mo, counts, counts, public_c[:2], public_o[:2],
                                      pool.tail_count, delta, m, improvement_threshold=cfg["improvement_threshold"])
        history.append(np.r_[counts, mc, mo, ci["lower"], ci["upper"], ci["estimate"]])
        if ci["decision"] != "undecided":
            break
    return {"decision": ci["decision"], "samples": int(2*counts.sum()), "lower": ci["lower"],
            "upper": ci["upper"], "estimate": ci["estimate"], "counts_per_policy": counts.tolist(),
            "checkpoints": m, "delta": delta, "pair_count": design["pair_count"],
            "active_mask": design["union_active_mask"].tolist(),
            "planned_counts": [x.tolist() for x in schedule], "unused_odd_budget": budget % 2,
            "finite_update_certificate": ci["decision"] != "undecided"}, np.asarray(history)


def assemble_route(method, proposal, cfg, finite=None, screen=None):
    screened = method == "screened_value"
    screen_cost = screen["samples"] if screened else 0
    screen_out = screened and screen["sign"] < 0
    if screen_out:
        outcome, finite_cost = "local_screen_out", 0
    else:
        outcome, finite_cost = finite["decision"], finite["samples"]
    total = proposal["samples"]+screen_cost+finite_cost
    if total > cfg["max_total_samples"]:
        raise AssertionError("route budget exceeded")
    return {"method": method, "outcome": outcome, "accepted": outcome == "accept", "censored": outcome == "undecided",
            "proposal_samples": proposal["samples"], "screen_samples": screen_cost, "finite_samples": finite_cost,
            "samples": total, "unused_budget": cfg["max_total_samples"]-total,
            "total_delta": cfg["total_delta"] if method != "direct_value_half" else cfg["finite_screened_delta"],
            "finite_nonimprovement_certified": outcome == "reject",
            "local_screen_out_is_not_finite_rejection": screen_out,
            "finite_lower": None if screen_out else finite["lower"],
            "finite_upper": None if screen_out else finite["upper"],
            "direction": proposal["direction"], "sample_only_proposal": True}
