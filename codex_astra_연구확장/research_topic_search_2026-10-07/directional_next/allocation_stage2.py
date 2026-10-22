"""Development candidates and a matched scheduled-uniform comparator.

Gaussian alternative projections choose allocations only. MDP certificates
remain bounded-observation certificates. No optimal allocation is asserted.
Stage-one sources and their recorded results are not modified.
"""
from itertools import combinations

import numpy as np

from .alternatives import closest_alternative
from .confidence import coordinate_intervals
from .methods import MethodState
from .risk import box_bounds
from .schedule_confidence import scheduled_bounds


def integer_allocation(weights, total, minimum=0):
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or len(weights) < 1 or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("finite nonnegative weights with positive sum required")
    if int(total) != total or int(minimum) != minimum or minimum < 0 or total < minimum*len(weights):
        raise ValueError("integer budget must cover the requested minimum")
    remainder = int(total)-int(minimum)*len(weights)
    raw = remainder*weights/weights.sum()
    allocation = np.floor(raw).astype(np.int64)+int(minimum)
    order = np.argsort(-(raw-np.floor(raw)), kind="stable")
    allocation[order[:int(total)-int(allocation.sum())]] += 1
    assert int(allocation.sum()) == int(total)
    return allocation


def pilot_weights(pilot_mr, pilot_mg, bounds, k, settings):
    means = np.column_stack((pilot_mr, pilot_mg))
    n = len(means)
    ranges_r, ranges_g = bounds[1]-bounds[0], bounds[3]-bounds[2]
    covariance = np.zeros((n, 2, 2))
    covariance[:, 0, 0], covariance[:, 1, 1] = (ranges_r/2)**2, (ranges_g/2)**2
    target = 1 if float(np.asarray(pilot_mg)[np.argsort(pilot_mr)[:k]].mean()) >= 0 else -1
    floor = float(settings["allocation_floor"])
    if not 0 < floor < 1/n:
        raise ValueError("allocation floor must lie in (0,1/N)")
    z, best_weights, best_value = np.ones(n)/n, np.ones(n)/n, -np.inf
    trace, failure = [], None
    for iteration in range(int(settings["allocation_iterations"])+1):
        weights = floor+(1-n*floor)*z
        projection = closest_alternative(means, covariance, weights, k, target)
        record = {"iteration": iteration, "weights": weights.tolist(), "distance": projection["distance"],
                  "alternative_subset": list(projection["subset"]), "per_task_kl": projection["per_task_kl"].tolist(),
                  "numerically_verified": projection["numerically_verified"],
                  "union_primal_dual_gap": projection["union_primal_dual_gap"],
                  "max_kkt_residual": max(x["kkt_residual"] for x in projection["subset_results"])}
        trace.append(record)
        if not projection["numerically_verified"]:
            failure = "projection_numerical_verification_failed"
            break
        if projection["distance"] <= 1e-16:
            failure = "pilot_is_on_zero_distance_boundary"
            break
        if projection["distance"] > best_value:
            best_value, best_weights = projection["distance"], weights.copy()
        vertex = np.zeros(n)
        vertex[int(np.argmax(projection["per_task_kl"]))] = 1
        step = 2/(iteration+2)
        z = (1-step)*z+step*vertex
    if failure is not None:
        best_weights = np.ones(n)/n
    batch = integer_allocation(best_weights, settings["block_budget"], minimum=1)
    return {"weights": best_weights.tolist(), "batch_allocation": batch.tolist(), "target_sign": target,
            "covariance_surrogate": covariance.tolist(), "trace": trace, "fallback": failure,
            "solver_verified": failure is None, "best_visited_surrogate_distance": None if not np.isfinite(best_value) else float(best_value),
            "scope": "Pilot-only approximate Frank-Wolfe allocation under diagonal Gaussian range surrogate; not the true MDP covariance or an optimality/stopping claim"}


def make_schedule(pilot_counts, batch_allocation, cap):
    counts, batch = np.asarray(pilot_counts, dtype=np.int64).copy(), np.asarray(batch_allocation, dtype=np.int64)
    if counts.shape != batch.shape or np.any(counts < 1) or np.any(batch < 1):
        raise ValueError("positive pilot and batch counts required")
    if cap < int(counts.sum())+len(counts):
        raise ValueError("budget must permit fresh observations from every task")
    schedule = []
    while int(counts.sum()) < cap:
        remaining = cap-int(counts.sum())
        increment = batch if remaining >= int(batch.sum()) else integer_allocation(batch, remaining, minimum=1 if not schedule else 0)
        counts = counts+increment
        schedule.append(counts.copy())
    return schedule


def run_scheduled(method, streams, bounds, k, settings):
    if method not in ("uniform_pilot_schedule", "gaussian_pilot_schedule"):
        raise ValueError("unknown scheduled method")
    n, delta = len(bounds[0]), float(settings["delta"])
    pilot_counts = np.full(n, settings["initial_samples_per_task"], dtype=np.int64)
    pilot_mr, pilot_mg = streams.observe(pilot_counts)
    if method == "uniform_pilot_schedule":
        weights = np.ones(n)/n
        allocation = {"weights": weights.tolist(), "batch_allocation": integer_allocation(weights, settings["block_budget"], 1).tolist(),
                      "trace": [], "fallback": None, "solver_verified": None, "scope": "Uniform allocation with matched pilot/fresh-score/checkpoint inference"}
    else:
        allocation = pilot_weights(pilot_mr, pilot_mg, bounds, k, settings)
    # The entire schedule, including the final partial round, precedes fresh data.
    schedule = make_schedule(pilot_counts, allocation["batch_allocation"], settings["max_total_samples"])
    history, checkpoints, sign = [], [], 0
    for m, total_counts in enumerate(schedule, 1):
        mr, mg = streams.observe(total_counts)
        fresh_counts = total_counts-pilot_counts
        fresh_mg = (mg*total_counts-pilot_mg*pilot_counts)/fresh_counts
        ci = scheduled_bounds(mr, fresh_mg, total_counts, fresh_counts, bounds, k, delta, m)
        lo, hi = ci["lower"], ci["upper"]
        order = np.argsort(mr)
        tail_known = bool(ci["mean_upper"][order[:k]].max() < ci["mean_lower"][order[k:]].min())
        sign = 1 if lo > 0 else -1 if hi < 0 else 0
        history.append(np.r_[total_counts, mr, mg, lo, hi, int(tail_known)])
        checkpoints.append({"round": m, "fresh_counts": fresh_counts.tolist(), "fresh_gradient_means": fresh_mg.tolist(),
                            "subset_radii": ci["subset_radii"].tolist(), "feasible": ci["feasible"].tolist(),
                            "lower": lo, "upper": hi, "total_charged": int(total_counts.sum())})
        if sign:
            break
    samples = int(total_counts.sum())
    row = {"method": method, "sign": sign, "samples": samples, "counts": total_counts.tolist(),
           "lower": lo, "upper": hi, "tail_identified": tail_known,
           "tail_identified_ever": bool(np.any(np.asarray(history)[:, -1])), "censored": sign == 0,
           "delta": delta, "privileged": False, "local_certificate_only": True,
           "return_estimates": mr.tolist(), "gradient_estimates": mg.tolist(),
           "fresh_gradient_estimates": fresh_mg.tolist(), "pilot_cost": int(pilot_counts.sum()),
           "fresh_cost": samples-int(pilot_counts.sum()), "checkpoint": m, "planned_rounds": len(schedule),
           "stop_reason": "budget_exhausted" if not sign else "positive_certificate" if sign > 0 else "negative_certificate",
           "interval_scope": "Pooled all-count mean bounds plus pilot-excluded, fixed-schedule subset score bounds"}
    details = {"pilot_counts": pilot_counts.tolist(), "pilot_return_means": pilot_mr.tolist(),
               "pilot_gradient_means": pilot_mg.tolist(), "allocation": allocation,
               "planned_counts": [x.tolist() for x in schedule], "checkpoints": checkpoints}
    return row, np.asarray(history), details


class BlockState(MethodState):
    def __init__(self, bounds, k, settings):
        super().__init__("lookahead_functional", bounds, k, settings)
        self.method = "block_functional"
        self.block_budget = int(settings["block_budget"])
        self.trace = []
        self.groups = [tuple(group) for size in range(1, self.n_tasks+1) for group in combinations(range(self.n_tasks), size)]

    def step(self, streams, allowance=None):
        if self.done:
            return 0
        before = self.counts.copy()
        available = self.cap-self.samples
        if allowance is not None:
            available = min(available, int(allowance))
        if not self.history:
            used = super().step(streams, available)
            self.trace.append({"reason": "initialization", "counts_before": before.tolist(), "counts_after": self.counts.tolist(), "charged_increment": used})
            return used
        budget = min(self.block_budget, available)
        if budget < 1:
            return 0
        threshold = int(np.ceil(np.sqrt(self.samples)))
        forced = int(np.argmin(self.counts))
        if self.counts[forced] < threshold:
            increment = np.zeros(self.n_tasks, dtype=np.int64)
            increment[forced] = min(budget, threshold-int(self.counts[forced]))
            reason, group, predicted, gains = "forced_exploration", (forced,), None, None
        else:
            gains, increments = [], []
            for group in self.groups:
                increment = np.zeros(self.n_tasks, dtype=np.int64)
                increment[list(group)] = integer_allocation(np.ones(len(group)), budget)
                future = self.counts+increment
                ci = coordinate_intervals(self.mr, self.mg, future, self.bounds, self.delta)
                fl, fu = box_bounds(ci["mean_lower"], ci["mean_upper"], ci["gradient_lower"], ci["gradient_upper"], self.k)
                gains.append(((self.upper-self.lower)-(fu-fl))/budget)
                increments.append(increment)
            chosen = int(np.argmax(gains))
            increment, group, predicted, reason = increments[chosen], self.groups[chosen], float(gains[chosen]), "joint_width_prediction"
            if predicted <= 1e-15:
                increment = np.zeros(self.n_tasks, dtype=np.int64)
                increment[forced] = budget
                group, reason = (forced,), "least_sampled_fallback"
        self.counts += increment
        used = int(increment.sum())
        self._evaluate(streams)
        self.trace.append({"reason": reason, "counts_before": before.tolist(), "counts_after": self.counts.tolist(),
                           "charged_increment": used, "forced_threshold": threshold, "chosen_group": list(group),
                           "width_gain_prediction": predicted, "all_group_gains": gains})
        return used


def run_block(streams, bounds, k, settings):
    state = BlockState(bounds, k, settings)
    while not state.done:
        if not state.step(streams):
            break
    row = state.result()
    row.update(block_budget=state.block_budget, forced_steps=sum(x["reason"] == "forced_exploration" for x in state.trace),
               sampling_scope="Joint equal-within-group batch width heuristic plus sqrt(total-cost) forced exploration; no optimality claim")
    return row, np.asarray(state.history), state.trace
