"""Sequential policies consume observations and known bounds, not MDP truth."""
import numpy as np

from .confidence import coordinate_intervals, direct_subset_radius
from .risk import box_bounds, subset_indices

METHODS = ("uniform_functional", "lookahead_functional", "tail_identification_first",
           "oracle_tail_known", "uniform_subset_sum")


class MethodState:
    def __init__(self, method, bounds, k, settings, oracle_tail=None):
        if method not in METHODS:
            raise ValueError(f"unknown method: {method}")
        self.method, self.bounds, self.k = method, tuple(np.asarray(x).copy() for x in bounds), k
        self.n_tasks = len(self.bounds[0])
        self.delta = float(settings["delta"])
        self.initial = int(settings["initial_samples_per_task"])
        self.batch = int(settings["maximum_batch"])
        self.cap = int(settings["max_total_samples"])
        if self.initial < 1 or self.batch < 1 or self.cap < self.n_tasks * self.initial:
            raise ValueError("budget must cover positive initial task counts")
        if not 0 < self.delta < 1:
            raise ValueError("delta must lie in (0,1)")
        self.oracle_tail = None if oracle_tail is None else np.asarray(oracle_tail, dtype=int)
        if method == "oracle_tail_known" and (self.oracle_tail is None or len(self.oracle_tail) != k):
            raise ValueError("the diagnostic oracle explicitly requires true tail membership")
        if method != "oracle_tail_known" and oracle_tail is not None:
            raise ValueError("nonprivileged methods cannot receive oracle membership")
        subset_indices(self.n_tasks, k)
        self.counts = np.zeros(self.n_tasks, dtype=np.int64)
        self.history = []
        self.sign = 0
        self.stop_reason = None
        self.intervals = None
        self.subset_radius = None
        self.lower = self.upper = None

    @property
    def samples(self):
        return int(self.counts.sum())

    @property
    def done(self):
        return self.stop_reason is not None

    def _evaluate(self, streams):
        self.mr, self.mg = streams.observe(self.counts)
        self.intervals = coordinate_intervals(self.mr, self.mg, self.counts, self.bounds, self.delta)
        lm, um, lg, ug = (self.intervals[key] for key in
                          ("mean_lower", "mean_upper", "gradient_lower", "gradient_upper"))
        order = np.argsort(self.mr)
        self.inside, self.outside = order[:self.k], order[self.k:]
        self.tail_known = bool(um[self.inside].max() < lm[self.outside].min())
        if self.method == "uniform_subset_sum":
            ranges = self.bounds[3] - self.bounds[2]
            if not np.allclose(ranges, ranges[0], rtol=0, atol=1e-15):
                raise ValueError("this direct subset baseline requires a common known gradient range")
            subsets, _ = subset_indices(self.n_tasks, self.k)
            self.subset_radius = direct_subset_radius(self.counts, float(ranges[0]), self.k, len(subsets), self.delta)
            point_lo, point_hi = box_bounds(lm, um, self.mg, self.mg, self.k)
            lo, hi = point_lo - self.subset_radius, point_hi + self.subset_radius
        elif self.method == "oracle_tail_known":
            lo, hi = float(lg[self.oracle_tail].mean()), float(ug[self.oracle_tail].mean())
        elif self.method == "tail_identification_first":
            lo, hi = (float(lg[self.inside].mean()), float(ug[self.inside].mean())) if self.tail_known else (-np.inf, np.inf)
        else:
            lo, hi = box_bounds(lm, um, lg, ug, self.k)
        self.lower, self.upper = lo, hi
        self.sign = 1 if lo > 0 else -1 if hi < 0 else 0
        self.history.append(np.r_[self.counts, self.mr, self.mg, lo, hi, int(self.tail_known)])
        if self.sign:
            self.stop_reason = "positive_certificate" if self.sign > 0 else "negative_certificate"
        elif self.samples >= self.cap:
            self.stop_reason = "budget_exhausted"

    def _chosen_tasks(self):
        lm, um = self.intervals["mean_lower"], self.intervals["mean_upper"]
        if self.method == "oracle_tail_known":
            return [int(self.oracle_tail[np.argmin(self.counts[self.oracle_tail])])]
        if self.method == "uniform_functional":
            return [int(np.argmin(self.counts))]
        if self.method == "tail_identification_first":
            if self.tail_known:
                return [int(self.inside[np.argmin(self.counts[self.inside])])]
            return [int(self.inside[np.argmax(um[self.inside])]), int(self.outside[np.argmin(lm[self.outside])])]
        if self.method != "lookahead_functional":
            raise ValueError("unexpected sampling method")
        gains = []
        for i in range(self.n_tasks):
            future = self.counts.copy()
            amount = min(int(self.counts[i]), self.batch)
            future[i] += amount
            ci = coordinate_intervals(self.mr, self.mg, future, self.bounds, self.delta)
            fl, fu = box_bounds(ci["mean_lower"], ci["mean_upper"], ci["gradient_lower"], ci["gradient_upper"], self.k)
            gains.append(((self.upper - self.lower) - (fu - fl)) / amount)
        return [int(np.argmax(gains))] if max(gains) > 1e-15 else [int(np.argmin(self.counts))]

    def step(self, streams, allowance=None):
        """One evaluation after actual count increments; optional external budget."""
        if self.done:
            return 0
        available = self.cap - self.samples
        if allowance is not None:
            available = min(available, int(allowance))
        if available < 0:
            raise ValueError("negative budget allowance")
        before = self.samples
        if not self.history:
            if available < self.n_tasks * self.initial:
                return 0
            self.counts[:] = self.initial
        elif self.method == "uniform_subset_sum":
            amount = min(int(self.counts[0]), self.batch, available // self.n_tasks)
            if amount < 1:
                if self.cap - self.samples < self.n_tasks:
                    self.stop_reason = "insufficient_equal_round_budget"
                return 0
            self.counts += amount
        else:
            for i in self._chosen_tasks():
                amount = min(int(self.counts[i]), self.batch, available - (self.samples - before))
                if amount > 0:
                    self.counts[i] += amount
        used = self.samples - before
        if used:
            self._evaluate(streams)
        return used

    def result(self):
        if not self.history:
            raise ValueError("no observations have been evaluated")
        return {"method": self.method, "sign": self.sign, "samples": self.samples,
                "lower": float(self.lower) if np.isfinite(self.lower) else None,
                "upper": float(self.upper) if np.isfinite(self.upper) else None,
                "tail_identified": self.tail_known,
                "tail_identified_ever": bool(np.any(np.asarray(self.history)[:, -1])),
                "counts": self.counts.tolist(),
                "return_estimates": self.mr.tolist(), "gradient_estimates": self.mg.tolist(),
                "intervals": {key: value.tolist() for key, value in self.intervals.items()},
                "direct_subset_gradient_radius": self.subset_radius,
                "gradient_intervals_are_used_for_stopping": self.method != "uniform_subset_sum",
                "iterations": len(self.history) - 1, "censored": self.sign == 0,
                "local_certificate_only": True, "privileged": self.method == "oracle_tail_known",
                "delta": self.delta, "stop_reason": self.stop_reason}


def run_single(method, streams, bounds, k, settings, oracle_tail=None):
    state = MethodState(method, bounds, k, settings, oracle_tail)
    while not state.done:
        if not state.step(streams):
            break
    return state.result(), np.asarray(state.history)


def run_portfolio(streams_uniform, streams_tail, bounds, k, settings):
    """Independent branches, delta/2 each, equal charged quantum alternation.

    Both initial batches are charged before checking either branch's result.
    Subsequent turns spend up to a fixed quantum, with checks after each batch.
    The sum of the two branches, including initialization, never exceeds cap.
    """
    cap = int(settings["max_total_samples"])
    initial_cost = 2 * len(bounds[0]) * int(settings["initial_samples_per_task"])
    if cap < initial_cost:
        raise ValueError("portfolio budget must cover both initial branch batches")
    branch_settings = dict(settings, delta=float(settings["delta"]) / 2)
    names = ("uniform_subset_sum", "tail_identification_first")
    states = [MethodState(name, bounds, k, branch_settings) for name in names]
    streams = (streams_uniform, streams_tail)
    quantum = int(settings.get("portfolio_quantum", 4096))
    if quantum < len(bounds[0]):
        raise ValueError("portfolio quantum must permit an equal task round")
    trace, total, winner = [], 0, None

    def advance(branch, allowance, phase, turn):
        nonlocal total
        state = states[branch]
        before = state.counts.copy()
        used = state.step(streams[branch], allowance)
        if used:
            total += used
            trace.append({"branch": names[branch], "phase": phase, "turn": turn,
                          "task_counts_before": before.tolist(), "task_counts_after": state.counts.tolist(),
                          "charged_increment": used, "total_charged": total, "sign": state.sign,
                          "delta": state.delta, "lower": state.result()["lower"], "upper": state.result()["upper"]})
        return used

    for branch in range(2):
        advance(branch, cap - total, "initialization", -1)
    for branch, state in enumerate(states):
        if state.sign:
            winner = branch
            break
    turn, stalled = 0, 0
    while winner is None and total < cap:
        branch, spent = turn % 2, 0
        while spent < quantum and total < cap:
            used = advance(branch, min(quantum - spent, cap - total), "alternating", turn)
            if not used:
                break
            spent += used
            if states[branch].sign:
                winner = branch
                break
        stalled = stalled + 1 if spent == 0 else 0
        if stalled >= 2:
            break
        turn += 1
    branches = {name: state.result() for name, state in zip(names, states)}
    assert total == sum(row["samples"] for row in branches.values()) <= cap
    sign = 0 if winner is None else states[winner].sign
    row = {"method": "portfolio_independent", "sign": sign, "samples": total,
           "winner": None if winner is None else names[winner], "branches": branches,
           "tail_identified": any(state.tail_known for state in states),
           "tail_identified_ever": any(branch["tail_identified_ever"] for branch in branches.values()),
           "winner_tail_identified": None if winner is None else states[winner].tail_known,
           "lower": None if winner is None else states[winner].result()["lower"],
           "upper": None if winner is None else states[winner].result()["upper"],
           "censored": sign == 0, "local_certificate_only": True, "privileged": False,
           "delta": float(settings["delta"]), "portfolio_quantum": quantum,
           "stop_reason": "budget_exhausted" if winner is None and total == cap else
                          "insufficient_round_budget" if winner is None else "branch_certificate"}
    histories = {name: np.asarray(state.history) for name, state in zip(names, states)}
    return row, histories, trace
