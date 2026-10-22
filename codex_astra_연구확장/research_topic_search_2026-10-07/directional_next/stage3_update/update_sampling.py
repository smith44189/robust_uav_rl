"""Actual H4 rollouts at a frozen Bernoulli-logit policy and direction.

No exact expectation or DP is used. A rollout has three sampled actions and
three sampled transitions, starting at state zero. The score estimator is
G = (R - offset - .15) * d * sum_t(A_t - sigmoid(theta)).

Prefix sufficient statistics are *integer totals of the actual trajectories*,
not model-derived or multinomial-sampled expectations. They avoid batch-dependent
floating summation and permit exact-needed generation without a large reserved
array or hidden read-ahead. Policy theta and direction d stay fixed per stream.
"""
from __future__ import annotations

from bisect import bisect_left
import math

import numpy as np


def policy_probability(theta: float) -> float:
    """Stable scalar sigmoid; rejects nonfinite policy parameters."""
    theta = float(theta)
    if not math.isfinite(theta):
        raise ValueError("theta must be finite")
    if theta >= 0:
        return 1.0 / (1.0 + math.exp(-theta))
    exponential = math.exp(theta)
    return exponential / (1.0 + exponential)


def known_bounds(pool, theta: float, d: float):
    """Public per-trajectory return/score envelopes, independent of dynamics.

    R-offset=.075*X, X in {0,1,2,3}; hence |R-offset-.15| <= .15.
    |sum(A-p)| <= 3*max(p,1-p). The symmetric score bound is deliberately
    conservative. One outward floating-point step protects its representation.
    """
    probability = policy_probability(theta)
    direction = float(d)
    if not math.isfinite(direction):
        raise ValueError("d must be finite")
    magnitude = .45 * max(probability, 1.0 - probability) * abs(direction)
    if not math.isfinite(magnitude):
        raise ValueError("The score support must be finite")
    magnitude = 0.0 if direction == 0 else float(np.nextafter(magnitude, np.inf))
    offsets = np.asarray([task.offset for task in pool.tasks], dtype=float)
    if not len(offsets) or not np.isfinite(offsets).all():
        raise ValueError("A nonempty pool of finite-offset tasks is required")
    return offsets.copy(), offsets + .225, np.full(len(offsets), -magnitude), np.full(len(offsets), magnitude)


def _nonnegative_integer(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")
    return int(value)


class OnPolicyTrajectoryStreams:
    """IID task streams with seed keys [seed, task_index, namespace].

    Only the additional observations required by a request are generated. Earlier
    cached prefixes may be queried; reported generation costs never decrease.
    Separate namespaces provide independent proposal/certificate/evaluation
    streams. Sharing a namespace deliberately shares the underlying uniforms.
    """
    def __init__(self, pool, theta: float, d: float, seed: int, max_per_task: int, namespace: int):
        self.pool = pool
        self._theta = float(theta)
        self._d = float(d)
        self._p = policy_probability(theta)
        self.seed = _nonnegative_integer(seed, "seed")
        self.namespace = _nonnegative_integer(namespace, "namespace")
        self.max_per_task = _nonnegative_integer(max_per_task, "max_per_task", positive=True)
        known_bounds(pool, theta, d)
        for task in pool.tasks:
            endpoints = np.r_[np.asarray(task.base), np.asarray(task.base) + np.asarray(task.delta)]
            if endpoints.shape != (4,) or not np.isfinite(endpoints).all() or np.any((endpoints < 0) | (endpoints > 1)):
                raise ValueError("Task transition probabilities must lie in [0,1]")
        self.generated_counts = np.zeros(len(pool.tasks), dtype=np.int64)
        self.actual_generated_action_transitions = 0
        self._rng = [np.random.default_rng(np.random.SeedSequence([self.seed, i, self.namespace])) for i in range(len(pool.tasks))]
        self._ends = [[] for _ in pool.tasks]
        self._chunks = [[] for _ in pool.tasks]
        self._totals = np.zeros((len(pool.tasks), 3), dtype=np.int64)

    @property
    def theta(self):
        return self._theta

    @property
    def d(self):
        return self._d

    @property
    def probability(self):
        return self._p

    def _ensure(self, task_index, wanted):
        old = int(self.generated_counts[task_index])
        amount = wanted - old
        if amount <= 0:
            return
        task = self.pool.tasks[task_index]
        uniforms = self._rng[task_index].random((amount, 3, 2))
        state = np.zeros(amount, dtype=np.int64)
        state_sum = np.zeros(amount, dtype=np.int64)
        action_sum = np.zeros(amount, dtype=np.int64)
        base, delta = np.asarray(task.base), np.asarray(task.delta)
        for t in range(3):
            action = (uniforms[:, t, 0] < self._p).astype(np.int64)
            good_probability = base[state] + delta[state] * action
            state = (uniforms[:, t, 1] < good_probability).astype(np.int64)
            state_sum += state
            action_sum += action
        statistics = np.column_stack((state_sum, action_sum, state_sum * action_sum))
        cumulative = np.cumsum(statistics, axis=0, dtype=np.int64) + self._totals[task_index]
        self._chunks[task_index].append(cumulative)
        self._ends[task_index].append(wanted)
        self._totals[task_index] = cumulative[-1]
        self.generated_counts[task_index] = wanted
        self.actual_generated_action_transitions += 3 * amount

    def _prefix(self, task_index, n):
        chunk_index = bisect_left(self._ends[task_index], n)
        start = 0 if chunk_index == 0 else self._ends[task_index][chunk_index - 1]
        return self._chunks[task_index][chunk_index][n - start - 1]

    def observe(self, counts):
        counts = np.asarray(counts)
        if counts.shape != (len(self.pool.tasks),) or counts.dtype.kind not in "iu":
            raise ValueError("counts must contain one positive integer per task")
        if np.any(counts < 1) or np.any(counts > self.max_per_task):
            raise ValueError("counts must lie in [1,max_per_task]")
        counts = counts.astype(np.int64, copy=False)
        for i, wanted in enumerate(counts):
            self._ensure(i, int(wanted))
        mr, mg = np.empty(len(counts)), np.empty(len(counts))
        for i, n in enumerate(counts):
            total_state, total_action, total_product = self._prefix(i, int(n))
            mr[i] = self.pool.tasks[i].offset + .075 * (float(total_state) / int(n))
            # Algebraically identical to averaging the full trajectory score,
            # using integer prefix sums to make results independent of batching.
            centered_cross_sum = float(total_product - 2 * total_action) - 3 * self._p * float(total_state) + 6 * self._p * int(n)
            mg[i] = .075 * self._d * (centered_cross_sum / int(n))
        return mr, mg

    def cost_snapshot(self):
        return {
            "unique_generated_trajectories": int(self.generated_counts.sum()),
            "generated_per_task": self.generated_counts.tolist(),
            "actual_generated_action_transitions": int(self.actual_generated_action_transitions),
            "namespace": self.namespace, "seed": self.seed, "max_per_task": self.max_per_task,
            "theta": self._theta, "direction": self._d, "action_probability": self._p,
            "generation_policy": "Exactly requested additional observations; zero read-ahead",
            "prefix_storage": "Integer cumulative sums of actual trajectory state totals, action totals and their product",
        }


def sample_direction_proposal(pool, theta: float, seed: int, per_task: int = 256, namespace: int = 10):
    """Choose +/-1 from a fixed, separately charged, sampled pilot only.

    Raw proposal scores estimate the +theta derivative. Rank tasks by proposal
    return means, take the estimated bottom-k score average, and use its sign.
    Ties in task ranks follow stable task-index order; a zero score chooses +1.
    No population value, exact tail, gradient, or finite-step evaluation enters.
    """
    per_task = _nonnegative_integer(per_task, "per_task", positive=True)
    k = int(pool.tail_count)
    if not 1 <= k < len(pool.tasks):
        raise ValueError("tail_count must be between one and task_count minus one")
    streams = OnPolicyTrajectoryStreams(pool, theta, 1.0, seed, per_task, namespace)
    counts = np.full(len(pool.tasks), per_task, dtype=np.int64)
    mr, mg = streams.observe(counts)
    estimated_tail = np.argsort(mr, kind="stable")[:k]
    average = float(mg[estimated_tail].mean())
    direction = 1 if average >= 0 else -1
    return {
        "direction": direction, "theta": float(theta), "namespace": int(namespace),
        "estimated_tail": estimated_tail.tolist(), "estimated_tail_gradient": average,
        "selected_direction_estimated_derivative": direction * average,
        "return_means": mr.tolist(), "gradient_means": mg.tolist(),
        "gradient_means_direction": 1, "counts": counts.tolist(), "samples": int(counts.sum()),
        "cost_snapshot": streams.cost_snapshot(),
        "selection_rule": "Stable empirical bottom-k return ranks and the sign of their mean sampled +theta score; exact zero selects +1",
        "sample_only_proposal": True,
    }
