"""Genuine three-transition rollouts and a reproducible cumulative-prefix cache.

No population mean, gradient, tail identity, or exact-reference calculation is
used here. Logical method budgets must be charged by callers; generated counts
measure unique cached simulation, including the original 4096-rollout read-ahead.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    if __package__:
        from .model import TaskPool
    else:
        from model import TaskPool


class TrajectoryStreams:
    def __init__(self, pool: TaskPool, seed: int, max_per_task: int, namespace: int = 0):
        if isinstance(max_per_task, (bool, np.bool_)) or int(max_per_task) != max_per_task or max_per_task < 1:
            raise ValueError("max_per_task must be a positive integer")
        if isinstance(namespace, (bool, np.bool_)) or int(namespace) != namespace or namespace < 0:
            raise ValueError("namespace must be a nonnegative integer")
        if isinstance(seed, (bool, np.bool_)) or int(seed) != seed or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.pool = pool
        self.seed = int(seed)
        self.max_per_task = int(max_per_task)
        self.namespace = int(namespace)
        self.generated_counts = np.zeros(len(pool.tasks), dtype=int)
        self.rng = [
            np.random.default_rng(np.random.SeedSequence(
                [self.seed, i] if self.namespace == 0 else [self.seed, i, self.namespace]
            )) for i in range(len(pool.tasks))
        ]
        self.rsum = np.zeros((len(pool.tasks), self.max_per_task + 1))
        self.gsum = np.zeros_like(self.rsum)
        self.actual_generated_action_transitions = 0

    def _ensure(self, i: int, wanted: int) -> None:
        old = int(self.generated_counts[i])
        if wanted <= old:
            return
        new = min(self.max_per_task, max(wanted, old + 4096))
        amount = new - old
        task = self.pool.tasks[i]
        uniforms = self.rng[i].random((amount, 3, 2))
        state = np.zeros(amount, dtype=int)
        state_sum = np.zeros(amount)
        score = np.zeros(amount)
        for t in range(3):
            action = (uniforms[:, t, 0] < .5).astype(int)
            pg = np.asarray(task.base)[state] + np.asarray(task.delta)[state] * action
            state = (uniforms[:, t, 1] < pg).astype(int)
            state_sum += state
            score += action - .5
        reward = task.offset + .075 * state_sum
        gradient = (reward - task.offset - .15) * score
        if not np.all((gradient >= -.225 - 1e-12) & (gradient <= .225 + 1e-12)):
            raise AssertionError("Gradient sample escaped the frozen known support")
        self.rsum[i, old + 1:new + 1] = self.rsum[i, old] + np.cumsum(reward)
        self.gsum[i, old + 1:new + 1] = self.gsum[i, old] + np.cumsum(gradient)
        self.generated_counts[i] = new
        self.actual_generated_action_transitions += 3 * amount

    def observe(self, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return per-task prefix means, allowing earlier cached-prefix queries.

        Every requested count is positive. Zero-count estimates are deliberately
        undefined. Requests are validated together before any stream advances.
        """
        counts = np.asarray(counts)
        if counts.shape != (len(self.pool.tasks),) or counts.dtype.kind not in "iu":
            raise ValueError("counts must be a one-dimensional integer array with one entry per task")
        if np.any(counts < 1) or np.any(counts > self.max_per_task):
            raise ValueError("Every count must lie in [1, max_per_task]")
        counts = counts.astype(np.int64, copy=False)
        for i, n in enumerate(counts):
            self._ensure(i, int(n))
        rows = np.arange(len(self.pool.tasks))
        return self.rsum[rows, counts] / counts, self.gsum[rows, counts] / counts

    def cost_snapshot(self) -> dict:
        """JSON-friendly unique-generation accounting; not per-method charges."""
        return {
            "unique_generated_trajectories": int(self.generated_counts.sum()),
            "generated_per_task": self.generated_counts.tolist(),
            "actual_generated_action_transitions": int(self.actual_generated_action_transitions),
            "namespace": self.namespace,
            "generation_chunk": 4096,
            "max_per_task": self.max_per_task,
        }
