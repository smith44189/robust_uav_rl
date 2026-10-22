"""Frozen H4 task definitions, with no reference means in sampler inputs.

This module reproduces the constructed environment in directional_mdp/run_mdp.py.
Offsets calibrate the *environment* once; they do not expose population means or
gradients to a sampling or allocation method.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class TaskSpec:
    base: tuple[float, float]
    delta: tuple[float, float]
    offset: float


@dataclass(frozen=True)
class TaskPool:
    name: str
    condition: str
    epsilon: float
    tasks: tuple[TaskSpec, ...]
    tail_count: int = 2


def build_pools(conditions: Iterable[str], epsilons: Iterable[float]) -> dict[str, TaskPool]:
    """Construct the original four tasks at each requested condition/gap.

    The exact DP is used only to set the reward-law offsets. Reference values
    remain in reference.py and are not fields of either frozen dataclass.
    """
    if __package__:
        from .reference import state_value_gradient
    else:
        from reference import state_value_gradient

    gaps = tuple(float(epsilon) for epsilon in epsilons)
    result: dict[str, TaskPool] = {}
    for condition in conditions:
        if condition not in ("positive_boundary", "conflicting_boundary"):
            raise ValueError(f"Unknown frozen condition: {condition!r}")
        for epsilon in gaps:
            if not np.isfinite(epsilon) or not 0.0 < epsilon < 0.25:
                raise ValueError("epsilon must be finite and strictly between 0 and .25")
            targets = (.25, .5, .5 + epsilon, .75)
            dynamics = (
                ((.25, .75), (-.05, -.05)),
                ((.25, .75), (.25, .25)),
                ((.2, .7), (.3, .25)) if condition == "positive_boundary"
                else ((.25, .75), (-.2, -.5)),
                ((.25, .75), (-.2, -.5)),
            )
            tasks = tuple(
                TaskSpec(base=base, delta=delta,
                         offset=float(target - state_value_gradient(base, delta, 0.0)[0]))
                for target, (base, delta) in zip(targets, dynamics)
            )
            name = f"{condition}_eps{epsilon:g}"
            if name in result:
                raise ValueError(f"Duplicate task-pool name: {name}")
            pool = TaskPool(name, condition, epsilon, tasks)
            lower, upper, _, _ = bounds(pool)
            if np.any(lower < 0.0) or np.any(upper > 1.0):
                raise ValueError("Constructed return support must lie in [0,1]")
            result[name] = pool
    return result


def bounds(pool: TaskPool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Known reward-law and score bounds, not estimated/exact expectations."""
    offsets = np.asarray([task.offset for task in pool.tasks], dtype=float)
    return offsets.copy(), offsets + .225, np.full(len(offsets), -.225), np.full(len(offsets), .225)
