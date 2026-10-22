"""Evaluation-only exact references for the frozen H4 environment.

state_value_gradient also sets the reward-law offset during construction. No
reference result should be passed to feasible allocation/stopping methods.
"""
from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    if __package__:
        from .model import TaskPool, TaskSpec
    else:
        from model import TaskPool, TaskSpec


def state_value_gradient(base, delta, theta: float) -> tuple[float, float]:
    """DP mean/derivative of the state-dependent return, excluding offset."""
    p = 1 / (1 + np.exp(-theta))
    prob = 0.0
    derivative = 0.0
    value = 0.0
    grad = 0.0
    trans = np.asarray(base) + p * np.asarray(delta)
    for _ in range(3):
        derivative = p * (1 - p) * (delta[0] * (1 - prob) + delta[1] * prob) + (trans[1] - trans[0]) * derivative
        prob = trans[0] + (trans[1] - trans[0]) * prob
        value += .075 * prob
        grad += .075 * derivative
    return float(value), float(grad)


def enumerate_paths(task: TaskSpec, theta: float = 0.0) -> dict:
    """Independently sum all 8 action sequences x 8 state-successor paths."""
    p = 1 / (1 + np.exp(-theta))
    records = []
    for actions in itertools.product((0, 1), repeat=3):
        for successors in itertools.product((0, 1), repeat=3):
            state = 0
            probability = 1.0
            state_sum = 0
            for action, nxt in zip(actions, successors):
                pg = task.base[state] + task.delta[state] * action
                probability *= (p if action else 1 - p) * (pg if nxt else 1 - pg)
                state = nxt
                state_sum += state
            ret = task.offset + .075 * state_sum
            score = sum(action - p for action in actions)
            gradient = (ret - task.offset - .15) * score
            records.append((probability, ret, gradient))
    x = np.asarray(records)
    return {
        "mass": float(x[:, 0].sum()),
        "mean": float(x[:, 0] @ x[:, 1]),
        "gradient": float(x[:, 0] @ x[:, 2]),
        "return_variance": float(x[:, 0] @ (x[:, 1] ** 2) - (x[:, 0] @ x[:, 1]) ** 2),
        "gradient_variance": float(x[:, 0] @ (x[:, 2] ** 2) - (x[:, 0] @ x[:, 2]) ** 2),
        "support_return": [float(x[:, 1].min()), float(x[:, 1].max())],
        "support_gradient": [float(x[:, 2].min()), float(x[:, 2].max())],
    }


def crn_difference(task2: TaskSpec, task3: TaskSpec) -> dict:
    """Shared-uniform boundary-task contrast; diagnostic, not sampler access."""
    paths = [(0, 0, 0.0, 1.0)]
    for _ in range(3):
        new = []
        for state2, state3, total, probability in paths:
            for action in (0, 1):
                p2 = task2.base[state2] + task2.delta[state2] * action
                p3 = task3.base[state3] + task3.delta[state3] * action
                joint = ((1, 1, min(p2, p3)), (1, 0, max(0.0, p2 - p3)),
                         (0, 1, max(0.0, p3 - p2)), (0, 0, 1 - max(p2, p3)))
                for next2, next3, pt in joint:
                    if pt > 0:
                        new.append((next2, next3, total + .075 * (next2 - next3), probability * .5 * pt))
        paths = new
    differences = np.asarray([task2.offset - task3.offset + path[2] for path in paths])
    probabilities = np.asarray([path[3] for path in paths])
    mean = probabilities @ differences
    return {
        "mean_return2_minus_return3": float(mean),
        "variance": float(probabilities @ (differences - mean) ** 2),
        "min": float(differences.min()), "max": float(differences.max()),
        "path_probability_sum": float(probabilities.sum()),
        "scope": "Same global action and transition uniforms across tasks. Diagnostic only; primary sampler uses independent task streams.",
    }


def evaluate_pool(pool: TaskPool) -> dict:
    """Exact population references and checks; intended only for runner evaluation."""
    k = pool.tail_count
    if not 1 <= k < len(pool.tasks):
        raise ValueError("tail_count must be between one and number of tasks minus one")
    means, gradients, references, differences = [], [], [], []
    errors = []
    for task in pool.tasks:
        value, gradient = state_value_gradient(task.base, task.delta, 0.0)
        mean = task.offset + value
        exact = enumerate_paths(task)
        finite_difference = (state_value_gradient(task.base, task.delta, 1e-5)[0]
                             - state_value_gradient(task.base, task.delta, -1e-5)[0]) / 2e-5
        errors.extend((abs(exact["mass"] - 1), abs(exact["mean"] - mean),
                       abs(exact["gradient"] - gradient), abs(finite_difference - gradient)))
        if max(errors[-4:]) > 1e-10:
            raise AssertionError("Exact DP/path/finite-difference reference disagreement")
        if not (task.offset >= 0 and task.offset + .225 <= 1):
            raise AssertionError("Return law escaped its known [0,1] envelope")
        if not (exact["support_gradient"][0] >= -.225 - 1e-13
                and exact["support_gradient"][1] <= .225 + 1e-13):
            raise AssertionError("Reference gradient support escaped its known envelope")
        means.append(mean)
        gradients.append(gradient)
        references.append(exact)
        differences.append(finite_difference)
    mean_array, gradient_array = np.asarray(means), np.asarray(gradients)
    tail = np.argsort(mean_array, kind="stable")[:k]
    initial_cvar = float(mean_array[tail].mean())
    changes = {}
    for step in (.01, .1, .3):
        next_means = np.asarray([task.offset + state_value_gradient(task.base, task.delta, step)[0]
                                 for task in pool.tasks])
        cvar = float(np.sort(next_means)[:k].mean())
        changes[str(step)] = {"task_means": next_means.tolist(), "task_cvar": cvar,
                              "gain": float(cvar - initial_cvar)}
    return {
        "name": pool.name, "condition": pool.condition, "epsilon": float(pool.epsilon),
        "mean": mean_array.tolist(), "gradient": gradient_array.tolist(),
        "true_tail": tail.tolist(), "true_derivative": float(gradient_array[tail].mean()),
        "initial_task_cvar": initial_cvar, "finite_step_diagnostic": changes,
        "exact_reference_checks": {
            "passed": True, "maximum_error": float(max(errors, default=0.0)),
            "path_reference_per_task": references, "finite_difference_gradient": differences,
            "paths_per_task": 64, "finite_difference_step": 1e-5,
        },
        "CRN_boundary_difference_diagnostic": crn_difference(pool.tasks[1], pool.tasks[2]),
        "local_derivative_only": True,
    }
