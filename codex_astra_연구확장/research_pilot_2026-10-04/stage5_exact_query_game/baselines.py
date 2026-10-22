"""Classical query policies and exact fixed-policy evaluation; no learning."""
from __future__ import annotations

from fractions import Fraction as F
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from game import GameSpec, build_game, solve_game


def behavior_at(info, realization):
    parent = realization[info["parent_sequence"]]
    if parent <= 1e-12:
        return {a: float(a == min(info["actions"])) for a in info["actions"]}
    probabilities = {a: max(0., float(realization[s] / parent)) for a, s in info["actions"].items()}
    total = sum(probabilities.values())
    assert abs(total - 1.) < 1e-7
    return {a: p / total for a, p in probabilities.items()}


def realization_from_behavior(game, policy):
    x = np.zeros(game.A.shape[0])
    x[0] = 1.
    for info in game.defender_infos:
        probs = policy(info)
        assert set(probs) == set(info["actions"])
        assert min(probs.values()) >= -1e-10 and abs(sum(probs.values()) - 1.) < 1e-8
        for action, seq in info["actions"].items():
            x[seq] = x[info["parent_sequence"]] * probs[action]
    assert np.max(np.abs(game.E @ x - game.e)) < 1e-8
    return x


def query_equalities(game, probability):
    rows, cols, vals, count = [], [], [], 0
    for info in game.defender_infos:
        if info["phase"] != "query" or 1 not in info["actions"]:
            continue
        prob = float(probability(info))
        assert 0 <= prob <= 1
        rows.extend([count, count])
        cols.extend([info["actions"][1], info["parent_sequence"]])
        vals.extend([1., -prob])
        count += 1
    G = sparse.coo_matrix((vals, (rows, cols)), shape=(count, game.A.shape[0])).tocsr()
    return G, np.zeros(count)


def evaluate_policy(game, x):
    """Exact attacker LP for a fixed defender realization plan."""
    started = perf_counter()
    payoff = np.asarray(game.A.T @ x).reshape(-1)
    answer = linprog(-payoff, A_eq=game.F, b_eq=game.f, bounds=(0., None),
                     options={"primal_feasibility_tolerance": 1e-9,
                              "dual_feasibility_tolerance": 1e-9})
    assert answer.success, answer.message
    y = answer.x
    flow = float(np.max(np.abs(game.F @ y - game.f)))
    assert flow < 1e-7 and np.min(y) > -1e-7
    return {"value": float(-answer.fun), "attacker_realization": y,
            "flow_residual": flow, "seconds": perf_counter() - started}


def deterministic(info, action):
    assert action in info["actions"]
    return {a: float(a == action) for a in info["actions"]}


class QueryOnlyDP:
    """Bayesian optimal controller when all cheap observations are discarded."""

    def __init__(self, spec):
        self.spec = spec
        self.p = F(str(spec.p))
        self.weights = tuple(F(str(w)) for w in spec.weights)
        self.control_cost = F(str(spec.control_cost))

    @lru_cache(None)
    def control(self, t, belief, budget):
        values = []
        for u in (0, 1):
            post = belief if u == 0 else 1 - belief
            nxt = self.p + (1 - 2 * self.p) * post
            future = self.value(t + 1, nxt, budget)[0]
            values.append(self.weights[t] * post + self.control_cost * u + future)
        action = int(values[1] < values[0])
        return values[action], action

    @lru_cache(None)
    def value(self, t, belief, budget):
        if t == self.spec.horizon:
            return F(0), 0
        unqueried = self.control(t, belief, budget)[0]
        if budget == 0:
            return unqueried, 0
        queried = ((1 - belief) * self.control(t, F(0), budget - 1)[0]
                   + belief * self.control(t, F(1), budget - 1)[0])
        return (queried, 1) if queried < unqueried else (unqueried, 0)

    def __call__(self, info):
        belief = self.p
        for _, q, answer, u in info["history"]:
            if q:
                belief = F(answer)
            post = belief if u == 0 else 1 - belief
            belief = self.p + (1 - 2 * self.p) * post
        if info["phase"] == "query":
            action = self.value(info["t"], belief, info["remaining_queries"])[1]
        else:
            if info["query_action"]:
                belief = F(info["query_result"])
            action = self.control(info["t"], belief, info["remaining_queries"])[1]
        return deterministic(info, action)


def compatible_support(spec, history, current_y):
    """All possible (current x, attack units left AFTER current message).

    Only support is retained, not a Bayesian distribution over adversary intent.
    Every past query and control is respected. No unobserved reward is used.
    """
    pairs = {(0, spec.attack_budget)}
    allowed_w = [w for w, p in ((0, 1 - spec.p), (1, spec.p)) if p > 0]
    for index in range(len(history) + 1):
        y = current_y if index == len(history) else history[index][0]
        after = set()
        for post, budget in pairs:
            for w in allowed_w:
                x = post ^ w
                for flip in range(min(1, budget) + 1):
                    if x ^ flip == y:
                        after.add((x, budget - flip))
        if index == len(history):
            return tuple(sorted(after))
        _, query, answer, control = history[index]
        pairs = {(x ^ control, budget) for x, budget in after if not query or x == answer}
    raise AssertionError("Unreachable")


class SupportLookahead:
    """Receding-horizon robust support planner, conservatively maximizing root pairs.

    It solves an exact LOCAL game. That game is an approximation to the original
    conditional stochastic game because posterior probabilities are discarded.
    No learned parameters. The same local query/control plan is used for a stage.
    """

    def __init__(self, spec, depth, shared_cache):
        self.spec, self.depth, self.cache = spec, depth, shared_cache
        self.new_solve_count, self.new_solve_seconds = 0, 0.
        self.calls = 0

    def __call__(self, info):
        self.calls += 1
        support = compatible_support(self.spec, info["history"], info["current_y"])
        assert support
        t = info["t"]
        budget = self.spec.query_budget - sum(h[1] for h in info["history"])
        depth = min(self.depth, self.spec.horizon - t)
        weights = tuple(self.spec.weights[t:t + depth])
        key = (self.spec.p, self.spec.control_cost, weights, budget, support, info["current_y"])
        if key not in self.cache:
            started = perf_counter()
            local_spec = GameSpec(depth, self.spec.p, weights,
                                  max(c for _, c in support), budget, self.spec.control_cost,
                                  initial_support=support, initial_observation=info["current_y"])
            local = build_game(local_spec)
            solution = solve_game(local)
            policy = {}
            for local_info in local.defender_infos:
                if local_info["t"] != 0:
                    continue
                slot = (local_info["phase"], local_info["query_action"], local_info["query_result"])
                policy[slot] = behavior_at(local_info, solution["defender_realization"])
            elapsed = perf_counter() - started
            self.cache[key] = {"policy": policy, "seconds": elapsed, "value": solution["value"],
                               "maximum_residual": solution["maximum_residual"], "stats": local.stats}
            self.new_solve_count += 1
            self.new_solve_seconds += elapsed
        slot = (info["phase"], info["query_action"], info["query_result"])
        return self.cache[key]["policy"][slot]
