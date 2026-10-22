"""Independent route-control edge tests and read-only source/protocol audit.

Fake observation streams test control flow and accounting, not statistical
performance. Exact path enumeration additionally checks the arbitrary-theta
directional score and its declared envelope. No main source/result is edited.
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from directional_next.stage3_update import update_routes as routes
from directional_next.stage3_update.update_sampling import known_bounds

CHECKS, MAX_ERROR = 0, 0.0


def check(value, message):
    global CHECKS
    CHECKS += 1
    if not bool(value):
        raise AssertionError(message)


def close(actual, expected, message, tolerance=1e-12):
    global MAX_ERROR
    a, b = np.asarray(actual), np.asarray(expected)
    check(a.shape == b.shape, message+" shape")
    check(np.isfinite(a).all() and np.isfinite(b).all(), message+" finite")
    error = float(np.max(np.abs(a-b))) if a.size else 0.
    MAX_ERROR = max(MAX_ERROR, error)
    check(error <= tolerance, message+f" error={error}")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independent_schedule(active, block, cap):
    n = len(active)
    ids = [i for i in range(n) if active[i]]
    counts, history = np.zeros(n, dtype=int), []
    while counts.sum() < cap:
        amount = min(block, cap-int(counts.sum()))
        minimum = 1 if amount >= n else 0
        increment = np.full(n, minimum, dtype=int)
        leftover = amount-n*minimum
        quotient, remainder = divmod(leftover, len(ids))
        increment[ids] += quotient
        increment[ids[:remainder]] += 1
        counts += increment
        history.append(counts.copy())
    return np.asarray(history)


def schedule_checks():
    cases = 0
    for active in ([True, True, True, False], [False, False, True, False], [True]*4):
        for block in (4, 13, 4096):
            for cap in (4, 5, 7, 8, 15, 4095, 4096, 4097, 8193, 10007):
                actual = np.asarray(routes.fixed_schedule(active, block, cap))
                expected = independent_schedule(active, block, cap)
                close(actual, expected, "exact precommitted full/partial rounds", tolerance=0)
                check(actual[-1].sum() == cap and np.all(actual > 0), "positive counts and exact schedule cap")
                check(np.all(np.diff(actual, axis=0) >= 0), "monotone route counts")
                cases += 1
    return {"fixed_schedule_edge_cases": cases, "partial_rounds_below_task_count_included": True}


class FakeStream:
    """Exposes only fixed theta/d and observed means; no population fields."""
    def __init__(self, returns, scores, theta=0., d=1.):
        self.theta, self.d = float(theta), float(d)
        self.returns, self.scores = np.asarray(returns), np.asarray(scores)
        self.requests = []

    def observe(self, counts):
        counts = np.asarray(counts)
        check(counts.dtype.kind in "iu" and np.all(counts > 0), "route asks for positive integer counts")
        self.requests.append(counts.copy())
        return self.returns.copy(), self.scores.copy()

    def __getattr__(self, name):
        raise AssertionError("Unexpected observation stream access: "+name)


def fake_pool():
    return SimpleNamespace(tasks=tuple(SimpleNamespace(offset=x) for x in (.1, .35, .36, .8)), tail_count=2)


def route_edge_checks(base):
    pool = fake_pool()
    proposal = {"samples": 1024, "direction": 1}
    old = np.array([.25, .5, .51, .91])
    better, worse = old+np.array([.05, .05, .05, 0]), old-np.array([.05, .05, .05, 0])
    records = []

    # A negative local screen does not consume finite samples, and does not
    # become a finite-value rejection even when a hypothetical candidate helps.
    negative_stream = FakeStream(old, [-.12]*4)
    negative, negative_h = routes.run_direction_screen(pool, negative_stream, base)
    check(negative["sign"] == -1 and negative["action"] == "local_screen_out", "negative screen exits locally")
    check(not negative["finite_nonimprovement_certificate"], "negative derivative is not finite-value rejection")
    screened_out = routes.assemble_route("screened_value", proposal, base, screen=negative)
    check(screened_out["outcome"] == "local_screen_out" and not screened_out["finite_nonimprovement_certified"], "screen-out route labels")
    check(not screened_out["accepted"] and not screened_out["censored"] and screened_out["finite_samples"] == 0, "screen-out is neither finite censor nor acceptance")
    check(screened_out["samples"] == 1024+negative["samples"] and screened_out["finite_lower"] is None and screened_out["finite_upper"] is None, "screen-out pays proposal and actual gate only")
    records.append({"name": "negative_gate", "screen": {k: negative[k] for k in ("action", "samples", "sign")}, "route": screened_out})

    # A positive local derivative can accompany a harmful finite update.
    positive_stream = FakeStream(old, [.12]*4, theta=.7, d=1.)
    positive, positive_h = routes.run_direction_screen(pool, positive_stream, base)
    check(positive["sign"] == 1 and positive["action"] == "proceed_positive", "positive screen proceeds")
    remaining = base["max_total_samples"]-proposal["samples"]-positive["samples"]
    candidate, current = FakeStream(worse, [0]*4, theta=1.7), FakeStream(old, [0]*4, theta=.7)
    harmful, harmful_h = routes.run_finite_value(pool, candidate, current, base, remaining, base["finite_screened_delta"])
    harmful_route = routes.assemble_route("screened_value", proposal, base, harmful, positive)
    check(harmful["decision"] == harmful_route["outcome"] == "reject" and harmful["upper"] < 0, "positive screen does not bypass finite-harm rejection")
    check(not harmful_route["accepted"] and harmful_route["finite_nonimprovement_certified"], "finite rejection flag is distinct from screen-out")
    check(harmful_route["samples"] == 1024+positive["samples"]+harmful["samples"], "harmful update pays every stage")
    close(candidate.requests, current.requests, "same counts across independent policies", tolerance=0)
    close(harmful["planned_counts"], independent_schedule([True, True, True, False], base["finite_block"]//2, remaining//2), "conditional remaining-budget plan", tolerance=0)
    records.append({"name": "positive_gate_finite_harm", "route": harmful_route})

    # The same finite evaluator accepts a strong positive candidate; the direct
    # route gets all .05 while the half-budget diagnostic gets .025.
    direct_records = {}
    for method, delta in (("direct_value", base["total_delta"]), ("direct_value_half", base["finite_screened_delta"])):
        finite, history = routes.run_finite_value(pool, FakeStream(better, [0]*4, theta=.3), FakeStream(old, [0]*4), base, base["max_total_samples"]-1024, delta)
        route = routes.assemble_route(method, proposal, base, finite)
        check(route["accepted"] and finite["lower"] > 0, "finite improvement accepted")
        check(route["screen_samples"] == 0 and route["samples"] == 1024+finite["samples"], "direct route pays no gate")
        check(route["total_delta"] == delta == finite["delta"], "direct and diagnostic confidence budgets")
        direct_records[method] = {"route": route, "finite": finite}
    check(direct_records["direct_value"]["finite"]["lower"] >= direct_records["direct_value_half"]["finite"]["lower"], "same observations with .025 give a wider interval")
    records.append({"name": "finite_positive", "routes": {k: v["route"] for k, v in direct_records.items()}})

    # Unresolved derivative evidence must pay the full gate and then continue.
    # The odd remaining route budget is rounded down once across the two policies.
    odd = dict(base, max_total_samples=20001, screen_budget=8192)
    gate, gate_h = routes.run_direction_screen(pool, FakeStream(old, [0]*4), odd)
    check(gate["sign"] == 0 and gate["samples"] == 8192 and gate["action"] == "fallback_undecided", "unresolved gate falls back after paid cap")
    candidate_zero, current_zero = FakeStream(old, [0]*4, theta=.3), FakeStream(old, [0]*4)
    remaining = odd["max_total_samples"]-1024-gate["samples"]
    finite, history = routes.run_finite_value(pool, candidate_zero, current_zero, odd, remaining, odd["finite_screened_delta"])
    unresolved = routes.assemble_route("screened_value", proposal, odd, finite, gate)
    check(finite["decision"] == "undecided" and unresolved["censored"] and not unresolved["accepted"], "zero observed gain remains censored")
    check(finite["samples"] == remaining-1 and finite["unused_odd_budget"] == 1 and unresolved["samples"] == 20000 and unresolved["unused_budget"] == 1, "odd route budget and every stage charged")
    check(len(finite["planned_counts"]) == len(candidate_zero.requests), "uncertified finite evaluator executes whole fixed plan")
    close(candidate_zero.requests, independent_schedule([True, True, True, False], odd["finite_block"]//2, remaining//2), "fallback finite plan independent of return values", tolerance=0)
    # Different observed outcomes change the stopping prefix, not the full plan.
    positive_again, _ = routes.run_finite_value(pool, FakeStream(better, [0]*4, theta=.3), FakeStream(old, [0]*4), odd, remaining, odd["finite_screened_delta"])
    check(positive_again["planned_counts"] == finite["planned_counts"], "full finite schedule unchanged by future observed values")
    records.append({"name": "unresolved_gate_and_odd_budget", "route": unresolved,
                    "screen_samples": gate["samples"], "finite_samples": finite["samples"], "unused_odd_budget": finite["unused_odd_budget"]})
    return {"fixtures": records, "scope": "Deterministic fake means/scores exercise branch logic, not claims that these fixtures arise from the H4 MDP or establish coverage."}


def score_checks():
    tasks = [SimpleNamespace(base=(.25, .75), delta=(-.05, -.05), offset=.1),
             SimpleNamespace(base=(.2, .7), delta=(.3, .25), offset=.3)]
    pool = SimpleNamespace(tasks=tuple(tasks), tail_count=1)
    combinations = 0
    for theta in (-2., -.3, .7, 2.):
        p = 1/(1+np.exp(-theta))
        for direction in (-1., .3, 1.):
            lo, hi, gl, gu = known_bounds(pool, theta, direction)
            for index, task in enumerate(tasks):
                expectation = 0.
                mass = 0.
                for bits in itertools.product((0, 1), repeat=6):
                    state, probability, total, action_score = 0, 1., 0, 0.
                    for action, successor in zip(bits[:3], bits[3:]):
                        transition = task.base[state]+task.delta[state]*action
                        probability *= (p if action else 1-p)*(transition if successor else 1-transition)
                        state = successor
                        total += state
                        action_score += action-p
                    reward = task.offset+.075*total
                    score = (reward-task.offset-.15)*direction*action_score
                    check(gl[index]-1e-15 <= score <= gu[index]+1e-15, "arbitrary-theta exact path score inside public envelope")
                    check(lo[index]-1e-15 <= reward <= hi[index]+1e-15, "return support valid at arbitrary theta")
                    expectation += probability*score
                    mass += probability
                # Independent complex-step differentiation of a transition DP.
                complex_p = 1/(1+np.exp(-(theta+1e-30j)))
                probability_one = np.asarray(task.base)+np.asarray(task.delta)*complex_p
                transition = np.column_stack((1-probability_one, probability_one))
                state = np.array([1., 0.], dtype=complex)
                value = complex(task.offset)
                for _ in range(3):
                    state = state@transition
                    value += .075*state[1]
                close(expectation, direction*value.imag/1e-30, "full-return LR score unbiased for fixed arbitrary direction")
                close(mass, 1., "exact path mass")
                combinations += 1
    return {"theta_direction_task_combinations": combinations, "paths_per_combination": 64,
            "baseline": "offset+.15, fixed independently of trajectory actions",
            "gradient_target": "d times derivative at the actual current theta; no theta=0-only score reused"}


def source_protocol_checks(cfg):
    check(cfg["screen_delta"]+cfg["finite_screened_delta"] == cfg["total_delta"] == .05, "screened route confidence budget partition")
    check(cfg["screen_delta"] == cfg["finite_screened_delta"] == .025, "finite half-budget diagnostic matches screened finite test")
    namespaces = [cfg[k] for k in ("proposal_namespace", "screen_namespace", "current_value_namespace", "candidate_value_namespace")]
    check(len(set(namespaces)) == 4, "four independent RNG namespaces")
    check(cfg["proposal_per_task"] == 256 and cfg["max_total_samples"] == 1000000, "fixed proposal charge and cap")
    check(cfg["improvement_threshold"] == 0 and cfg["primary_step"] == .3 and cfg["stress_step"] == 1., "strict primary/stress decisions fixed")
    check(cfg["finite_block"] % 2 == 0 and cfg["max_total_samples"]-4*cfg["proposal_per_task"]-cfg["screen_budget"] >= 8, "enough finite budget after worst-case gate")
    run_tree = ast.parse((HERE/"run_update.py").read_text(encoding="utf-8"))
    job = next(node for node in run_tree.body if isinstance(node, ast.FunctionDef) and node.name == "job")
    calls = {}
    for node in ast.walk(job):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.setdefault(node.func.id, []).append(node)
    check(len(calls["evaluate"]) == 1 and calls["evaluate"][0].lineno > max(node.lineno for node in calls["assemble_route"]), "evaluation-only DP attached after decisions")
    check(calls["run_direction_screen"][0].lineno < calls["run_finite_value"][0].lineno, "independent gate resolved before finite evaluation")
    for name in ("run_direction_screen", "run_finite_value", "assemble_route"):
        for call in calls[name]:
            names = {node.id for node in ast.walk(call) if isinstance(node, ast.Name)}
            check(not names.intersection({"truth", "gain", "local", "state_value_gradient", "evaluate", "true_tail"}), "no population values passed to "+name)
    route_tree = ast.parse((HERE/"update_routes.py").read_text(encoding="utf-8"))
    for function in (node for node in route_tree.body if isinstance(node, ast.FunctionDef)):
        names = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
        check(not names.intersection({"truth", "evaluate", "state_value_gradient", "true_tail", "true_gradient"}), "routes contain no truth-dependent stopping")
    functions = {node.name: node for node in route_tree.body if isinstance(node, ast.FunctionDef)}
    for name in ("run_direction_screen", "run_finite_value"):
        node = functions[name]
        schedule_lines = [x.lineno for x in ast.walk(node) if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "fixed_schedule"]
        observe_lines = [x.lineno for x in ast.walk(node) if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "observe"]
        check(len(schedule_lines) == 1 and schedule_lines[0] < min(observe_lines), "complete schedule precedes its route's observations: "+name)
    return {"namespaces": namespaces, "exact_truth_attached_after_route_decisions": True,
            "schedule_conditioning": "Candidate/proposal, independent gate and remaining budget may determine the whole plan; no finite-return observation determines allocation.",
            "shared_method_prefixes": "Allowed: different comparison methods may reuse prefixes. Candidate versus current and gate/proposal versus finite remain independently namespaced.",
            "diagnostic_half_budget": "Direct_value_half uses .025 total finite delta to isolate finite-CI-budget effects from screening costs."}


def main():
    output = HERE/"update_routes_verification.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite completed verification")
    started = time.perf_counter()
    cfg = json.loads((HERE/"protocol_development_2026-10-12.json").read_text(encoding="utf-8"))
    paths = [HERE/name for name in ("__init__.py", "finite_confidence.py", "update_sampling.py", "update_routes.py", "run_update.py", "protocol_development_2026-10-12.json", "verify_update_routes.py")]
    before = {str(path): sha(path) for path in paths}
    sections = {"source_and_protocol": source_protocol_checks(cfg), "schedules": schedule_checks(),
                "deterministic_route_edges": route_edge_checks(cfg), "arbitrary_theta_score": score_checks()}
    for path, digest in before.items():
        check(sha(path) == digest, "verified source/protocol unchanged")
    result = {"status": "passed", "checks": CHECKS, "maximum_numeric_error": MAX_ERROR,
              "runtime_seconds": time.perf_counter()-started, "sections": sections,
              "source_hashes": {Path(path).name: digest for path, digest in before.items()},
              "limitations": ["Fake-stream route fixtures test control flow, cost and semantics; they are not independent MDP experiments.",
                              "Full saved development/confirmation histories and RNG replay are separately audited by audit_update_results.py.",
                              "Static truth-reference code may define/evaluate the environment; no population value is passed into the inspected proposal/gate/finite decisions.",
                              "The screened route may discard an actually beneficial finite step after a negative local derivative; local_screen_out is deliberately not a finite nonimprovement certificate.",
                              "A schedule recomputed by another comparison method after shared-prefix data exist is still valid only because its inputs are support/proposal/independent-gate/budget, never those finite returns."]}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "checks", "maximum_numeric_error", "runtime_seconds")}, indent=2))


if __name__ == "__main__":
    main()
