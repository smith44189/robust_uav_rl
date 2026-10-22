"""Independent saved-route audit; no scientific implementation is imported.

Reconstructs policy expectations by matrices/complex step, actual rollout
prefixes with an independent vectorized direct-score simulator, fixed schedules,
screen/finite confidence arithmetic, route decisions, costs and summaries.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SUBSETS = np.array(list(itertools.combinations(range(4), 2)))
COMPLEMENTS = np.array([[j for j in range(4) if j not in subset] for subset in SUBSETS])
CHECKS = 0
MAX_ERROR = 0.0
HISTORY_ROWS = 0


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(condition, label):
    global CHECKS
    CHECKS += 1
    if not bool(condition):
        raise AssertionError(label)


def close(a, b, label, tolerance=2e-11):
    global MAX_ERROR
    a, b = np.asarray(a), np.asarray(b)
    check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), label + " shape/finiteness")
    error = float(np.max(np.abs(a - b))) if a.size else 0.0
    MAX_ERROR = max(MAX_ERROR, error)
    check(error <= tolerance, label + f" error={error}")


def matrix_value(task, theta):
    p = 1 / (1 + np.exp(-theta))
    good = np.asarray(task["base"]) + p * np.asarray(task["delta"])
    transition = np.column_stack((1 - good, good))
    state = np.array([1, 0], dtype=complex if np.iscomplexobj(theta) else float)
    total = 0
    for _ in range(3):
        state = state @ transition
        total += state[1]
    return task["offset"] + .075 * total


def environment(condition, epsilon):
    dynamics = [((.25, .75), (-.05, -.05)), ((.25, .75), (.25, .25)),
                ((.2, .7), (.3, .25)) if condition == "positive_boundary"
                else ((.25, .75), (-.2, -.5)), ((.25, .75), (-.2, -.5))]
    tasks = []
    for target, (base, delta) in zip((.25, .5, .5 + epsilon, .75), dynamics):
        task = {"base": base, "delta": delta, "offset": 0.0}
        task["offset"] = float(target - matrix_value(task, 0.0))
        tasks.append(task)
    return tasks


def truth(tasks, theta, direction, step):
    old = np.asarray([matrix_value(task, theta) for task in tasks])
    new = np.asarray([matrix_value(task, theta + direction * step) for task in tasks])
    gradients = np.asarray([np.imag(matrix_value(task, theta + 1e-20j)) / 1e-20 for task in tasks])
    tail = np.argsort(old, kind="stable")[:2]
    old_risk, new_risk = float(np.sort(old)[:2].mean()), float(np.sort(new)[:2].mean())
    return {"current_task_means": old.tolist(), "candidate_task_means": new.tolist(),
            "current_risk": old_risk, "candidate_risk": new_risk,
            "true_gain": new_risk - old_risk, "true_directional_derivative": float(direction * gradients[tail].mean()),
            "theta_candidate": theta + direction * step, "evaluation_only": True}


def compare_truth(saved, calculated):
    for key, value in calculated.items():
        if isinstance(value, bool):
            check(saved[key] == value, "truth evaluation-only flag")
        else:
            close(saved[key], value, "independent matrix reference " + key)


def support_design(tasks):
    lower = np.asarray([task["offset"] for task in tasks])
    upper = lower + .225
    valid = np.max(lower[SUBSETS], axis=1) <= np.min(upper[COMPLEMENTS], axis=1)
    active = np.zeros(4, dtype=bool)
    active[np.unique(SUBSETS[valid])] = True
    return lower, upper, valid, active


def apportion(active, total, minimum):
    weights = np.asarray(active, dtype=float)
    raw = (total - len(weights) * minimum) * weights / weights.sum()
    integer = np.floor(raw).astype(int) + minimum
    order = sorted(range(len(weights)), key=lambda i: (-(raw[i] - np.floor(raw[i])), i))
    for i in order[:total - int(integer.sum())]:
        integer[i] += 1
    return integer


def schedule(active, block, budget):
    planned, counts = [], np.zeros(4, dtype=int)
    while counts.sum() < budget:
        amount = min(block, budget - int(counts.sum()))
        counts = counts + apportion(active, amount, minimum=int(amount >= 4))
        check(np.all(counts > 0), "positive scheduled counts")
        planned.append(counts.copy())
    return np.asarray(planned)


def audit_screen(saved, history, tasks, cfg, direction):
    global HISTORY_ROWS
    HISTORY_ROWS += len(history)
    lower, upper, _, active = support_design(tasks)
    planned = schedule(active, cfg["screen_block"], cfg["screen_budget"])
    counts, mr, mg = history[:, :4], history[:, 4:8], history[:, 8:12]
    close(saved["planned_counts"], planned, "full screen precommitment", 0)
    close(counts, planned[:len(history)], "screen counts prefix", 0)
    p = 1 / (1 + np.exp(-cfg["theta_current"]))
    gradient_bound = np.nextafter(.45 * max(p, 1 - p) * abs(direction), np.inf)
    delta = cfg["screen_delta"]
    mean_radius = (upper - lower) * np.sqrt(np.log(8 * np.pi**2 * counts**2 / (3 * delta)) / (2 * counts))
    lm, um = np.maximum(lower, mr - mean_radius), np.minimum(upper, mr + mean_radius)
    feasible = np.max(lm[:, SUBSETS], axis=2) <= np.min(um[:, COMPLEMENTS], axis=2)
    rounds = np.arange(1, len(history) + 1)
    proxy = ((2 * gradient_bound)**2 / counts)[:, SUBSETS].sum(axis=2) / 4
    radius = np.sqrt(.5 * proxy * np.log(12 * np.pi**2 * rounds**2 / (3 * delta))[:, None])
    point = mg[:, SUBSETS].mean(axis=2)
    low = np.min(np.where(feasible, point - radius, np.inf), axis=1)
    high = np.max(np.where(feasible, point + radius, -np.inf), axis=1)
    order = np.argsort(mr, axis=1, kind="stable")
    rr = np.arange(len(history))[:, None]
    tail_known = np.max(um[rr, order[:, :2]], axis=1) < np.min(lm[rr, order[:, 2:]], axis=1)
    close(history[:, 12], low, "screen lower")
    close(history[:, 13], high, "screen upper")
    close(history[:, 14], tail_known.astype(int), "screen tail identity", 0)
    signs = np.where(low > 0, 1, np.where(high < 0, -1, 0))
    check(np.all(signs[:-1] == 0), "screen first crossing stops")
    sign = int(signs[-1])
    check(saved["sign"] == sign and saved["samples"] == int(counts[-1].sum()), "screen endpoint sign/cost")
    close(saved["counts"], counts[-1], "screen endpoint counts", 0)
    close(saved["lower"], low[-1], "screen endpoint lower")
    close(saved["upper"], high[-1], "screen endpoint upper")
    check(saved["checkpoints"] == len(history) and saved["delta"] == delta, "screen checkpoint/delta")
    check(saved["tail_identified_ever"] == bool(tail_known.any()), "screen tail-ever flag")
    check(saved["action"] == ("local_screen_out" if sign < 0 else "proceed_positive" if sign > 0 else "fallback_undecided"), "screen route action")
    check(not saved["finite_nonimprovement_certificate"], "local rejection not finite rejection")
    check(bool(sign) or int(counts[-1].sum()) == cfg["screen_budget"], "undecided screen uses cap then falls back")
    exact = truth(tasks, cfg["theta_current"], direction, cfg["primary_step"])
    return {"wrong_local_sign": bool(sign and sign * exact["true_directional_derivative"] <= 0),
            "interval_coverage_violations": int(np.sum((low > exact["true_directional_derivative"]) | (high < exact["true_directional_derivative"]))) }


def audit_finite(saved, history, tasks, cfg, budget, delta, true_gain):
    global HISTORY_ROWS
    HISTORY_ROWS += len(history)
    lower, upper, valid, active = support_design(tasks)
    subsets = SUBSETS[valid]
    pairs = len(subsets)**2
    planned = schedule(active, cfg["finite_block"] // 2, budget // 2)
    check(history.shape[1] == 15, "finite history layout")
    counts, mc, mo = history[:, :4], history[:, 4:8], history[:, 8:12]
    close(saved["planned_counts"], planned, "entire finite schedule including final partial", 0)
    close(counts, planned[:len(history)], "observed finite schedule prefix", 0)
    check(np.all(mc >= lower - 1e-12) and np.all(mc <= upper + 1e-12) and
          np.all(mo >= lower - 1e-12) and np.all(mo <= upper + 1e-12), "finite means inside public support")
    means_c, means_o = mc[:, subsets].mean(axis=2), mo[:, subsets].mean(axis=2)
    differences = means_c[:, :, None] - means_o[:, None, :]
    one_proxy = (((upper - lower)**2 / counts)[:, subsets]).sum(axis=2) / 4
    proxy = one_proxy[:, :, None] + one_proxy[:, None, :]
    rounds = np.arange(1, len(history) + 1)
    radius = np.sqrt(.5 * proxy * np.log(pairs * np.pi**2 * rounds**2 / (3 * delta))[:, None, None])
    low = np.min(np.max(differences - radius, axis=2), axis=1)
    high = np.max(np.min(differences + radius, axis=1), axis=1)
    support_lower = float(lower[subsets].mean(axis=1).min() - upper[subsets].mean(axis=1).min())
    support_upper = -support_lower
    low, high = np.maximum(low, support_lower), np.minimum(high, support_upper)
    estimate = means_c.min(axis=1) - means_o.min(axis=1)
    close(history[:, 12], low, "independent finite pair lower")
    close(history[:, 13], high, "independent finite pair upper")
    close(history[:, 14], estimate, "sample finite risk difference")
    threshold = cfg["improvement_threshold"]
    decisions = np.where(low > threshold, "accept", np.where(high <= threshold, "reject", "undecided"))
    check(np.all(decisions[:-1] == "undecided"), "first finite decision stops")
    decision = str(decisions[-1])
    check(saved["decision"] == decision and saved["samples"] == 2 * int(counts[-1].sum()), "finite endpoint decision/cost")
    close(saved["counts_per_policy"], counts[-1], "finite endpoint counts", 0)
    close(saved["lower"], low[-1], "finite endpoint lower")
    close(saved["upper"], high[-1], "finite endpoint upper")
    close(saved["estimate"], estimate[-1], "finite endpoint estimate")
    check(saved["checkpoints"] == len(history) and saved["delta"] == delta and saved["pair_count"] == pairs, "finite metadata")
    check(saved["active_mask"] == active.tolist() and saved["unused_odd_budget"] == budget % 2, "finite static mask/odd budget")
    check(saved["finite_update_certificate"] == (decision != "undecided"), "finite certificate flag")
    check(decision != "undecided" or saved["samples"] == budget - budget % 2, "finite censor exhausts available paired budget")
    return {"interval_coverage_violations": int(np.sum((low > true_gain) | (high < true_gain))),
            "wrong_accept": bool(decision == "accept" and true_gain <= threshold),
            "wrong_reject": bool(decision == "reject" and true_gain > threshold)}


def replay(tasks, theta, direction, seed, namespace, queries, snapshot):
    """Independent direct-score simulation in fixed8192chunks, no integer trick.

    A query is (counts, saved_R_means, saved_G_means_or_None). Exact generation
    costs are componentwise maximum counts; cached prefixes across methods are
    charged separately only at route level.
    """
    generated = np.max(np.asarray([q[0] for q in queries], dtype=int), axis=0)
    close(snapshot["generated_per_task"], generated, "exact-needed cache counts", 0)
    check(snapshot["unique_generated_trajectories"] == int(generated.sum()) and
          snapshot["actual_generated_action_transitions"] == 3 * int(generated.sum()), "cache actual cost")
    check(snapshot["namespace"] == namespace and snapshot["seed"] == seed and snapshot["theta"] == theta and snapshot["direction"] == direction, "cache independent-policy namespace metadata")
    p = 1 / (1 + np.exp(-theta))
    close(snapshot["action_probability"], p, "cache Bernoulli probability")
    for i, task in enumerate(tasks):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i, namespace]))
        cumulative_r, cumulative_g = np.zeros(generated[i] + 1), np.zeros(generated[i] + 1)
        start = 0
        while start < generated[i]:
            stop = min(int(generated[i]), start + 8192)
            amount = stop - start
            random = rng.random((amount, 3, 2))
            state, state_sum, score = np.zeros(amount, dtype=int), np.zeros(amount), np.zeros(amount)
            for t in range(3):
                action = (random[:, t, 0] < p).astype(int)
                probability = np.where(state == 0, task["base"][0], task["base"][1]) + np.where(state == 0, task["delta"][0], task["delta"][1]) * action
                state = (random[:, t, 1] < probability).astype(int)
                state_sum += state
                score += action - p
            returns = task["offset"] + .075 * state_sum
            gradients = (returns - task["offset"] - .15) * direction * score
            cumulative_r[start + 1:stop + 1] = cumulative_r[start] + np.cumsum(returns)
            cumulative_g[start + 1:stop + 1] = cumulative_g[start] + np.cumsum(gradients)
            start = stop
        for counts, mean_r, mean_g in queries:
            n = np.asarray(counts, dtype=int)[i]
            close(np.asarray(mean_r)[i], cumulative_r[n] / n, "independent sampled return prefix")
            if mean_g is not None:
                close(np.asarray(mean_g)[i], cumulative_g[n] / n, "independent direct LR-score prefix")
    return int(generated.sum())


def history_queries(history, gradient):
    return [(row[:4].astype(int), row[4:8], row[8:12] if gradient else None) for row in history]


def audit_proposal(proposal, tasks, cfg):
    close(proposal["counts"], np.full(4, cfg["proposal_per_task"]), "fixed proposal sample counts", 0)
    mr, mg = np.asarray(proposal["return_means"]), np.asarray(proposal["gradient_means"])
    tail = np.argsort(mr, kind="stable")[:2]
    derivative = float(mg[tail].mean())
    direction = 1 if derivative >= 0 else -1
    check(proposal["direction"] == direction and proposal["estimated_tail"] == tail.tolist(), "sampled-only direction proposal")
    close(proposal["estimated_tail_gradient"], derivative, "proposal mean score")
    close(proposal["selected_direction_estimated_derivative"], direction * derivative, "selected direction empirical score")
    check(proposal["theta"] == cfg["theta_current"] and proposal["namespace"] == cfg["proposal_namespace"] and proposal["gradient_means_direction"] == 1, "proposal policy/score namespace")
    check(proposal["samples"] == 4 * cfg["proposal_per_task"] and proposal["sample_only_proposal"], "proposal budget and no-truth label")
    return direction


def audit_route(row, proposal, screen, finite, truth_record, cfg):
    method = row["method"]
    screened = method == "screened_value"
    screen_out = screened and screen["sign"] < 0
    outcome = "local_screen_out" if screen_out else finite["decision"]
    screen_cost = screen["samples"] if screened else 0
    finite_cost = 0 if screen_out else finite["samples"]
    total = proposal["samples"] + screen_cost + finite_cost
    check(row["outcome"] == outcome and row["accepted"] == (outcome == "accept") and row["censored"] == (outcome == "undecided"), "route outcome distinctions")
    check(row["proposal_samples"] == proposal["samples"] and row["screen_samples"] == screen_cost and row["finite_samples"] == finite_cost, "fully charged route components")
    check(row["samples"] == total <= cfg["max_total_samples"] and row["unused_budget"] == cfg["max_total_samples"] - total, "route overall budget")
    expected_delta = cfg["finite_screened_delta"] if method == "direct_value_half" else cfg["total_delta"]
    check(row["total_delta"] == expected_delta, "route confidence budget")
    check(row["finite_nonimprovement_certified"] == (outcome == "reject") and row["local_screen_out_is_not_finite_rejection"] == screen_out, "negative screen separated from finite rejection")
    for field, key in (("finite_lower", "lower"), ("finite_upper", "upper")):
        if screen_out:
            check(row[field] is None, "screen-only has no finite bound")
        else:
            close(row[field], finite[key], "route finite endpoint")
    check(row["direction"] == proposal["direction"] and row["sample_only_proposal"], "all routes share sampled proposal")
    gain, local = truth_record["true_gain"], truth_record["true_directional_derivative"]
    beneficial = gain > cfg["improvement_threshold"]
    close(row["true_gain"], gain, "route true finite gain")
    close(row["true_directional_derivative"], local, "route true local derivative")
    check(row["beneficial_proposal"] == beneficial and row["harmful_accepted"] == (row["accepted"] and not beneficial), "actual finite benefit flags")
    check(row["beneficial_missed"] == (not row["accepted"] and beneficial) and row["finite_false_rejection"] == (outcome == "reject" and beneficial), "missed benefit/rejection flags")
    close(row["retained_risk"], truth_record["candidate_risk"] if row["accepted"] else truth_record["current_risk"], "actual retained policy risk")
    close(row["retained_gain"], gain if row["accepted"] else 0.0, "actual retained policy gain")
    check(row["positive_local_but_nonbeneficial"] == (local > 0 and not beneficial), "local-positive finite-negative distinction")


def summarize(rows):
    groups = []
    for key in sorted({(r["case"], r["step"], r["method"]) for r in rows}):
        selected = [r for r in rows if (r["case"], r["step"], r["method"]) == key]
        groups.append({"case": key[0], "step": key[1], "method": key[2], "runs": len(selected),
                       "mean_total_samples": float(np.mean([r["samples"] for r in selected])),
                       "mean_finite_samples": float(np.mean([r["finite_samples"] for r in selected])),
                       "mean_screen_samples": float(np.mean([r["screen_samples"] for r in selected])),
                       "accepted": sum(r["accepted"] for r in selected), "censored": sum(r["censored"] for r in selected),
                       "finite_rejected": sum(r["finite_nonimprovement_certified"] for r in selected),
                       "locally_screened_out": sum(r["outcome"] == "local_screen_out" for r in selected),
                       "harmful_accepted": sum(r["harmful_accepted"] for r in selected),
                       "beneficial_proposals": sum(r["beneficial_proposal"] for r in selected),
                       "beneficial_missed": sum(r["beneficial_missed"] for r in selected),
                       "mean_retained_gain": float(np.mean([r["retained_gain"] for r in selected])),
                       "mean_retained_risk": float(np.mean([r["retained_risk"] for r in selected]))})
    return groups


def source_flow_audit():
    tree = ast.parse((HERE / "run_update.py").read_text(encoding="utf-8"))
    job = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "job")
    calls = [(node.func.id, node.lineno) for node in ast.walk(job) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
    line = lambda name: [n for function, n in calls if function == name]
    check(max(line("run_direction_screen")) < min(line("run_finite_value")), "source gate completes before finite route")
    constructors = line("OnPolicyTrajectoryStreams")
    check(len(constructors) == 3 and sorted(constructors)[1] > max(line("run_direction_screen")), "finite streams constructed after screen")
    check(min(line("evaluate")) > max(line("run_finite_value")), "population evaluation attached after decisions")
    route_tree = ast.parse((HERE / "update_routes.py").read_text(encoding="utf-8"))
    imported = [node.module or "" for node in ast.walk(route_tree) if isinstance(node, ast.ImportFrom)]
    check(not any("reference" in module or "evaluation" in module for module in imported), "decision module has no exact-reference import")
    return {"screen_call_line": line("run_direction_screen")[0], "finite_call_line": line("run_finite_value")[0],
            "truth_evaluation_line": line("evaluate")[0], "scope": "Source dataflow plus recorded schedule/RNG replay; no reliance on timing claims from wall-clock metadata."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=HERE / "run_development_01")
    parser.add_argument("--output", type=Path, default=HERE / "update_development_audit.json")
    args = parser.parse_args()
    run = (args.run if args.run.is_absolute() else HERE / args.run).resolve()
    output = (args.output if args.output.is_absolute() else HERE / args.output).resolve()
    if run.parent != HERE or output.parent != HERE or output.suffix != ".json":
        raise ValueError("Input run and fresh audit JSON must be direct children of stage3_update")
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing audit")
    started = time.perf_counter()
    result, provenance = read(run / "results.json"), read(run / "provenance.json")
    cfg = result["protocol"]
    check(cfg == provenance["protocol"], "same recorded protocol")
    check(cfg["screen_delta"] + cfg["finite_screened_delta"] == cfg["total_delta"], "screened joint confidence union budget")
    namespaces = [cfg[k] for k in ("proposal_namespace", "screen_namespace", "current_value_namespace", "candidate_value_namespace")]
    check(len(set(namespaces)) == 4, "proposal/screen/two-policy streams are separate")
    protected = read(run / "protected_inputs.json")
    manifest = read(run / "artifact_manifest.json")["sha256"]
    before = {str(p): sha(p) for p in run.rglob("*") if p.is_file()}
    for name, digest in provenance["source_hashes"].items():
        check(sha(HERE / name) == digest, "frozen scientific source: " + name)
        before[str(HERE / name)] = digest
    for name, digest in protected.items():
        path = HERE.parent / name
        check(sha(path) == digest, "previous artifact: " + name)
        before[str(path)] = digest
    for name, digest in manifest.items():
        check(sha(run / name) == digest, "raw run manifest: " + name)
    check(set(manifest) == {str(p.relative_to(run)) for p in run.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"}, "complete raw manifest")
    source_flow = source_flow_audit()
    cases = {f"{condition}_eps{epsilon:g}": environment(condition, epsilon) for condition in cfg["conditions"] for epsilon in cfg["epsilons"]}
    expected_jobs = len(cases) * len(cfg["steps"]) * cfg["seeds"]
    expected_keys = {(name, step, method, cfg["seed_base"] + j) for name in cases for step in cfg["steps"] for method in cfg["methods"] for j in range(cfg["seeds"])}
    check(len(result["rows"]) == len(expected_keys) and {(r["case"], r["step"], r["method"], r["seed"]) for r in result["rows"]} == expected_keys, "complete all-case/step/seed/route grid")
    status = read(run / "status.json")
    check(result["status"] == status["status"] == "completed" and status["completed"] == status["total"] == expected_jobs, "completed run")
    references = read(run / "references.json")
    for name, tasks in cases.items():
        for direction in (-1, 1):
            for step in cfg["steps"]:
                compare_truth(references[f"{name}_d{direction}_step{step:g}"], truth(tasks, cfg["theta_current"], direction, step))
    master = {(r["case"], r["step"], r["method"], r["seed"]): r for r in result["rows"]}
    all_rows, unique_samples, hist_count = [], 0, 0
    screen_failures, screen_coverage, finite_coverage = 0, 0, 0
    step_common = {}
    for name, tasks in cases.items():
        for step in cfg["steps"]:
            for j in range(cfg["seeds"]):
                seed = cfg["seed_base"] + j
                folder = run / "cases" / f"{name}_step{step:g}"
                record = read(folder / f"seed_{seed}.json")
                with np.load(folder / f"seed_{seed}_histories.npz") as data:
                    histories = {key: data[key].copy() for key in data.files}
                details, caches = record["details"], record["cache_generation"]
                proposal, screen = details["proposal"], details["screen"]
                direction = audit_proposal(proposal, tasks, cfg)
                actual_truth = truth(tasks, cfg["theta_current"], direction, step)
                compare_truth(record["truth"], actual_truth)
                sc = audit_screen(screen, histories["screen"], tasks, cfg, direction)
                screen_failures += sc["wrong_local_sign"]
                screen_coverage += sc["interval_coverage_violations"]
                key = (name, seed)
                if key in step_common:
                    old_proposal, old_screen, old_history = step_common[key]
                    check(proposal == old_proposal and screen == old_screen and np.array_equal(histories["screen"], old_history), "same proposal and screen across both step sizes")
                else:
                    step_common[key] = (proposal, screen, histories["screen"].copy())
                current_queries, candidate_queries = [], []
                expected_history_names = {"screen"}
                check(len(record["rows"]) == len(cfg["methods"]), "all three routes recorded")
                for row in record["rows"]:
                    method = row["method"]
                    check(row == master[(name, step, method, seed)], "job row equals master row")
                    check(row["primary_step"] == (step == cfg["primary_step"]), "primary/stress step flag")
                    screen_out = method == "screened_value" and screen["sign"] < 0
                    if screen_out:
                        finite = None
                        check(method not in histories and method not in details, "negative gate creates no finite route history")
                    else:
                        finite = details[method]
                        history = histories[method]
                        expected_history_names.add(method)
                        budget = cfg["max_total_samples"] - proposal["samples"] - (screen["samples"] if method == "screened_value" else 0)
                        delta = cfg["total_delta"] if method == "direct_value" else cfg["finite_screened_delta"]
                        fin = audit_finite(finite, history, tasks, cfg, budget, delta, actual_truth["true_gain"])
                        finite_coverage += fin["interval_coverage_violations"]
                        candidate_queries.extend((r[:4].astype(int), r[4:8], None) for r in history)
                        current_queries.extend((r[:4].astype(int), r[8:12], None) for r in history)
                    audit_route(row, proposal, screen, finite, actual_truth, cfg)
                    all_rows.append(row)
                check(set(histories) == expected_history_names, "exact set of executed route histories")
                hist_count += len(histories)
                check(set(caches) == {"proposal", "screen", "current_value", "candidate_value"}, "four cache streams")
                check(caches["proposal"] == proposal["cost_snapshot"], "proposal cost snapshot preserved")
                unique_samples += replay(tasks, cfg["theta_current"], 1.0, seed, cfg["proposal_namespace"],
                                         [(proposal["counts"], proposal["return_means"], proposal["gradient_means"])], caches["proposal"])
                unique_samples += replay(tasks, cfg["theta_current"], direction, seed, cfg["screen_namespace"], history_queries(histories["screen"], True), caches["screen"])
                unique_samples += replay(tasks, cfg["theta_current"], direction, seed, cfg["current_value_namespace"], current_queries, caches["current_value"])
                unique_samples += replay(tasks, cfg["theta_current"] + direction * step, direction, seed, cfg["candidate_value_namespace"], candidate_queries, caches["candidate_value"])
    groups = summarize(all_rows)
    check(groups == result["groups"], "all aggregate outcomes/censored-inclusive costs recomputed")
    check(unique_samples == result["unique_generated_trajectories"] and 3 * unique_samples == result["actual_generated_action_transitions"], "actual generation total")
    check(sum(r["samples"] for r in all_rows) == result["charged_logical_trajectories_all_routes"], "logical route costs include all components")
    check(result["protected_previous_files"] == len(protected) and result["previous_files_unchanged"] and result["scientific_sources_unchanged"], "producer preservation metadata")
    for path, digest in before.items():
        check(sha(path) == digest, "all audit inputs unchanged")
    report = {"status": "passed", "run": run.name, "checks": CHECKS, "maximum_numeric_error": MAX_ERROR,
              "runtime_seconds": time.perf_counter() - started, "jobs": expected_jobs, "routes": len(all_rows),
              "histories_checked": hist_count, "history_rows_recomputed": HISTORY_ROWS,
              "actual_trajectory_prefixes_regenerated": unique_samples, "action_transitions_regenerated": 3 * unique_samples,
              "logical_route_samples": sum(r["samples"] for r in all_rows),
              "protected_previous_files": len(protected), "input_files_unchanged": len(before),
              "screen_wrong_signs": int(screen_failures), "screen_interval_violation_rows": int(screen_coverage),
              "finite_interval_violation_rows": int(finite_coverage),
              "harmful_acceptances": sum(r["harmful_accepted"] for r in all_rows),
              "false_finite_rejections": sum(r["finite_false_rejection"] for r in all_rows),
              "source_flow": source_flow, "groups": groups, "scientific_source_hashes": provenance["source_hashes"],
              "independence": "No scientific implementation imports. Independent matrices/complex-step, direct-score genuine trajectory RNG replay, confidence arithmetic, schedule and aggregate reconstruction.",
              "limitations": ["A positive gate alone never accepts the finite policy update; only a finite-value lower bound does.",
                              "A negative local gate is not a finite nonimprovement certificate; missed beneficial proposals remain reported.",
                              "Censored outcomes stay in cost, acceptance and retained-gain summaries.",
                              "Actual generation sums all paired-job cache generation, including the screen even when comparing a direct-only route; logical route costs charge only that route's observations.",
                              "Steps deliberately share proposal/screen seed prefixes, recomputed in separate jobs; unique cache generation is a within-job count, not a count of globally distinct seed-index draws.",
                              "No observed coverage violation is an engineering check, not an empirical proof of the confidence theorem."],
              "auditor_source_sha256": sha(__file__)}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "checks", "maximum_numeric_error", "runtime_seconds", "jobs", "routes", "history_rows_recomputed", "input_files_unchanged")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
