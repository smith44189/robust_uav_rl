"""Read-only independent audit of the first 288-arm development experiment.

No current scientific module is imported. Arithmetic, finite-path references,
sample reconstruction, aggregate summaries and portfolio accounting are rebuilt
here. The frozen legacy runner is imported without bytecode writes solely for
the explicitly requested anomalous-seed regression comparison.
"""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE / "run_stage1_01"
OUT = HERE / "stage1_results_audit.json"
SUBSETS = np.array(list(itertools.combinations(range(4), 2)))
OUTSIDE = np.array([[i for i in range(4) if i not in s] for s in SUBSETS])
CHECKS = 0
MAX_ERROR = 0.0
HISTORY_ROWS = 0


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(condition, message):
    global CHECKS
    CHECKS += 1
    if not bool(condition):
        raise AssertionError(message)


def close(actual, expected, label, atol=2e-12):
    global MAX_ERROR
    a, b = np.asarray(actual), np.asarray(expected)
    check(a.shape == b.shape, label + ": shape")
    check(np.array_equal(np.isposinf(a), np.isposinf(b)) and
          np.array_equal(np.isneginf(a), np.isneginf(b)), label + ": infinity")
    finite = np.isfinite(a) & np.isfinite(b)
    error = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0
    MAX_ERROR = max(MAX_ERROR, error)
    check(not np.isnan(a).any() and not np.isnan(b).any() and error <= atol, label + f": error {error}")


def endpoint(actual, expected, label):
    if expected is None:
        check(actual is None, label)
    else:
        close(actual, expected, label)


def environment(condition, epsilon):
    """Reconstruct reward-law offsets by a two-state transition-matrix DP."""
    dynamics = [((.25, .75), (-.05, -.05)), ((.25, .75), (.25, .25)),
                ((.2, .7), (.3, .25)) if condition == "positive_boundary"
                else ((.25, .75), (-.2, -.5)), ((.25, .75), (-.2, -.5))]
    targets = [.25, .5, .5 + epsilon, .75]
    tasks = []
    for target, (base, delta) in zip(targets, dynamics):
        probabilities = np.asarray(base) + .5 * np.asarray(delta)
        transition = np.column_stack((1 - probabilities, probabilities))
        state = np.array([1.0, 0.0])
        expected_state_return = 0.0
        for _ in range(3):
            state = state @ transition
            expected_state_return += .075 * state[1]
        offset = target - expected_state_return
        records = []
        for bits in itertools.product((0, 1), repeat=6):
            state, total, score, probability = 0, 0, 0.0, 1.0
            for action, successor in zip(bits[:3], bits[3:]):
                pg = base[state] + delta[state] * action
                probability *= .5 * (pg if successor else 1 - pg)
                state = successor
                total += successor
                score += action - .5
            ret = offset + .075 * total
            records.append((probability, ret, (ret - offset - .15) * score))
        paths = np.asarray(records)
        check(abs(paths[:, 0].sum() - 1) < 1e-13, "path probability mass")
        tasks.append({"base": base, "delta": delta, "offset": offset,
                      "mean": float(paths[:, 0] @ paths[:, 1]),
                      "gradient": float(paths[:, 0] @ paths[:, 2])})
    return tasks


def reconstruct(history, method, delta, tasks):
    """Recalculate all intervals, feasible subsets, and certificate signs."""
    global HISTORY_ROWS
    HISTORY_ROWS += len(history)
    check(history.ndim == 2 and history.shape[1] == 15, "history layout")
    counts = history[:, :4]
    mr, mg = history[:, 4:8], history[:, 8:12]
    check(np.all(counts >= 1) and np.all(counts == np.floor(counts)), "integer positive counts")
    check(np.all(np.diff(counts, axis=0) >= 0), "monotone counts")
    offsets = np.asarray([task["offset"] for task in tasks])
    # Reward-law upper-minus-lower reproduces the supplied known bounds; the
    # tiny IEEE difference from literal .225 is retained, not scientifically tuned.
    return_range = (offsets + .225) - offsets
    z = np.sqrt(np.log(8 * np.pi**2 * counts**2 / (3 * delta)) / (2 * counts))
    lm = np.maximum(offsets, mr - return_range * z)
    um = np.minimum(offsets + .225, mr + return_range * z)
    lg, ug = np.maximum(-.225, mg - .45 * z), np.minimum(.225, mg + .45 * z)
    feasible = np.ones((len(history), len(SUBSETS)), dtype=bool)
    for j, (inside, outside) in enumerate(zip(SUBSETS, OUTSIDE)):
        feasible[:, j] = np.max(lm[:, inside], axis=1) <= np.min(um[:, outside], axis=1)
    check(feasible.any(axis=1).all(), "at least one feasible tail")
    order = np.argsort(mr, axis=1)
    rowidx = np.arange(len(history))[:, None]
    known = np.max(um[rowidx, order[:, :2]], axis=1) < np.min(lm[rowidx, order[:, 2:]], axis=1)
    radius = None
    if method == "uniform_subset_sum":
        check(np.all(counts == counts[:, :1]), "equal counts for direct subset confidence")
        n = counts[:, 0]
        radius = .45 * np.sqrt(np.log(12 * np.pi**2 * n**2 / (3 * delta)) / (4 * n))
        averages = mg[:, SUBSETS].mean(axis=2)
        low = np.min(np.where(feasible, averages, np.inf), axis=1) - radius
        high = np.max(np.where(feasible, averages, -np.inf), axis=1) + radius
    elif method == "tail_identification_first":
        low = np.where(known, lg[rowidx, order[:, :2]].mean(axis=1), -np.inf)
        high = np.where(known, ug[rowidx, order[:, :2]].mean(axis=1), np.inf)
    elif method == "oracle_tail_known":
        tail = np.argsort([task["mean"] for task in tasks])[:2]
        low, high = lg[:, tail].mean(axis=1), ug[:, tail].mean(axis=1)
    else:
        low = np.min(np.where(feasible, lg[:, SUBSETS].mean(axis=2), np.inf), axis=1)
        high = np.max(np.where(feasible, ug[:, SUBSETS].mean(axis=2), -np.inf), axis=1)
    close(history[:, 12], low, "saved lower functional bound")
    close(history[:, 13], high, "saved upper functional bound")
    close(history[:, 14], known.astype(int), "saved tail-ID indicator", atol=0)
    signs = np.where(low > 0, 1, np.where(high < 0, -1, 0))
    check(np.all(signs[:-1] == 0), "no continued sampling after certificate")
    mu = np.asarray([task["mean"] for task in tasks])
    grad = np.asarray([task["gradient"] for task in tasks])
    mean_bad = np.any((mu < lm) | (mu > um), axis=1)
    if method == "uniform_subset_sum":
        gradient_bad = np.any(np.abs(mg[:, SUBSETS].mean(axis=2) - grad[SUBSETS].mean(axis=1)) > radius[:, None], axis=1)
    else:
        gradient_bad = np.any((grad < lg) | (grad > ug), axis=1)
    return {"counts": counts.astype(int), "mr": mr, "mg": mg, "lm": lm, "um": um, "lg": lg, "ug": ug,
            "low": low, "high": high, "known": known, "signs": signs, "radius": radius,
            "mean_bad": mean_bad, "gradient_bad": gradient_bad, "feasible": feasible}


def audit_row(row, rec, history, tasks, delta, cap, branch=False):
    final = -1
    true_gradient = np.mean([tasks[i]["gradient"] for i in np.argsort([t["mean"] for t in tasks])[:2]])
    sign = int(rec["signs"][final])
    check(row["sign"] == sign, "endpoint sign")
    check(row["censored"] == (sign == 0), "endpoint censor flag")
    check(row["samples"] == int(rec["counts"][final].sum()) <= cap, "endpoint charged samples")
    check(row["tail_identified"] == bool(rec["known"][final]), "final tail ID")
    check(row["tail_identified_ever"] == bool(rec["known"].any()), "ever tail ID")
    check(row["iterations"] == len(history) - 1, "endpoint iteration count")
    close(row["counts"], rec["counts"][final], "endpoint task counts", atol=0)
    close(row["return_estimates"], rec["mr"][final], "endpoint return estimates")
    close(row["gradient_estimates"], rec["mg"][final], "endpoint gradient estimates")
    close(row["delta"], delta, "delta", atol=0)
    close(row["true_gradient"], true_gradient, "truth-only derivative")
    for field, calculated in (("lower", rec["low"][final]), ("upper", rec["high"][final])):
        endpoint(row[field], float(calculated) if np.isfinite(calculated) else None, field)
    for field, key in (("mean_lower", "lm"), ("mean_upper", "um"), ("gradient_lower", "lg"), ("gradient_upper", "ug")):
        close(row["intervals"][field], rec[key][final], "endpoint " + field)
    endpoint(row["direct_subset_gradient_radius"], None if rec["radius"] is None else float(rec["radius"][final]), "subset radius")
    check(row["gradient_intervals_are_used_for_stopping"] == (rec["radius"] is None), "interval scope")
    check(row["false_certificate"] == bool(sign and sign * true_gradient <= 0), "false certificate")
    check(row["charged_action_transitions"] == 3 * row["samples"], "charged transitions")
    check(row["any_observed_confidence_event_violation"] == bool(rec["mean_bad"].any() or rec["gradient_bad"].any()), "coverage flag")
    check(row["mean_violation_rows"] == int(rec["mean_bad"].sum()), "mean violation rows")
    check(row["gradient_violation_rows"] == int(rec["gradient_bad"].sum()), "score violation rows")
    check(row["checked_history_rows"] == len(history), "coverage checked rows")
    check(row["privileged"] == (row["method"] == "oracle_tail_known") and row["local_certificate_only"], "scope labels")
    if not branch:
        check(bool(sign) or row["samples"] == cap, "standalone noncertificate reaches cap")
    expected_reason = "positive_certificate" if sign > 0 else "negative_certificate" if sign < 0 else "budget_exhausted" if row["samples"] == cap else None
    check(row["stop_reason"] == expected_reason, "stopping reason")


def expected_increment(method, previous, reconstruction, index, cfg, allowance):
    counts = previous.copy()
    if index == 0:
        return np.full(4, cfg["initial_samples_per_task"], dtype=int)
    if method == "uniform_subset_sum":
        counts += min(int(counts[0]), cfg["maximum_batch"], allowance // 4)
        return counts
    mr = reconstruction["mr"][index - 1]
    order = np.argsort(mr)
    if reconstruction["known"][index - 1]:
        chosen = [int(order[:2][np.argmin(counts[order[:2]])])]
    else:
        upper, lower = reconstruction["um"][index - 1], reconstruction["lm"][index - 1]
        chosen = [int(order[:2][np.argmax(upper[order[:2]])]), int(order[2:][np.argmin(lower[order[2:]])])]
    spent = 0
    for task in chosen:
        amount = min(int(counts[task]), cfg["maximum_batch"], allowance - spent)
        counts[task] += amount
        spent += amount
    return counts


def audit_portfolio(row, trace, reconstructions, histories, tasks, cfg):
    names = ("uniform_subset_sum", "tail_identification_first")
    check(set(row["branches"]) == set(names), "portfolio branch names")
    for name in names:
        audit_row(row["branches"][name], reconstructions[name], histories[name], tasks, cfg["delta"] / 2, cfg["max_total_samples"], branch=True)
    indices = dict.fromkeys(names, 0)
    current = {name: np.zeros(4, dtype=int) for name in names}
    total, previous_turn, turn_spent = 0, -1, 0
    for j, item in enumerate(trace):
        name = item["branch"]
        check(name in names, "trace branch")
        index = indices[name]
        if j < 2:
            check(name == names[j] and item["phase"] == "initialization" and item["turn"] == -1, "both initializations paid")
            allowance = cfg["max_total_samples"] - total
        else:
            turn = item["turn"]
            check(item["phase"] == "alternating" and turn >= 0 and name == names[turn % 2], "alternating branch identity")
            check(turn in (previous_turn, previous_turn + 1), "contiguous turn numbering")
            if turn != previous_turn:
                if previous_turn >= 0:
                    check(turn_spent == cfg["portfolio_quantum"], "completed prior quantum")
                turn_spent = 0
                previous_turn = turn
            allowance = min(cfg["portfolio_quantum"] - turn_spent, cfg["max_total_samples"] - total)
        before = current[name]
        after = reconstructions[name]["counts"][index]
        expected = expected_increment(name, before, reconstructions[name], index, cfg, allowance)
        close(after, expected, "portfolio allocation/budget increment", atol=0)
        close(item["task_counts_before"], before, "trace before counts", atol=0)
        close(item["task_counts_after"], after, "trace after counts", atol=0)
        increment = int((after - before).sum())
        check(0 < increment <= allowance and item["charged_increment"] == increment, "trace charged increment")
        total += increment
        if j >= 2:
            turn_spent += increment
        check(item["total_charged"] == total <= cfg["max_total_samples"], "trace cumulative budget")
        check(item["delta"] == cfg["delta"] / 2, "branch confidence split")
        sign = int(reconstructions[name]["signs"][index])
        check(item["sign"] == sign, "trace sign")
        for field, key in (("lower", "low"), ("upper", "high")):
            value = reconstructions[name][key][index]
            endpoint(item[field], float(value) if np.isfinite(value) else None, "trace " + field)
        check(j < 2 or not sign or j == len(trace) - 1, "first branch certificate stops portfolio")
        indices[name] += 1
        current[name] = after
    check(all(indices[name] == len(histories[name]) for name in names), "every branch history row has a paid trace entry")
    check(total == row["samples"] == sum(b["samples"] for b in row["branches"].values()), "all branch costs included")
    winner = None if not any(row["branches"][name]["sign"] for name in names) else next(name for name in names if row["branches"][name]["sign"])
    check(row["winner"] == winner, "portfolio winner")
    check(row["sign"] == (0 if winner is None else row["branches"][winner]["sign"]), "portfolio sign")
    check(row["delta"] == cfg["delta"] and row["portfolio_quantum"] == cfg["portfolio_quantum"], "portfolio declared settings")
    check(row["censored"] == (winner is None), "portfolio censor flag")
    check(row["tail_identified"] == any(b["tail_identified"] for b in row["branches"].values()), "portfolio final tail ID")
    check(row["tail_identified_ever"] == any(b["tail_identified_ever"] for b in row["branches"].values()), "portfolio ever tail ID")
    check(row["winner_tail_identified"] == (None if winner is None else row["branches"][winner]["tail_identified"]), "winner tail ID")
    for field in ("lower", "upper"):
        endpoint(row[field], None if winner is None else row["branches"][winner][field], "portfolio " + field)
    true = np.mean([tasks[i]["gradient"] for i in np.argsort([t["mean"] for t in tasks])[:2]])
    close(row["true_gradient"], true, "portfolio true derivative")
    check(row["false_certificate"] == bool(row["sign"] and row["sign"] * true <= 0), "portfolio false certificate")
    check(row["charged_action_transitions"] == 3 * total, "portfolio charged transitions")
    check(row["any_observed_confidence_event_violation"] == any(b["any_observed_confidence_event_violation"] for b in row["branches"].values()), "portfolio coverage flag")
    check(row["stop_reason"] == ("branch_certificate" if winner is not None else "budget_exhausted"), "portfolio stop reason")
    check(not row["privileged"] and row["local_certificate_only"], "portfolio scope labels")


def audit_cache(history_list, snapshot, tasks, seed, namespace, cap):
    """Independent RNG replay of *every* saved mean in each cache namespace."""
    generated = np.zeros(4, dtype=int)
    chunks = [[] for _ in range(4)]
    for history in history_list:
        for counts in history[:, :4].astype(int):
            for task, wanted in enumerate(counts):
                old = generated[task]
                if wanted > old:
                    new = min(cap, max(int(wanted), int(old) + 4096))
                    chunks[task].append(new - old)
                    generated[task] = new
    close(snapshot["generated_per_task"], generated, "cache read-ahead counts", atol=0)
    check(snapshot["unique_generated_trajectories"] == int(generated.sum()), "cache unique trajectories")
    check(snapshot["actual_generated_action_transitions"] == 3 * int(generated.sum()), "cache real transitions")
    check(snapshot["namespace"] == namespace and snapshot["generation_chunk"] == 4096 and snapshot["max_per_task"] == cap, "cache namespace/settings")
    for i, task in enumerate(tasks):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i] if namespace == 0 else [seed, i, namespace]))
        return_prefix = np.zeros(generated[i] + 1)
        score_prefix = np.zeros(generated[i] + 1)
        old = 0
        for amount in chunks[i]:
            draws = rng.random((amount, 3, 2))
            states = np.zeros(amount, dtype=int)
            visited_sum = np.zeros(amount)
            actions_sum = np.zeros(amount)
            for t in range(3):
                action = draws[:, t, 0] < .5
                good_probability = np.where(states == 0, task["base"][0], task["base"][1]) + np.where(states == 0, task["delta"][0], task["delta"][1]) * action
                states = (draws[:, t, 1] < good_probability).astype(int)
                visited_sum += states
                actions_sum += action - .5
            returns = task["offset"] + .075 * visited_sum
            gradients = (returns - task["offset"] - .15) * actions_sum
            stop = old + amount
            return_prefix[old + 1:stop + 1] = return_prefix[old] + np.cumsum(returns)
            score_prefix[old + 1:stop + 1] = score_prefix[old] + np.cumsum(gradients)
            old = stop
        for history in history_list:
            n = history[:, i].astype(int)
            close(history[:, 4 + i], return_prefix[n] / n, "all-history namespace return replay")
            close(history[:, 8 + i], score_prefix[n] / n, "all-history namespace score replay")
    return int(generated.sum())


def aggregate(rows):
    groups = []
    for case, method in sorted({(r["case"], r["method"]) for r in rows}):
        selected = [r for r in rows if r["case"] == case and r["method"] == method]
        costs = np.asarray([r["samples"] for r in selected])
        censored = sum(r["censored"] for r in selected)
        groups.append({"case": case, "method": method, "runs": len(selected),
                       "restricted_mean_samples": float(costs.mean()),
                       "median_charged_samples": float(np.median(costs)),
                       "median_stopping_cost": None if 2 * censored >= len(selected) else float(np.median(costs)),
                       "median_stopping_cost_status": "beyond_budget" if 2 * censored >= len(selected) else "observed",
                       "charged_samples_IQR": np.quantile(costs, [.25, .75]).tolist(),
                       "certificate_count": sum(bool(r["sign"]) for r in selected),
                       "censored_count": censored, "false_certificates": sum(r["false_certificate"] for r in selected),
                       "certified_without_any_tail_id": sum(bool(r["sign"]) and not r["tail_identified_ever"] for r in selected),
                       "observed_CI_violation_runs": sum(r["any_observed_confidence_event_violation"] for r in selected)})
    return groups


def original_anomaly_check(cfg, rows):
    selected = [r for r in rows if r["case"] == "positive_boundary_eps0.03" and
                r["method"] == "lookahead_functional" and r["censored"]]
    check(len(selected) == 1, "one newly observed clear-gap lookahead censor")
    path = HERE.parent / "nested_risk/directional_mdp/run_mdp.py"
    spec = importlib.util.spec_from_file_location("legacy_stage1_anomaly_audit", path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    outputs = []
    for saved in selected:
        game = legacy.create_games(cfg)[saved["case"]]
        streams = legacy.Streams(game, saved["seed"], cfg)
        for method in cfg["methods"]:
            if method == "portfolio_independent":
                break
            old_row, old_history = legacy.run_method(cfg, game, streams, method, saved["seed"])
            if method == saved["method"]:
                break
        with np.load(RUN / "cases" / saved["case"] / f"seed_{saved['seed']}_histories.npz") as data:
            new_history = data[saved["method"]]
        check(np.array_equal(old_history, new_history), "original new-seed history bitwise parity")
        check(old_row["samples"] == saved["samples"] and old_row["sign"] == saved["sign"] and old_row["counts"] == saved["counts"], "original endpoint parity")
        changed = np.diff(old_history[:, :4], axis=0)
        last_changes = [int(np.where(changed[:, i] > 0)[0][-1] + 1) if np.any(changed[:, i] > 0) else 0 for i in range(4)]
        outputs.append({"case": saved["case"], "seed": saved["seed"], "method": saved["method"],
                        "original_source_sha256": sha(path), "original_samples": old_row["samples"],
                        "original_sign": old_row["sign"], "original_counts": old_row["counts"],
                        "history_rows": len(old_history), "history_bitwise_equal": True,
                        "history_maximum_error": 0.0, "last_history_index_task_was_sampled": last_changes,
                        "interpretation": "The censor is reproduced by the frozen original heuristic, not caused by refactoring. Allocation concentrates on task 1 while other task estimates remain stale. No corrective parameter/source change was made."})
    return outputs


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing audit: {OUT}")
    started = time.perf_counter()
    result = read(RUN / "results.json")
    cfg = read(HERE / "protocol_stage1_2026-10-12.json")
    provenance = read(RUN / "provenance.json")
    protected = read(RUN / "protected_artifacts_before.json")
    manifest = read(RUN / "artifact_manifest.json")["sha256"]
    references = read(RUN / "references.json")
    before = {str(path): sha(path) for path in RUN.rglob("*") if path.is_file()}
    for name, digest in provenance["source_hashes"].items():
        check(sha(HERE / name) == digest, "frozen scientific source " + name)
        before[str(HERE / name)] = digest
    for name, digest in protected.items():
        path = HERE.parent / name
        check(sha(path) == digest, "protected original artifact " + name)
        before[str(path)] = digest
    for name, digest in manifest.items():
        check(sha(RUN / name) == digest, "run artifact manifest " + name)
    check(set(manifest) == {str(p.relative_to(RUN)) for p in RUN.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"}, "complete run manifest")
    check(len(protected) == result["protected_original_files"] == 391, "391 original files protected")
    check(cfg == result["protocol"] == provenance["protocol"], "same frozen protocol in all records")
    check(result["status"] == "completed" and result["scientific_sources_unchanged"] and result["protected_original_artifacts_unchanged"], "completion/protection status")
    status = read(RUN / "status.json")
    check(status["status"] == "completed" and status["completed"] == status["total"] == 48, "48 completed jobs")
    expected_cases = {f"{condition}_eps{epsilon:g}" for condition in cfg["conditions"] for epsilon in cfg["epsilons"]}
    check(set(references) == expected_cases and len(expected_cases) == 6, "six conditions")
    expected_keys = {(case, method, cfg["seed_base"] + j) for case in expected_cases for method in cfg["methods"] for j in range(cfg["seeds"])}
    check(len(result["rows"]) == 288 and {(r["case"], r["method"], r["seed"]) for r in result["rows"]} == expected_keys, "complete 288-arm grid")
    master_rows = {(r["case"], r["method"], r["seed"]): r for r in result["rows"]}
    unique_generated, checked_jobs, portfolio_trace_rows = 0, 0, 0
    all_rows = []
    for case in sorted(expected_cases):
        reference = references[case]
        tasks = environment(reference["condition"], reference["epsilon"])
        close(reference["mean"], [t["mean"] for t in tasks], "independent finite-path means")
        close(reference["gradient"], [t["gradient"] for t in tasks], "independent LR-score gradients")
        check(reference["true_tail"] == [0, 1], "exact reference tail")
        close(reference["true_derivative"], np.mean([tasks[i]["gradient"] for i in (0, 1)]), "exact reference derivative")
        for j in range(cfg["seeds"]):
            seed = cfg["seed_base"] + j
            folder = RUN / "cases" / case
            record = read(folder / f"seed_{seed}.json")
            rows = {r["method"]: r for r in record["rows"]}
            check(set(rows) == set(cfg["methods"]) and len(record["rows"]) == 6, "job methods")
            for row in record["rows"]:
                check(row == master_rows[(case, row["method"], seed)], "case record equals master row")
                all_rows.append(row)
            with np.load(folder / f"seed_{seed}_histories.npz") as data:
                histories = {name: data[name].copy() for name in data.files}
            standalone = [name for name in cfg["methods"] if name != "portfolio_independent"]
            branch_names = ("uniform_subset_sum", "tail_identification_first")
            expected_histories = set(standalone) | {"portfolio_independent__" + name for name in branch_names}
            check(set(histories) == expected_histories, "seven histories per paired job")
            for method in standalone:
                rec = reconstruct(histories[method], method, cfg["delta"], tasks)
                audit_row(rows[method], rec, histories[method], tasks, cfg["delta"], cfg["max_total_samples"])
                close(histories[method][0, :4], np.full(4, cfg["initial_samples_per_task"]), "standalone initialization", atol=0)
            branch_histories = {name: histories["portfolio_independent__" + name] for name in branch_names}
            branch_rec = {name: reconstruct(branch_histories[name], name, cfg["delta"] / 2, tasks) for name in branch_names}
            audit_portfolio(rows["portfolio_independent"], record["portfolio_trace"], branch_rec, branch_histories, tasks, cfg)
            portfolio_trace_rows += len(record["portfolio_trace"])
            caches = record["cache_generation"]
            check(set(caches) == {"single_method_shared", "portfolio_uniform", "portfolio_tail"}, "three separate caches")
            unique_generated += audit_cache([histories[m] for m in standalone], caches["single_method_shared"], tasks, seed, 0, cfg["max_total_samples"])
            unique_generated += audit_cache([branch_histories["uniform_subset_sum"]], caches["portfolio_uniform"], tasks, seed, 1, cfg["max_total_samples"])
            unique_generated += audit_cache([branch_histories["tail_identification_first"]], caches["portfolio_tail"], tasks, seed, 2, cfg["max_total_samples"])
            checked_jobs += 1
    groups = aggregate(all_rows)
    check(groups == result["groups"], "all 36 summary groups independently recomputed")
    check(unique_generated == result["unique_generated_trajectories"], "overall unique trajectories")
    check(3 * unique_generated == result["actual_generated_action_transitions"], "overall real action transitions")
    check(sum(r["samples"] for r in all_rows) == result["charged_logical_trajectories_all_arms"], "overall logical arm budget")
    anomaly = original_anomaly_check(cfg, all_rows)
    for path, digest in before.items():
        check(sha(path) == digest, "all audit inputs unchanged after verification")
    output = {"status": "passed", "checks": CHECKS, "maximum_numeric_error": MAX_ERROR,
              "runtime_seconds": time.perf_counter() - started,
              "independence": "No current methods/evaluation/model/sampler/confidence/risk/reference module imported. Finite paths, confidence arithmetic, full trajectory-prefix replay and summaries reconstructed independently. Legacy source imported only for anomalous-seed regression.",
              "jobs": checked_jobs, "arms": len(all_rows), "saved_histories": checked_jobs * 7,
              "history_rows_recomputed": HISTORY_ROWS, "portfolio_trace_rows": portfolio_trace_rows,
              "namespace_replay": {"namespaces": [0, 1, 2], "all_saved_return_gradient_means_checked": True,
                                   "unique_trajectories_regenerated": unique_generated,
                                   "action_transitions_regenerated": 3 * unique_generated},
              "protected_original_files": len(protected), "scientific_source_hashes": provenance["source_hashes"],
              "run_manifest_files_checked": len(manifest), "input_files_unchanged": len(before),
              "groups": groups, "legacy_anomaly_regression": anomaly,
              "interpretation_limits": [
                  "Eight development seeds per condition; the 64-seed confirmation set has not been used.",
                  "No observed false certificate or confidence violation is an empirical check, not proof of coverage.",
                  "Censored runs enter restricted mean costs at the budget; they are not successful stopping costs.",
                  "A losing portfolio branch can have censored=true before its own cap because another branch stopped the portfolio; branch flags are not standalone failure rates.",
                  "The portfolio costs include both branches and each branch receives delta/2 on an independent namespace.",
                  "The local derivative certificate is not a finite-step improvement guarantee or a learned-policy training result."
              ],
              "auditor_source_sha256": sha(__file__)}
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: output[k] for k in ("status", "checks", "maximum_numeric_error", "runtime_seconds", "arms", "history_rows_recomputed", "portfolio_trace_rows", "input_files_unchanged")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
