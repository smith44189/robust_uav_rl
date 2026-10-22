"""Independent saved-result audit; current scientific modules are not imported.

Reuses only the separate Stage1 auditor's arithmetic/RNG routines. Checks all
480 saved histories, 432 arm summaries, fixed-pilot schedules, block traces,
portfolio accounting, legacy history parity and immutable inputs.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
import audit_stage1_results as audit

HERE = Path(__file__).resolve().parent
RUN = HERE / "run_stage2_01"
OUT = HERE / "stage2_results_audit.json"
SCHEDULED = ("uniform_pilot_schedule", "gaussian_pilot_schedule")
GROUPS = [tuple(group) for size in range(1, 5) for group in itertools.combinations(range(4), size)]
check, close, endpoint = audit.check, audit.close, audit.endpoint


def apportion(weights, budget, minimum=0):
    """Largest remainders, with task-index tie breaking."""
    weights = np.asarray(weights, dtype=float)
    raw = (int(budget) - len(weights) * minimum) * weights / weights.sum()
    integer = np.floor(raw).astype(int) + minimum
    ranks = sorted(range(len(weights)), key=lambda i: (-(raw[i] - np.floor(raw[i])), i))
    for i in ranks[:int(budget) - int(integer.sum())]:
        integer[i] += 1
    return integer


def coordinate_functional(counts, mr, mg, offsets, delta):
    radii = np.sqrt(np.log(8 * np.pi**2 * counts**2 / (3 * delta)) / (2 * counts))
    ranges = (offsets + .225) - offsets
    lm, um = np.maximum(offsets, mr - ranges * radii), np.minimum(offsets + .225, mr + ranges * radii)
    lg, ug = np.maximum(-.225, mg - .45 * radii), np.minimum(.225, mg + .45 * radii)
    feasible = np.max(lm[audit.SUBSETS], axis=1) <= np.min(um[audit.OUTSIDE], axis=1)
    return float(np.min(lg[audit.SUBSETS].mean(axis=1)[feasible])), float(np.max(ug[audit.SUBSETS].mean(axis=1)[feasible]))


def audit_block(row, history, details, tasks, cfg):
    rec = audit.reconstruct(history, "block_functional", cfg["delta"], tasks)
    audit.audit_row(row, rec, history, tasks, cfg["delta"], cfg["max_total_samples"])
    trace = details["trace"]
    check(len(trace) == len(history), "one block trace per evaluated history")
    offsets = np.asarray([task["offset"] for task in tasks])
    previous = np.zeros(4, dtype=int)
    forced_count = 0
    for index, item in enumerate(trace):
        actual = rec["counts"][index]
        close(item["counts_before"], previous, "block prior counts", atol=0)
        close(item["counts_after"], actual, "block new counts", atol=0)
        check(item["charged_increment"] == int((actual - previous).sum()), "block charged increment")
        if index == 0:
            expected = np.full(4, cfg["initial_samples_per_task"])
            check(item["reason"] == "initialization", "block initialization reason")
        else:
            total = int(previous.sum())
            budget = min(cfg["block_budget"], cfg["max_total_samples"] - total)
            threshold = int(np.ceil(np.sqrt(total)))
            forced = int(np.argmin(previous))
            check(item["forced_threshold"] == threshold, "forced threshold")
            if previous[forced] < threshold:
                increment = np.zeros(4, dtype=int)
                increment[forced] = min(budget, threshold - int(previous[forced]))
                expected = previous + increment
                check(item["reason"] == "forced_exploration" and item["chosen_group"] == [forced], "forced least-count task")
                check(item["all_group_gains"] is None and item["width_gain_prediction"] is None, "forced branch does not claim width prediction")
                forced_count += 1
            else:
                gains, proposals = [], []
                before_width = rec["high"][index - 1] - rec["low"][index - 1]
                for group in GROUPS:
                    increment = np.zeros(4, dtype=int)
                    increment[list(group)] = apportion(np.ones(len(group)), budget)
                    lo, hi = coordinate_functional(previous + increment, rec["mr"][index - 1], rec["mg"][index - 1], offsets, cfg["delta"])
                    gains.append((before_width - (hi - lo)) / budget)
                    proposals.append(increment)
                close(item["all_group_gains"], gains, "all 15 independent block predictions")
                chosen = int(np.argmax(gains))
                predicted = float(gains[chosen])
                close(item["width_gain_prediction"], predicted, "chosen width gain")
                if predicted <= 1e-15:
                    increment = np.zeros(4, dtype=int)
                    increment[forced] = budget
                    expected = previous + increment
                    check(item["reason"] == "least_sampled_fallback" and item["chosen_group"] == [forced], "no positive gain fallback")
                else:
                    expected = previous + proposals[chosen]
                    # Floating-point ties are equivalent predictions; verify
                    # stored choice has the maximal independently checked gain.
                    stored_choice = GROUPS.index(tuple(item["chosen_group"]))
                    check(abs(gains[stored_choice] - predicted) < 1e-15, "maximal joint group")
                    expected = previous + proposals[stored_choice]
                    check(item["reason"] == "joint_width_prediction", "joint-group reason")
        close(actual, expected, "block exact paid count transition", atol=0)
        previous = actual
    check(row["forced_steps"] == forced_count and row["block_budget"] == cfg["block_budget"], "forced step total")
    return len(trace), forced_count


def audit_allocation(method, details, tasks, cfg):
    allocation = details["allocation"]
    pilot_mr, pilot_mg = np.asarray(details["pilot_return_means"]), np.asarray(details["pilot_gradient_means"])
    if method == "uniform_pilot_schedule":
        check(allocation["trace"] == [] and allocation["fallback"] is None and allocation["solver_verified"] is None, "uniform does not fit Gaussian allocation")
        weights = np.full(4, .25)
    else:
        trace = allocation["trace"]
        check(1 <= len(trace) <= cfg["allocation_iterations"] + 1, "bounded surrogate iterations")
        target = 1 if pilot_mg[np.argsort(pilot_mr)[:2]].mean() >= 0 else -1
        check(allocation["target_sign"] == target, "target sign uses pilot alone")
        offsets = np.asarray([task["offset"] for task in tasks])
        covariance = np.zeros((4, 2, 2))
        covariance[:, 0, 0] = (((offsets + .225) - offsets) / 2) ** 2
        covariance[:, 1, 1] = (.45 / 2) ** 2
        close(allocation["covariance_surrogate"], covariance, "known-range diagonal surrogate")
        simplex, best_weights, best_distance = np.full(4, .25), np.full(4, .25), -np.inf
        failure = None
        for iteration, point in enumerate(trace):
            check(point["iteration"] == iteration, "surrogate iteration index")
            weights = cfg["allocation_floor"] + (1 - 4 * cfg["allocation_floor"]) * simplex
            close(point["weights"], weights, "pilot Frank-Wolfe deterministic iterate")
            kl = np.asarray(point["per_task_kl"])
            check(np.all(kl >= -1e-12), "nonnegative per-task Gaussian surrogate KL")
            close(point["distance"], weights @ kl, "weighted surrogate distance")
            check(tuple(point["alternative_subset"]) in [tuple(s) for s in audit.SUBSETS], "valid alternative subset")
            if not point["numerically_verified"]:
                failure = "projection_numerical_verification_failed"
                check(iteration == len(trace) - 1, "failed projection ends search")
                break
            if point["distance"] <= 1e-16:
                failure = "pilot_is_on_zero_distance_boundary"
                check(iteration == len(trace) - 1, "zero distance ends search")
                break
            check(abs(point["union_primal_dual_gap"]) < 1e-7 and point["max_kkt_residual"] < 1e-7, "numerical projection diagnostics")
            if point["distance"] > best_distance:
                best_distance, best_weights = point["distance"], weights.copy()
            vertex = np.zeros(4)
            vertex[int(np.argmax(kl))] = 1
            step = 2 / (iteration + 2)
            simplex = (1 - step) * simplex + step * vertex
        check(allocation["fallback"] == failure and allocation["solver_verified"] == (failure is None), "predeclared fallback state")
        check(failure is not None or len(trace) == cfg["allocation_iterations"] + 1, "complete fixed iteration count")
        endpoint(allocation["best_visited_surrogate_distance"], None if not np.isfinite(best_distance) else best_distance, "best visited surrogate value")
        weights = np.full(4, .25) if failure is not None else best_weights
    close(allocation["weights"], weights, "pilot-selected frozen weights")
    close(allocation["batch_allocation"], apportion(weights, cfg["block_budget"], minimum=1), "integer allocation including floor", atol=0)
    return allocation["batch_allocation"]


def audit_scheduled(row, history, details, tasks, cfg):
    audit.HISTORY_ROWS += len(history)
    check(history.ndim == 2 and history.shape[1] == 15, "scheduled history layout")
    pilot = np.asarray(details["pilot_counts"], dtype=int)
    close(pilot, np.full(4, cfg["initial_samples_per_task"]), "matched 256/task pilot", atol=0)
    batch = np.asarray(audit_allocation(row["method"], details, tasks, cfg), dtype=int)
    expected_schedule, running = [], pilot.copy()
    while running.sum() < cfg["max_total_samples"]:
        remaining = cfg["max_total_samples"] - int(running.sum())
        increment = batch if remaining >= batch.sum() else apportion(batch, remaining, minimum=1 if not expected_schedule else 0)
        running = running + increment
        expected_schedule.append(running.copy())
    close(details["planned_counts"], expected_schedule, "all pilot-precommitted rounds including final partial", atol=0)
    counts = history[:, :4].astype(int)
    close(history[:, :4], counts, "integer scheduled counts", atol=0)
    close(counts, np.asarray(expected_schedule)[:len(history)], "observed schedule prefix", atol=0)
    fresh = counts - pilot
    check(np.all(fresh >= 1), "every fresh task count positive")
    pooled_r, pooled_g = history[:, 4:8], history[:, 8:12]
    fresh_g = (pooled_g * counts - np.asarray(details["pilot_gradient_means"]) * pilot) / fresh
    offsets = np.asarray([t["offset"] for t in tasks])
    z = np.sqrt(np.log(8 * np.pi**2 * counts**2 / (3 * cfg["delta"])) / (2 * counts))
    ranges = offsets + .225 - offsets
    lm, um = np.maximum(offsets, pooled_r - ranges * z), np.minimum(offsets + .225, pooled_r + ranges * z)
    feasible = np.max(lm[:, audit.SUBSETS], axis=2) <= np.min(um[:, audit.OUTSIDE], axis=2)
    check(feasible.any(axis=1).all(), "scheduled feasible subsets")
    rounds = np.arange(1, len(history) + 1)
    proxy = np.sum((.45 ** 2 / fresh)[:, audit.SUBSETS], axis=2) / 4
    radii = np.sqrt(.5 * proxy * np.log(12 * np.pi**2 * rounds**2 / (3 * cfg["delta"]))[:, None])
    points = fresh_g[:, audit.SUBSETS].mean(axis=2)
    low = np.min(np.where(feasible, points - radii, np.inf), axis=1)
    high = np.max(np.where(feasible, points + radii, -np.inf), axis=1)
    order = np.argsort(pooled_r, axis=1)
    r = np.arange(len(history))[:, None]
    known = np.max(um[r, order[:, :2]], axis=1) < np.min(lm[r, order[:, 2:]], axis=1)
    signs = np.where(low > 0, 1, np.where(high < 0, -1, 0))
    close(history[:, 12], low, "fresh-score lower certificate")
    close(history[:, 13], high, "fresh-score upper certificate")
    close(history[:, 14], known.astype(int), "scheduled tail ID", atol=0)
    check(np.all(signs[:-1] == 0), "first scheduled certificate stops")
    check(len(details["checkpoints"]) == len(history), "all scheduled checkpoints recorded")
    for i, checkpoint in enumerate(details["checkpoints"]):
        check(checkpoint["round"] == i + 1, "checkpoint union index starts at one")
        close(checkpoint["fresh_counts"], fresh[i], "pilot count exclusion", atol=0)
        close(checkpoint["fresh_gradient_means"], fresh_g[i], "pilot score exclusion")
        close(checkpoint["subset_radii"], radii[i], "six unequal-count subset radii")
        check(checkpoint["feasible"] == feasible[i].tolist(), "checkpoint feasible set")
        close(checkpoint["lower"], low[i], "checkpoint lower")
        close(checkpoint["upper"], high[i], "checkpoint upper")
        check(checkpoint["total_charged"] == int(counts[i].sum()), "checkpoint full cost")
    sign = int(signs[-1])
    samples = int(counts[-1].sum())
    check(row["sign"] == sign and row["censored"] == (sign == 0), "scheduled endpoint sign/censor")
    check(bool(sign) or samples == cfg["max_total_samples"], "scheduled uncertified reaches cap")
    check(row["samples"] == samples and row["pilot_cost"] == int(pilot.sum()) and row["fresh_cost"] == samples - int(pilot.sum()), "pilot and fresh cost charged")
    check(row["checkpoint"] == len(history) and row["planned_rounds"] == len(expected_schedule), "planned/executed round count")
    check(row["tail_identified"] == bool(known[-1]) and row["tail_identified_ever"] == bool(known.any()), "scheduled tail-ever flag")
    close(row["counts"], counts[-1], "scheduled endpoint counts", atol=0)
    close(row["return_estimates"], pooled_r[-1], "endpoint pooled return")
    close(row["gradient_estimates"], pooled_g[-1], "endpoint pooled gradient reporting")
    close(row["fresh_gradient_estimates"], fresh_g[-1], "endpoint inference fresh gradient")
    close(row["lower"], low[-1], "scheduled endpoint lower")
    close(row["upper"], high[-1], "scheduled endpoint upper")
    check(row["delta"] == cfg["delta"] and not row["privileged"] and row["local_certificate_only"], "scheduled inference scope")
    check(row["stop_reason"] == ("positive_certificate" if sign > 0 else "negative_certificate" if sign < 0 else "budget_exhausted"), "scheduled stop reason")
    means = np.asarray([t["mean"] for t in tasks])
    gradients = np.asarray([t["gradient"] for t in tasks])
    true = float(gradients[np.argsort(means)[:2]].mean())
    mean_bad = np.any((means < lm) | (means > um))
    score_bad = np.any(np.abs(points - gradients[audit.SUBSETS].mean(axis=1)) > radii)
    check(row["any_observed_confidence_event_violation"] == bool(mean_bad or score_bad), "scheduled coverage flag")
    check(row["checked_history_rows"] == len(history), "scheduled checked rows")
    check(row["false_certificate"] == bool(sign and sign * true <= 0), "scheduled false certificate")
    close(row["true_gradient"], true, "scheduled evaluation-only truth")
    check(row["charged_action_transitions"] == 3 * samples, "scheduled real action charge")
    # A synthetic pilot observation is added only to the independent cache
    # replay; no certificate was claimed at this pilot observation.
    return np.r_[pilot, details["pilot_return_means"], details["pilot_gradient_means"], 0, 0, 0][None, :]


def strip_timing(row):
    return {key: value for key, value in row.items() if key != "elapsed_seconds"}


def main():
    global RUN, OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    RUN = (args.run if args.run.is_absolute() else HERE / args.run).resolve()
    OUT = (args.output if args.output.is_absolute() else HERE / args.output).resolve()
    if RUN.parent != HERE or OUT.parent != HERE or OUT.suffix != ".json":
        raise ValueError("Run directory and new JSON output must be direct children of directional_next")
    if OUT.exists():
        raise FileExistsError("Refusing to overwrite the existing Stage2 audit")
    started = time.perf_counter()
    result = audit.read(RUN / "results.json")
    cfg = result["protocol"]
    provenance = audit.read(RUN / "provenance.json")
    protected = audit.read(RUN / "protected_inputs.json")
    references = audit.read(RUN / "references.json")
    manifest = audit.read(RUN / "artifact_manifest.json")["sha256"]
    before = {str(path): audit.sha(path) for path in RUN.rglob("*") if path.is_file()}
    for name, digest in provenance["source_hashes"].items():
        check(audit.sha(HERE / name) == digest, "Stage2 source/protocol frozen: " + name)
        before[str(HERE / name)] = digest
    for section, anchor in (("original", HERE.parent), ("stage1", HERE)):
        for name, digest in protected[section].items():
            path = anchor / name
            check(audit.sha(path) == digest, "protected " + section + " input: " + name)
            before[str(path)] = digest
    for name, digest in manifest.items():
        check(audit.sha(RUN / name) == digest, "Stage2 raw manifest: " + name)
    check(set(manifest) == {str(p.relative_to(RUN)) for p in RUN.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"}, "complete Stage2 raw manifest")
    before[str(HERE / "audit_stage1_results.py")] = audit.sha(HERE / "audit_stage1_results.py")
    check(cfg == provenance["protocol"], "one frozen Stage2 protocol")
    protocol_candidates = [name for name in provenance["source_hashes"] if name.endswith(".json") and name.startswith("protocol")]
    check(len(protocol_candidates) == 1 and audit.read(HERE / protocol_candidates[0]) == cfg, "recorded protocol equals frozen source file")
    check(result["status"] == "completed" and all(result[k] for k in ("originals_unchanged", "stage1_unchanged", "scientific_sources_unchanged")), "completed immutable run")
    check(len(protected["original"]) == result["protected_original_files"] == 391, "original protection count")
    check(len(protected["stage1"]) == result["protected_stage1_files"] == 111, "Stage1 protection count")
    status = audit.read(RUN / "status.json")
    expected_jobs = len(cfg["conditions"]) * len(cfg["epsilons"]) * cfg["seeds"]
    check(status["status"] == "completed" and status["completed"] == status["total"] == expected_jobs, "all Stage2 jobs completed")
    stage1_reference = audit.read(HERE / "run_stage1_01/references.json")
    check(references == stage1_reference, "exact prior reference preservation")
    cases = {f"{c}_eps{e:g}" for c in cfg["conditions"] for e in cfg["epsilons"]}
    keys = {(case, method, cfg["seed_base"] + j) for case in cases for method in cfg["methods"] for j in range(cfg["seeds"])}
    expected_arms = expected_jobs * len(cfg["methods"])
    check(len(result["rows"]) == expected_arms and {(r["case"], r["method"], r["seed"]) for r in result["rows"]} == keys, "complete condition x seed x method grid")
    master = {(r["case"], r["method"], r["seed"]): r for r in result["rows"]}
    all_rows, generation, old_exact_histories, portfolio_entries, block_entries, forced_total = [], 0, 0, 0, 0, 0
    previous_methods = audit.read(HERE / "protocol_stage1_2026-10-12.json")["methods"]
    for case in sorted(cases):
        reference = references[case]
        tasks = audit.environment(reference["condition"], reference["epsilon"])
        close([t["mean"] for t in tasks], reference["mean"], "independent finite-path task means")
        close([t["gradient"] for t in tasks], reference["gradient"], "independent finite-path gradients")
        # Restore the serialized reward-law bound after independent validation;
        # this makes tie-sensitive width comparisons use exactly the public input.
        for task, path_reference in zip(tasks, reference["exact_reference_checks"]["path_reference_per_task"]):
            close(task["offset"], path_reference["support_return"][0], "independent offset vs public support")
            task["offset"] = path_reference["support_return"][0]
        for j in range(cfg["seeds"]):
            seed = cfg["seed_base"] + j
            relative = Path("cases") / case / f"seed_{seed}"
            record = audit.read(RUN / relative.with_suffix(".json"))
            prior_path = HERE / "run_stage1_01" / relative.with_suffix(".json")
            prior = audit.read(prior_path) if prior_path.exists() else None
            with np.load(RUN / (str(relative) + "_histories.npz")) as data:
                histories = {name: data[name].copy() for name in data.files}
            if prior is not None:
                with np.load(HERE / "run_stage1_01" / (str(relative) + "_histories.npz")) as data:
                    for name in data.files:
                        check(np.array_equal(data[name], histories[name]), "Stage1 old-method bitwise history parity")
                        old_exact_histories += 1
            rows = {r["method"]: r for r in record["rows"]}
            check(len(rows) == 9 and set(rows) == set(cfg["methods"]), "nine methods in every job")
            for row in record["rows"]:
                check(row == master[(case, row["method"], seed)], "per-job equals master row")
                all_rows.append(row)
            if prior is not None:
                for row in prior["rows"]:
                    check(strip_timing(row) == strip_timing(rows[row["method"]]), "all six prior scientific endpoint rows unchanged")
                check(record["details"]["portfolio_independent"]["trace"] == prior["portfolio_trace"], "portfolio trace unchanged from Stage1")
            single_old = [m for m in previous_methods if m != "portfolio_independent"]
            expected_names = set(single_old) | {"portfolio_independent__uniform_subset_sum", "portfolio_independent__tail_identification_first", "block_functional", *SCHEDULED}
            check(set(histories) == expected_names and len(histories) == 10, "ten saved histories per job")
            cache_histories = []
            for method in single_old:
                reconstruction = audit.reconstruct(histories[method], method, cfg["delta"], tasks)
                audit.audit_row(rows[method], reconstruction, histories[method], tasks, cfg["delta"], cfg["max_total_samples"])
                cache_histories.append(histories[method])
            branch_names = ("uniform_subset_sum", "tail_identification_first")
            branch_histories = {name: histories["portfolio_independent__" + name] for name in branch_names}
            branch_rec = {name: audit.reconstruct(branch_histories[name], name, cfg["delta"] / 2, tasks) for name in branch_names}
            audit.audit_portfolio(rows["portfolio_independent"], record["details"]["portfolio_independent"]["trace"], branch_rec, branch_histories, tasks, cfg)
            portfolio_entries += len(record["details"]["portfolio_independent"]["trace"])
            length, forced = audit_block(rows["block_functional"], histories["block_functional"], record["details"]["block_functional"], tasks, cfg)
            block_entries += length
            forced_total += forced
            cache_histories.append(histories["block_functional"])
            for method in SCHEDULED:
                detail = record["details"][method]
                pilot_history = audit_scheduled(rows[method], histories[method], detail, tasks, cfg)
                # Same pilot as the shared namespace's first 256/task observation.
                close(pilot_history[0, :12], histories["uniform_functional"][0, :12], "matched true pilot prefix")
                cache_histories.extend((pilot_history, histories[method]))
            check(record["details"][SCHEDULED[0]]["pilot_return_means"] == record["details"][SCHEDULED[1]]["pilot_return_means"] and
                  record["details"][SCHEDULED[0]]["pilot_gradient_means"] == record["details"][SCHEDULED[1]]["pilot_gradient_means"], "matched scheduled pilots")
            caches = record["cache_generation"]
            check(set(caches) == {"shared", "portfolio_uniform", "portfolio_tail"}, "separate replay namespaces")
            generation += audit.audit_cache(cache_histories, caches["shared"], tasks, seed, 0, cfg["max_total_samples"])
            generation += audit.audit_cache([branch_histories[branch_names[0]]], caches["portfolio_uniform"], tasks, seed, 1, cfg["max_total_samples"])
            generation += audit.audit_cache([branch_histories[branch_names[1]]], caches["portfolio_tail"], tasks, seed, 2, cfg["max_total_samples"])
    groups = audit.aggregate(all_rows)
    check(groups == result["groups"] and len(groups) == 54, "54 restricted-cost/censoring/coverage groups")
    check(generation == result["unique_generated_trajectories"], "all actual unique trajectory costs")
    logical_cost = sum(r["samples"] for r in all_rows)
    check(logical_cost == result["charged_logical_trajectories_all_arms"], "all charged arm costs including pilots")
    for path, digest in before.items():
        check(audit.sha(path) == digest, "all inputs unchanged after full audit")
    peer_path = HERE / "verify_stage2_results.json"
    peer_record = None
    if peer_path.exists():
        peer = audit.read(peer_path)
        peer_record = {"file": peer_path.name, "sha256": audit.sha(peer_path),
                       "scope": "Independent conditional-confidence proof/edge cases and analytic diagonal-Gaussian projection checks; not imported or rerun by this auditor.",
                       "status": peer.get("status"), "checks": peer.get("checks")}
    output = {"status": "passed", "checks": audit.CHECKS, "maximum_numeric_error": audit.MAX_ERROR,
              "runtime_seconds": time.perf_counter() - started,
              "run": RUN.name, "arms": expected_arms, "jobs": expected_jobs, "saved_histories": expected_jobs * 10,
              "all_history_rows_recomputed": audit.HISTORY_ROWS, "old_bitwise_equal_histories": old_exact_histories,
              "old_history_parity_scope": "Compared whenever the same case/seed exists in Stage1; fresh confirmation seeds have no prior saved outcome to compare. All histories still receive independent arithmetic and RNG replay.",
              "portfolio_trace_entries": portfolio_entries, "block_trace_entries": block_entries,
              "forced_exploration_steps_reconstructed": forced_total,
              "namespace_replay": {"namespaces": [0, 1, 2], "unique_trajectories_regenerated": generation,
                                   "action_transitions_regenerated": generation * 3,
                                   "all_saved_pooled_return_score_means_checked": True,
                                   "all_pilot_and_fresh_score_means_checked": True},
              "charged_logical_trajectories": logical_cost,
              "protected_original_files": 391, "protected_stage1_files": 111,
              "raw_manifest_files": len(manifest), "unchanged_input_files": len(before),
              "source_hashes": provenance["source_hashes"], "groups": groups,
              "false_certificates": sum(r["false_certificate"] for r in all_rows),
              "observed_confidence_violations": sum(r["any_observed_confidence_event_violation"] for r in all_rows),
              "censored_arms": sum(r["censored"] for r in all_rows),
              "independence": "No current scientific module imported. Reuses only audit_stage1_results.py independent arithmetic and genuine-trajectory RNG replay. Block predictions, fixed schedules, pilot-only allocation trace, unequal-count radius and fresh-score exclusion independently rebuilt.",
              "peer_verification": peer_record,
              "limits": [f"{cfg['seeds']} seeds per condition, starting at {cfg['seed_base']}; interpretation as development/confirmation follows the frozen protocol, not this verifier.",
                         "Gaussian objective is an allocation surrogate; bounded confidence determines stopping.",
                         "All future counts including the partial last round must be fixed from pilot data before fresh observations. Saved schedules and source dataflow satisfy this condition.",
                         "New scheduled-uniform is the matched allocation comparator. Its gain over old uniform includes a changed confidence/checkpoint construction.",
                         "Block grouping and forced exploration change together; results do not isolate their causal contributions.",
                         "No observed false certificates is not empirical proof of the nominal confidence theorem.",
                         "A derivative sign certificate does not guarantee a finite policy step improves task CVaR."],
              "auditor_source_sha256": audit.sha(__file__), "arithmetic_helper_sha256": audit.sha(HERE / "audit_stage1_results.py")}
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("status", "checks", "maximum_numeric_error", "runtime_seconds", "arms", "all_history_rows_recomputed", "old_bitwise_equal_histories", "unchanged_input_files")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
