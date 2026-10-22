"""Independent audit of the post-confirmation static-support comparator.

No scientific method, model, sampler, risk, or confidence module is imported.
Only the frozen independent stage-one auditor's finite-path/RNG replay helper
is reused. The comparator's support selection, schedule, confidence intervals,
stopping and reported summaries are independently reconstructed here.
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
import audit_stage1_results as audit

HERE = Path(__file__).resolve().parent
METHOD = "support_pruned_schedule"
check, close = audit.check, audit.close


def feasible_subsets(lower, upper, k):
    """Closed-rank feasibility by direct subset enumeration, including ties."""
    subsets = list(itertools.combinations(range(len(lower)), k))
    feasible = []
    for inside in subsets:
        outside = tuple(i for i in range(len(lower)) if i not in inside)
        feasible.append(max(lower[i] for i in inside) <= min(upper[j] for j in outside))
    return subsets, np.asarray(feasible, dtype=bool)


def support_checks():
    """Fraction witnesses plus randomized interval contractions; no data used."""
    rng = np.random.default_rng(261012503)
    cases = 0
    for n in range(2, 8):
        for k in range(1, n):
            for _ in range(25):
                lower = [Fraction(int(x), 10) for x in rng.integers(-10, 11, n)]
                upper = [x + Fraction(int(w), 10) for x, w in zip(lower, rng.integers(0, 11, n))]
                subsets, static = feasible_subsets(lower, upper, k)
                active = {i for subset, ok in zip(subsets, static) if ok for i in subset}
                check(static.any() and len(active) >= k, "static support has at least one tail")
                for subset, ok in zip(subsets, static):
                    outside = [i for i in range(n) if i not in subset]
                    # Taking the selected lower endpoints and unselected upper
                    # endpoints is a witness whenever the rank inequality holds.
                    witness = [lower[i] if i in subset else upper[i] for i in range(n)]
                    witness_valid = max(witness[i] for i in subset) <= min(witness[j] for j in outside)
                    check(bool(ok) == witness_valid, "exact closed-rank endpoint witness")
                pairs = [sorted(rng.integers(0, 11, 2).tolist()) for _ in range(n)]
                contracted_l = [l + (u-l)*Fraction(a, 10) for l, u, (a, b) in zip(lower, upper, pairs)]
                contracted_u = [l + (u-l)*Fraction(b, 10) for l, u, (a, b) in zip(lower, upper, pairs)]
                _, contracted = feasible_subsets(contracted_l, contracted_u, k)
                check(not np.any(contracted & ~static), "contracted intervals cannot add a tail")
                check(all(set(s) <= active for s, ok in zip(subsets, contracted) if ok), "excluded task cannot reenter a tail")
                cases += 1
    # A boundary tie is feasible, so strict exclusion cannot discard this task.
    subsets, possible = feasible_subsets([Fraction(0), Fraction(1), Fraction(1)], [Fraction(0), Fraction(1), Fraction(2)], 2)
    check([s for s, ok in zip(subsets, possible) if ok] == [(0, 1), (0, 2)], "weak-tie support keeps both boundary tasks")
    return {"fraction_contraction_cases": cases, "ties_included": True,
            "proof": "For S, choose selected means at their lower endpoints and excluded means at their upper endpoints. This witnesses feasibility iff max(l[S]) <= min(u[not S]). Contracting every interval can only remove feasible subsets; the union of static feasible subsets therefore contains every later feasible tail."}


def apportion(weights, total, minimum=0):
    weights = np.asarray(weights, dtype=float)
    remainder = int(total) - len(weights)*int(minimum)
    check(remainder >= 0 and weights.sum() > 0, "apportionment feasible")
    raw = remainder * weights / weights.sum()
    result = np.floor(raw).astype(int) + minimum
    order = sorted(range(len(weights)), key=lambda i: (-(raw[i]-np.floor(raw[i])), i))
    for i in order[:int(total)-int(result.sum())]:
        result[i] += 1
    return result


def static_allocation(lower, upper, k, batch_budget):
    subsets, feasible = feasible_subsets(lower, upper, k)
    active = sorted({i for subset, ok in zip(subsets, feasible) if ok for i in subset})
    inactive = sorted(set(range(len(lower))) - set(active))
    weights = np.zeros(len(lower))
    weights[active] = 1 / len(active)
    batch = apportion(weights, batch_budget, minimum=1)
    check(all(batch[i] == 1 for i in inactive), "one scheduled sample per inactive task")
    check(max(batch[active])-min(batch[active]) <= 1, "active tasks receive equal allocation up to rounding")
    return np.asarray(subsets, dtype=int), feasible, active, inactive, weights, batch


def full_schedule(pilot, batch, cap):
    result, current = [], np.asarray(pilot, dtype=int).copy()
    while current.sum() < cap:
        left = int(cap-current.sum())
        increment = batch if left >= batch.sum() else apportion(batch, left, minimum=1 if not result else 0)
        current = current + increment
        result.append(current.copy())
    return np.asarray(result)


def reconstruct(row, history, detail, tasks, cfg):
    n, k, delta = len(tasks), int(cfg["tail_count"]), float(cfg["delta"])
    check(history.ndim == 2 and history.shape[1] == 3*n+3, "saved history layout")
    lower = np.asarray([t["offset"] for t in tasks])
    upper = lower + .225
    subsets, static, active, inactive, weights, batch = static_allocation(lower, upper, k, cfg["block_budget"])
    outside = np.asarray([[i for i in range(n) if i not in s] for s in subsets])
    pilot = np.full(n, cfg["initial_samples_per_task"], dtype=int)
    close(detail["pilot_counts"], pilot, "matched pilot counts", atol=0)
    allocation = detail["allocation"]
    mask = [i in active for i in range(n)]
    check(allocation["static_active_mask"] == detail["static_active_mask"] == row["static_active_mask"] == mask, "all static mask metadata agrees with independent support enumeration")
    check(allocation["support_feasible_subsets"] == subsets[static].tolist(), "static feasible subset metadata")
    check(allocation["inactive_complete_block_minimum"] == 1 and allocation["trace"] == [] and allocation["fallback"] is None and allocation["solver_verified"] is None, "support comparator uses no fitted or Gaussian allocation")
    check(row["post_confirmation_additional_comparator"] is True, "post-confirmation label retained on each arm")
    close(allocation["batch_allocation"], batch, "static integer batch allocation", atol=0)
    close(allocation["weights"], weights, "static active-uniform weights")
    planned = full_schedule(pilot, batch, cfg["max_total_samples"])
    close(detail["planned_counts"], planned, "entire schedule precommitted including partial final batch", atol=0)
    counts = history[:, :n].astype(int)
    close(history[:, :n], counts, "integer counts", atol=0)
    close(counts, planned[:len(history)], "observed prefix of full schedule", atol=0)
    fresh = counts-pilot
    check(np.all(fresh > 0), "all tasks have fresh observations")
    mr, mg = history[:, n:2*n], history[:, 2*n:3*n]
    pilot_g = np.asarray(detail["pilot_gradient_means"])
    fresh_g = (mg*counts-pilot_g*pilot)/fresh
    z = np.sqrt(np.log(2*n*np.pi**2*counts**2/(3*delta))/(2*counts))
    lm, um = np.maximum(lower, mr-(upper-lower)*z), np.minimum(upper, mr+(upper-lower)*z)
    check(np.all(lm >= lower) and np.all(um <= upper) and np.all(lm <= um), "mean intervals contract the static supports")
    feasible = np.max(lm[:, subsets], axis=2) <= np.min(um[:, outside], axis=2)
    check(feasible.any(axis=1).all() and not np.any(feasible & ~static), "no dynamically feasible tail outside static support family")
    check(all(not feasible[:, j].any() for j, s in enumerate(subsets) if any(i in inactive for i in s)), "inactive tasks never enter any evaluated tail")
    rounds = np.arange(1, len(history)+1)
    proxy = np.sum((.45**2/fresh)[:, subsets], axis=2)/(k*k)
    radii = np.sqrt(.5*proxy*np.log(2*len(subsets)*np.pi**2*rounds**2/(3*delta))[:, None])
    points = np.mean(fresh_g[:, subsets], axis=2)
    lo = np.min(np.where(feasible, points-radii, np.inf), axis=1)
    hi = np.max(np.where(feasible, points+radii, -np.inf), axis=1)
    order = np.argsort(mr, axis=1)
    rr = np.arange(len(history))[:, None]
    known = np.max(um[rr, order[:, :k]], axis=1) < np.min(lm[rr, order[:, k:]], axis=1)
    signs = np.where(lo > 0, 1, np.where(hi < 0, -1, 0))
    close(history[:, 3*n], lo, "fresh-only gradient lower interval")
    close(history[:, 3*n+1], hi, "fresh-only gradient upper interval")
    close(history[:, 3*n+2], known.astype(int), "tail-ID indicator", atol=0)
    check(np.all(signs[:-1] == 0), "stop at first certified sign")
    check(len(detail["checkpoints"]) == len(history), "every evaluated checkpoint saved")
    for index, checkpoint in enumerate(detail["checkpoints"]):
        check(checkpoint["round"] == index+1, "one-based checkpoint union index")
        close(checkpoint["fresh_counts"], fresh[index], "pilot excluded from fresh sample size", atol=0)
        close(checkpoint["fresh_gradient_means"], fresh_g[index], "pilot excluded from gradient evidence")
        close(checkpoint["subset_radii"], radii[index], "all six original subset radii retained")
        check(checkpoint["feasible"] == feasible[index].tolist(), "saved feasible family")
        close(checkpoint["lower"], lo[index], "checkpoint lower")
        close(checkpoint["upper"], hi[index], "checkpoint upper")
        check(checkpoint["total_charged"] == int(counts[index].sum()), "all task and pilot cost charged")
    sign, samples = int(signs[-1]), int(counts[-1].sum())
    check(row["sign"] == sign and row["censored"] == (sign == 0), "endpoint sign and censoring")
    check(bool(sign) or samples == cfg["max_total_samples"], "uncertified run reaches exact cap")
    check(row["samples"] == samples and samples <= cfg["max_total_samples"], "total sample budget")
    check(row["pilot_cost"] == int(pilot.sum()) and row["fresh_cost"] == samples-int(pilot.sum()), "pilot/fresh cost accounting")
    check(row["checkpoint"] == len(history) and row["planned_rounds"] == len(planned), "planned versus executed rounds")
    check(row["tail_identified"] == bool(known[-1]) and row["tail_identified_ever"] == bool(known.any()), "endpoint tail flags")
    for field, value in (("counts", counts[-1]), ("return_estimates", mr[-1]), ("gradient_estimates", mg[-1]), ("fresh_gradient_estimates", fresh_g[-1]), ("lower", lo[-1]), ("upper", hi[-1])):
        close(row[field], value, "endpoint " + field)
    check(row["delta"] == delta and not row["privileged"] and row["local_certificate_only"], "inference scope")
    check(row["stop_reason"] == ("positive_certificate" if sign > 0 else "negative_certificate" if sign < 0 else "budget_exhausted"), "stop reason")
    means = np.asarray([t["mean"] for t in tasks])
    gradients = np.asarray([t["gradient"] for t in tasks])
    true = float(gradients[np.argsort(means)[:k]].mean())
    mean_bad = np.any((means < lm) | (means > um))
    gradient_bad = np.any(np.abs(points-gradients[subsets].mean(axis=1)) > radii)
    check(row["any_observed_confidence_event_violation"] == bool(mean_bad or gradient_bad), "coverage evaluated independently of stopping")
    check(row["checked_history_rows"] == len(history), "all history rows evaluated")
    check(row["false_certificate"] == bool(sign and sign*true <= 0), "evaluation-only false-certificate flag")
    close(row["true_gradient"], true, "evaluation-only true gradient")
    check(row["charged_action_transitions"] == 3*samples, "action transition accounting")
    pilot_history = np.r_[pilot, detail["pilot_return_means"], detail["pilot_gradient_means"], 0, 0, 0][None, :]
    return pilot_history, {"active_tasks": active, "inactive_tasks": inactive, "static_possible_subsets": subsets[static].tolist(), "batch_allocation": batch.tolist(), "saved_rows": len(history)}


def source_dataflow_check():
    """Inspect execution order and input names, without importing the method."""
    source = (HERE/"support_pruned_schedule.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    static = functions["static_support_allocation"]
    check([a.arg for a in static.args.args] == ["bounds", "k", "block_budget"], "static allocation accepts only known bounds and design constants")
    static_names = {node.id for node in ast.walk(static) if isinstance(node, ast.Name)}
    check(not ({"streams", "pilot_mr", "pilot_mg", "truth", "reference", "true_gradient", "true_tail"} & static_names), "allocation does not read observations or population values")
    run = functions["run_support_pruned"]
    assignment_lines = {}
    for node in ast.walk(run):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignment_lines[target.id] = node.lineno
    observations = [node.lineno for node in ast.walk(run) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "observe"]
    check(assignment_lines["allocation"] < assignment_lines["schedule"] < min(observations), "allocation and entire schedule computed before first observation")
    check(sum(isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "schedule" for t in node.targets) for node in ast.walk(run)) == 1, "schedule is not reassigned after seeing data")
    run_names = {node.id for node in ast.walk(run) if isinstance(node, ast.Name)}
    check(not ({"evaluate_pool", "truth", "true_gradient", "true_tail", "reference"} & run_names), "stopping function has no truth/reference input")
    return {"allocation_and_full_schedule_before_pilot": True, "static_inputs_only": True,
            "source_review_scope": "AST dataflow/order and manual review; saved decisions are also independently reconstructed. No scientific implementation module is imported by this auditor."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=HERE/"run_support_pruned_01")
    parser.add_argument("--output", type=Path, default=HERE/"support_pruned_verification.json")
    args = parser.parse_args()
    run = (args.run if args.run.is_absolute() else HERE/args.run).resolve()
    output = (args.output if args.output.is_absolute() else HERE/args.output).resolve()
    if run.parent != HERE or output.parent != HERE or output.suffix != ".json":
        raise ValueError("Run and JSON output must be direct children of directional_next")
    if output.exists():
        raise FileExistsError("Refusing to replace an existing independent audit")
    started = time.perf_counter()
    result = audit.read(run/"results.json")
    protocol = audit.read(run/"protocol.json")
    provenance = audit.read(run/"provenance.json")
    references = audit.read(run/"references.json")
    protection = audit.read(run/"protected_inputs.json")
    manifest = audit.read(run/"artifact_manifest.json")["sha256"]
    before = {str(path): audit.sha(path) for path in run.rglob("*") if path.is_file()}
    for name, digest in provenance["source_hashes"].items():
        path = HERE/name
        check(audit.sha(path) == digest, "frozen source/protocol " + name)
        before[str(path)] = digest
    for group, anchor in (("original", HERE.parent), ("previous", HERE)):
        for name, digest in protection[group].items():
            path = anchor/name
            check(audit.sha(path) == digest, "protected " + group + " input " + name)
            before[str(path)] = digest
    for name, digest in manifest.items():
        check(audit.sha(run/name) == digest, "new result manifest " + name)
    check(set(manifest) == {str(p.relative_to(run)) for p in run.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"}, "complete new artifact manifest")
    check(provenance["run_protocol_sha256"] == audit.sha(run/"protocol.json"), "protocol content frozen before sampling")
    check(protocol == result["protocol"] == provenance["protocol"], "one common protocol")
    check(all(result[key] for key in ("scientific_sources_unchanged", "originals_unchanged", "previous_runs_unchanged", "post_confirmation_additional_comparator")), "source preservation and posthoc scope flags")
    check(result["status"] == "completed" and protocol["post_confirmation_additional_comparator"] and provenance["post_confirmation_additional_comparator"], "complete explicitly post-confirmation comparator")
    original_protocol = audit.read(HERE/protocol["source_confirmation_protocol"])
    check(original_protocol == audit.read(run/"source_confirmation_protocol.json"), "original confirmation protocol copied exactly")
    check(protocol["source_confirmation_protocol_sha256"] == audit.sha(HERE/protocol["source_confirmation_protocol"]), "original protocol hash")
    for key in ("conditions", "epsilons", "tasks", "tail_count", "seeds", "seed_base", "initial_samples_per_task", "max_total_samples", "delta", "block_budget", "workers"):
        check(protocol[key] == original_protocol[key], "matched confirmation setting " + key)
    check(protocol["seeds"] == 64 and protocol["methods"] == [METHOD], "requested fixed 64-seed comparator")
    expected_cases = {f"{c}_eps{e:g}" for c in protocol["conditions"] for e in protocol["epsilons"]}
    keys = {(c, METHOD, protocol["seed_base"]+j) for c in expected_cases for j in range(protocol["seeds"])}
    check(len(keys) == 384 and len(result["rows"]) == 384 and {(r["case"], r["method"], r["seed"]) for r in result["rows"]} == keys, "complete 384-arm grid")
    status = audit.read(run/"status.json")
    check(status["status"] == "completed" and status["completed"] == status["total"] == 384, "all jobs completed")
    check(len(protection["original"]) == result["protected_original_files"] and len(protection["previous"]) == result["protected_previous_files"], "protected file counts")
    static_records = audit.read(run/"static_support_allocations.json")
    check(set(static_records) == set(references) == expected_cases, "six static support records")
    confirmation_run = HERE/"run_stage2_confirmation_01"
    check(references == audit.read(confirmation_run/"references.json"), "reference environments unchanged")
    prior_result = audit.read(confirmation_run/"results.json")
    check(prior_result["status"] == "completed", "comparison uses completed earlier confirmation run")
    math_checks = support_checks()
    dataflow_checks = source_dataflow_check()
    master = {(r["case"], r["seed"]): r for r in result["rows"]}
    all_rows, generated, histories, history_rows = [], 0, 0, 0
    allocation_summary = {}
    helper = HERE/"audit_stage1_results.py"
    before[str(helper)] = audit.sha(helper)
    before[str(Path(__file__).resolve())] = audit.sha(__file__)
    for case in sorted(expected_cases):
        reference = references[case]
        tasks = audit.environment(reference["condition"], reference["epsilon"])
        close([t["mean"] for t in tasks], reference["mean"], "independent finite-path mean reference")
        close([t["gradient"] for t in tasks], reference["gradient"], "independent finite-path LR-gradient reference")
        for task, path_record in zip(tasks, reference["exact_reference_checks"]["path_reference_per_task"]):
            close(task["offset"], path_record["support_return"][0], "independent environment offset")
            task["offset"] = path_record["support_return"][0]
        for j in range(protocol["seeds"]):
            seed = protocol["seed_base"]+j
            relative = Path("cases")/case/f"seed_{seed}"
            record = audit.read(run/relative.with_suffix(".json"))
            check(len(record["rows"]) == 1 and record["rows"][0] == master[(case, seed)], "saved case/master row equality")
            row = record["rows"][0]
            check(set(record["details"]) == {METHOD} and set(record["cache_generation"]) == {"shared"}, "one scheduled method and namespace")
            detail = record["details"][METHOD]
            with np.load(run/(str(relative)+"_histories.npz")) as archive:
                check(archive.files == [METHOD], "one named raw history")
                history = archive[METHOD].copy()
            pilot_history, summary = reconstruct(row, history, detail, tasks, protocol)
            check(detail["allocation"] == static_records[case], "allocation independent of seed and all observations")
            previous = audit.read(confirmation_run/relative.with_suffix(".json"))
            for old_method in ("uniform_pilot_schedule", "gaussian_pilot_schedule"):
                old = previous["details"][old_method]
                check(detail["pilot_return_means"] == old["pilot_return_means"] and detail["pilot_gradient_means"] == old["pilot_gradient_means"], "identical genuine pilot prefix as prior " + old_method)
            generated += audit.audit_cache([pilot_history, history], record["cache_generation"]["shared"], tasks, seed, 0, protocol["max_total_samples"])
            all_rows.append(row)
            histories += 1
            history_rows += len(history)
            if case not in allocation_summary:
                allocation_summary[case] = {key: value for key, value in summary.items() if key != "saved_rows"}
        print(json.dumps({"audited_case": case, "histories": histories, "checks": audit.CHECKS}), flush=True)
    groups = audit.aggregate(all_rows)
    check(groups == result["groups"], "all six aggregate summaries independently rebuilt")
    logical = sum(r["samples"] for r in all_rows)
    check(logical == result["charged_logical_trajectories_all_arms"], "total logical samples including pilot/inactive tasks")
    check(generated == result["unique_generated_trajectories"] and 3*generated == result["actual_generated_action_transitions"], "unique raw trajectories and transitions")
    for path, digest in before.items():
        check(audit.sha(path) == digest, "all inputs unchanged after independent audit")
    output_record = {
        "status": "passed", "checks": audit.CHECKS, "maximum_numeric_error": audit.MAX_ERROR,
        "runtime_seconds": time.perf_counter()-started, "run": run.name,
        "arms": len(all_rows), "saved_histories": histories, "history_rows_recomputed": history_rows,
        "static_support_proof_checks": math_checks, "source_dataflow_checks": dataflow_checks,
        "static_allocations": allocation_summary,
        "confidence_scope": {"mean_family_delta": "delta/2, all task sample counts, clipped to static known return supports",
                             "gradient_family_delta": "delta/2, all original six subsets and all fixed checkpoint indices",
                             "fresh_score_only": True, "pilot_and_all_future_counts_fixed_before_observations": True,
                             "inactive_complete_block_samples": 1, "no_posthoc_reduction_of_multiplicity": True},
        "namespace_replay": {"namespace": 0, "unique_trajectories_regenerated": generated,
                             "action_transitions_regenerated": 3*generated, "every_pilot_and_pooled_mean_replayed": True,
                             "fresh_gradient_means_independently_reconstructed": True},
        "charged_logical_trajectories": logical, "groups": groups,
        "false_certificates": sum(r["false_certificate"] for r in all_rows),
        "observed_confidence_violations": sum(r["any_observed_confidence_event_violation"] for r in all_rows),
        "censored_arms": sum(r["censored"] for r in all_rows),
        "source_hashes": provenance["source_hashes"], "protected_original_files": len(protection["original"]),
        "protected_previous_files": len(protection["previous"]), "raw_manifest_files": len(manifest),
        "unchanged_input_files": len(before), "auditor_source_sha256": audit.sha(__file__),
        "independent_replay_helper_sha256": audit.sha(helper),
        "independence": "No scientific source module imported. Support feasibility, contraction, integer allocation, full schedule, all confidence intervals and stops are reconstructed independently. Only the frozen independent Stage1 auditor supplies exact-path environment/RNG replay and aggregate arithmetic.",
        "limitations": ["This comparator was added after the 64-seed confirmation outcomes. Same-seed comparisons are descriptive post-confirmation checks, not a fresh confirmation of a new algorithm.",
                        "The positive active-set guarantee depends on valid known reward supports. No estimated confidence bound is used for permanent pruning.",
                        "All six constructed environments expose one irrelevant task through disjoint known supports; this is not evidence of difficulty or generalization beyond the current family.",
                        "No observed confidence failure empirically proves the nominal coverage theorem.",
                        "Local derivative sign does not imply finite-step policy improvement."]}
    output.write_text(json.dumps(output_record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: output_record[k] for k in ("status", "checks", "maximum_numeric_error", "runtime_seconds", "arms", "history_rows_recomputed", "unchanged_input_files")}, indent=2), flush=True)


if __name__ == "__main__":
    main()

