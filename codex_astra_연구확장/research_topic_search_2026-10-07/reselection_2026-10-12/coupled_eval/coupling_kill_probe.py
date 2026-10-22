"""Standalone actual bounded-sample checks of already-known strong baselines."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def empirical_bernstein(values, span, delta=.05):
    n = len(values)
    variance = float(np.var(values, ddof=1))
    logarithm = math.log(4/delta)
    radius = math.sqrt(2*variance*logarithm/n)+7*span*logarithm/(3*(n-1))
    mean = float(np.mean(values))
    return {"mean": mean, "variance": variance, "known_span_used": float(span),
            "radius": radius, "lower": mean-radius, "upper": mean+radius,
            "scope": "One fixed-time two-sided .05 empirical-Bernstein interval; not simultaneous over this diagnostic table"}


def main():
    output = HERE/"coupling_kill_results.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite the probe results")
    started = time.perf_counter()
    protocol_path = HERE/"protocol.json"
    protocol_sha = sha(protocol_path)
    cfg = json.loads(protocol_path.read_text(encoding="utf-8"))
    n, seed = cfg["samples_per_epsilon"], cfg["seed"]
    records = []
    checks = 0
    for index, epsilon in enumerate(cfg["epsilons"]):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        uniforms = rng.random((n, 4))
        action_old = (uniforms[:, 0] < .5).astype(float)
        reward_old = action_old+.2*(uniforms[:, 1]-.5)
        action_new_ind = (uniforms[:, 2] < .5+epsilon).astype(float)
        reward_new_ind = action_new_ind+.2*(uniforms[:, 3]-.5)
        action_new_crn = (uniforms[:, 0] < .5+epsilon).astype(float)
        reward_new_crn = action_new_crn+.2*(uniforms[:, 1]-.5)
        delta_weight = np.where(action_old == 1., 2*epsilon, -2*epsilon)
        delta_ips = delta_weight*(reward_old-.5)
        estimates = {"independent_current_candidate": reward_new_ind-reward_old,
                     "common_random_numbers": reward_new_crn-reward_old,
                     "existing_delta_IPS_with_fixed_baseline": delta_ips}
        exact_variances = {"independent_current_candidate": .5-epsilon**2+2/300,
                           "common_random_numbers": epsilon*(1-epsilon),
                           "existing_delta_IPS_with_fixed_baseline": epsilon**2/75}
        spans = {"independent_current_candidate": 2.4, "common_random_numbers": 1.,
                 "existing_delta_IPS_with_fixed_baseline": 2.4*epsilon}
        logical_cost = {"independent_current_candidate": 2, "common_random_numbers": 2,
                        "existing_delta_IPS_with_fixed_baseline": 1}
        row = {"epsilon": epsilon, "true_gain": epsilon, "n": n, "methods": {}}
        for method, values in estimates.items():
            stats = empirical_bernstein(values, spans[method])
            standard_error = math.sqrt(exact_variances[method]/n)
            if abs(stats["mean"]-epsilon) > 8*standard_error:
                raise AssertionError("Sampled mean disagrees with analytic expectation: "+method)
            checks += 1
            stats.update(exact_variance=exact_variances[method],
                         variance_ratio_to_exact=stats["variance"]/exact_variances[method],
                         expected_mean_standard_error=standard_error,
                         logical_trajectory_cost=logical_cost[method]*n,
                         variance_times_logical_cost_per_replica_over_gain_squared=logical_cost[method]*exact_variances[method]/epsilon**2)
            row["methods"][method] = stats
        if not np.allclose(estimates["common_random_numbers"], action_new_crn-action_old, rtol=0, atol=2e-16):
            raise AssertionError("CRN noise did not cancel as defined")
        checks += 1
        row["unique_generated_one_step_trajectories"] = 3*n
        row["sample_sha256"] = hashlib.sha256(uniforms.tobytes()).hexdigest()
        records.append(row)
    # Same marginal noise does not guarantee a beneficial simulator coupling.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 100]))
    uniforms = rng.random((n, 2))
    old = .25*uniforms[:, 0]
    crn = .02+.25*(1-uniforms[:, 0])-old
    independent = .02+.25*(1-uniforms[:, 1])-old
    negative = {"true_gain": .02, "n": n,
                "independent_variance": float(np.var(independent, ddof=1)),
                "crn_variance": float(np.var(crn, ddof=1)),
                "exact_independent_variance": .25**2/6,
                "exact_crn_variance": .25**2/3,
                "exact_variance_ratio": 2.,
                "observed_variance_ratio": float(np.var(crn, ddof=1)/np.var(independent, ddof=1)),
                "unique_generated_one_step_trajectories": 3*n,
                "interpretation": "Native same-uniform CRN can double variance. A different, deliberately designed coupling would be another access/algorithm choice."}
    # Exact optional policy-selection failure, no asymptotic normal approximation.
    alpha, trials, policies = .05, 256, 64
    radius = math.sqrt(math.log(2/alpha)/(2*trials))
    smallest_successes = math.floor(trials*(.5+radius))+1
    one_failure = float(binom.sf(smallest_successes-1, trials, .5))
    selected_failure = -math.expm1(policies*math.log1p(-one_failure))
    selection = {"null_value_each_policy": .5, "candidate_policies": policies, "observations_per_policy": trials,
                 "pointwise_delta": alpha, "pointwise_hoeffding_radius": radius,
                 "smallest_successes_for_false_acceptance": smallest_successes,
                 "exact_pointwise_false_acceptance": one_failure,
                 "exact_after_selection_false_acceptance": selected_failure,
                 "target_policy_selection_rule": "Pick the largest observed candidate mean on the same evaluation data",
                 "interpretation": "Time-uniform validity for one fixed target does not license selecting a new target from the same historical test data without policy-uniform or conditional-validity protection."}
    if not one_failure <= alpha < selected_failure:
        raise AssertionError("The selected-target failure counterexample did not hold")
    checks += 1
    # Paired increments remove shared noise but not missing baseline rank facts.
    increments = np.array([.03, .03, -.09, 0.])
    worlds = []
    for label, means in (("tail_switch_harm", [.1, .4, .41, .9]), ("stable_tail_benefit", [.1, .4, .6, .9])):
        old_means = np.asarray(means)
        new_means = old_means+increments
        worlds.append({"world": label, "current_means": old_means.tolist(), "candidate_means": new_means.tolist(),
                       "identical_taskwise_paired_increments": increments.tolist(),
                       "current_tail": np.argsort(old_means)[:2].tolist(), "candidate_tail": np.argsort(new_means)[:2].tolist(),
                       "robust_gain": float(np.sort(new_means)[:2].mean()-np.sort(old_means)[:2].mean()),
                       "fixed_current_tail_gain": float(increments[np.argsort(old_means)[:2]].mean())})
    if not worlds[0]["robust_gain"] < 0 < worlds[1]["robust_gain"]:
        raise AssertionError("Opposite robust gain worlds failed")
    checks += 1
    if sha(protocol_path) != protocol_sha:
        raise AssertionError("Protocol changed during probe")
    result = {"status": "completed", "checks": checks, "runtime_seconds": time.perf_counter()-started,
              "protocol_sha256": protocol_sha, "source_sha256": sha(__file__), "numpy_version": np.__version__,
              "variance_scaling_probe": records, "negative_native_crn": negative,
              "adaptive_target_reuse_counterexample": selection, "robust_tail_switch_counterexample": worlds,
              "total_actual_one_step_trajectories": (len(records)+1)*3*n,
              "candidate_decision": "covered_as_standalone_topic; do not select generic coupling, direct-difference CS or sample reuse as the new contribution",
              "limits": ["One-step bounded simulations and exact algebra diagnose baseline strength, not performance of a new robust RL algorithm.",
                         "The exact variance formulas are construction-specific. No general claim that delta-IPS dominates CRN is made; long horizons and weak support can make IS poor.",
                         "The reward-control baseline .5 is fixed before data. A baseline fitted on the same evaluation sample requires a separate validity argument.",
                         "The empirical-Bernstein intervals are fixed-time diagnostics, not new confidence sequences and not a simultaneous table guarantee.",
                         "Taskwise paired increments alone do not determine bottom-k risk differences if tails change. This is an elementary structural caution, not claimed novelty."]}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "runtime_seconds": result["runtime_seconds"],
                      "actual_one_step_trajectories": result["total_actual_one_step_trajectories"],
                      "adaptive_selected_false_acceptance": selected_failure,
                      "negative_crn_variance_ratio": negative["observed_variance_ratio"]}, indent=2))


if __name__ == "__main__":
    main()
