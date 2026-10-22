"""Independent raw-score, coin-enumeration and actual RNG/cost audit.

Does not import stopping_probe.py. All scientific inputs are read-only.
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKS = 0
MAX_ERROR = 0.0
TOLERANCE = 2e-12


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(message)


def close(actual, expected, message, tolerance=TOLERANCE):
    global CHECKS, MAX_ERROR
    a, b = np.broadcast_arrays(np.asarray(actual), np.asarray(expected))
    error = float(np.max(np.abs(a-b), initial=0.0))
    CHECKS += int(a.size)
    MAX_ERROR = max(MAX_ERROR, error)
    if error > tolerance:
        raise AssertionError(f"{message}: max absolute error={error}")


def direct_gradient(rewards, p, ddof=0):
    """Compute normalized group advantages times raw Bernoulli LR scores."""
    r = np.asarray(rewards, dtype=float)
    n = r.shape[-1]
    centered = r-r.mean(axis=-1, keepdims=True)
    sd = np.sqrt(np.sum(centered**2, axis=-1)/(n-ddof))
    advantage = np.divide(centered, sd[..., None],
                          out=np.zeros_like(centered), where=sd[..., None] > 0)
    return np.mean(advantage*(r-p), axis=-1)


def choose_size(path, method):
    if method == "fixed8_abandon_homogeneous4":
        return (4, True) if len(set(path[:4])) == 1 else (8, False)
    start = {"first_mixed_min2": 2, "first_mixed_min4": 4}[method]
    for m in range(start, 9):
        if len(set(path[:m])) == 2:
            return m, False
    return 8, False


def distribution_moments(probability, values):
    mean = math.fsum(float(w*v) for w, v in zip(probability, values))
    second = math.fsum(float(w*v*v) for w, v in zip(probability, values))
    variance = math.fsum(float(w*(v-mean)**2) for w, v in zip(probability, values))
    close(variance, second-mean*mean, "two variance expressions")
    return mean, variance


def main():
    output = HERE/"verify_stopping_probe.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite an independent audit")
    inputs = [HERE/"protocol.json", HERE/"stopping_probe.py", HERE/"run_01/results.json"]
    before = {str(p.relative_to(HERE)): sha(p) for p in inputs}
    cfg = json.loads(inputs[0].read_text(encoding="utf-8"))
    saved = json.loads(inputs[2].read_text(encoding="utf-8"))
    check(saved["protocol"] == cfg, "stored protocol")
    for name, digest in saved["source_hashes"].items():
        check(before[name] == digest, "executed scientific source hash")
    check(cfg["group_size"] == 8 and cfg["prefix"] == 4, "audited fixed sizes")
    check(saved["status"] == "completed", "complete experiment")
    check(saved["novelty_or_llm_performance_claim"] is False, "no LLM performance claim")
    check(saved["enumeration_is_not_charged_as_simulation"] is True, "exact enumeration not samples")
    paths = list(itertools.product((0, 1), repeat=8))
    path_array = np.asarray(paths, dtype=int)
    homogeneous = np.ptp(path_array[:, :4], axis=1) == 0
    recorded = {(r["p"], r["ddof"], r["method"]): r for r in saved["rows"]}
    check(len(recorded) == len(saved["rows"]) == 216, "216 distinct rows")
    expected = {}
    for p in cfg["probabilities"]:
        probability = np.asarray([math.prod(p if a else 1-p for a in path) for path in paths])
        close(probability.sum(), 1.0, "path probabilities")
        for ddof in cfg["ddofs"]:
            full = direct_gradient(path_array, p, ddof)
            prefix = direct_gradient(path_array[:, :4], p, ddof)
            # Verify the closed form against LR scores, not against root h().
            proportions = path_array.sum(axis=1)/8
            closed = np.sqrt(proportions*(1-proportions)*(8-ddof)/8)
            close(full, closed, "raw score reduction")
            fixed_mean, fixed_variance = distribution_moments(probability, full)
            binomial_mean = math.fsum(math.comb(8, s)*p**s*(1-p)**(8-s)
                                     * math.sqrt((s/8)*(1-s/8)*(8-ddof)/8) for s in range(9))
            close(fixed_mean, binomial_mean, "independent binomial reference")
            variants = {"fixed8": (fixed_mean, fixed_variance, 8.0)}
            for method in cfg["hard_methods"]:
                sizes = [choose_size(path, method) for path in paths]
                values = [0.0 if abandon else float(direct_gradient(path[:m], p, ddof))
                          for path, (m, abandon) in zip(paths, sizes)]
                mean, variance = distribution_moments(probability, values)
                cost = math.fsum(float(w*m) for w, (m, _) in zip(probability, sizes))
                variants[method] = (mean, variance, cost)
            for mode in cfg["coin_modes"]:
                for continuation in cfg["continuations"]:
                    flagged = homogeneous if mode == "homogeneous" else ~homogeneous
                    q = np.where(flagged, continuation, 1.0)
                    # Independently enumerate STOP and CONTINUE coin outcomes.
                    stop_value = prefix
                    continue_value = prefix+(full-prefix)/q
                    probs = np.stack((probability*(1-q), probability*q), axis=1).ravel()
                    values = np.stack((stop_value, continue_value), axis=1).ravel()
                    mean, variance = distribution_moments(probs, values)
                    cost = math.fsum(float(w*c) for w, c in zip(probs, np.tile([4., 8.], len(paths))))
                    close((1-q)*stop_value+q*continue_value, full, "path-conditional unbiasedness")
                    extra = math.fsum(float(w*(1/qi-1)*(f-b)**2)
                                     for w, qi, f, b in zip(probability, q, full, prefix))
                    close(variance-fixed_variance, extra, "roulette variance identity")
                    check(variance >= fixed_variance-TOLERANCE, "randomization adds variance")
                    name = f"roulette_{mode}_q{continuation:g}"
                    variants[name] = (mean, variance, cost)
            for method, (mean, variance, cost) in variants.items():
                row = recorded[p, ddof, method]
                close([row["mean"], row["variance"], row["expected_cost"], row["cost_variance"], row["target_bias"]],
                      [mean, variance, cost, cost*variance, mean-fixed_mean], "stored moments")
                if "cost_variance_ratio_to_fixed8" in row:
                    close(row["cost_variance_ratio_to_fixed8"], cost*variance/(8*fixed_variance), "efficiency ratio")
                if "mean_ratio_to_fixed8" in row:
                    close(row["mean_ratio_to_fixed8"], mean/fixed_mean, "hard method relative target")
                expected[p, ddof, method] = (mean, variance, cost)
    # Counterexamples are post-enumeration constructions, not held-out discoveries.
    counterexample_checks = []
    for row in saved["constructed_counterexamples"]:
        p1, p2 = (a["p"] for a in row["prompts"])
        a1, a2 = (a["slope"] for a in row["prompts"])
        ddof, method = row["ddof"], row["method"]
        fx1, fx2 = (expected[p, ddof, "fixed8"][0] for p in (p1, p2))
        ha1, ha2 = (expected[p, ddof, method][0] for p in (p1, p2))
        close(a1, -1.0, "negative prompt slope")
        close(a2, .5*(fx1/fx2+ha1/ha2), "slope midpoint construction")
        fixed, hard = .5*(a1*fx1+a2*fx2), .5*(a1*ha1+a2*ha2)
        true_reward = .5*(a1*p1*(1-p1)+a2*p2*(1-p2))
        close([row["fixed8_expected_update"], row["hard_expected_update"], row["true_reward_gradient"]],
              [fixed, hard, true_reward], "counterexample moments")
        check(fixed > 0 > hard, "fixed-target sign reversal")
        if method.startswith("first_mixed"):
            check(true_reward > 0, "first mixed true return direction")
        else:
            check(true_reward < 0, "abandon example has negative true return gradient")
        counterexample_checks.append({"method": method, "ddof": ddof, "true_reward_gradient_sign": int(np.sign(true_reward)),
                                       "interpretation": "Target distortion only; abandonment example does not show harm to true reward."})
    # Replay original RNG call order, but calculate GRPO values from raw scores.
    rng = np.random.default_rng(cfg["seed"])
    actual_cost = 0
    replay = []
    for p in cfg["mc_probabilities"]:
        for continuation in cfg["mc_continuations"]:
            groups = cfg["mc_groups"]
            initial = (rng.random((groups, 4)) < p).astype(int)
            q = np.where(np.ptp(initial, axis=1) == 0, continuation, 1.0)
            coins = rng.random(groups)
            survives = coins < q
            # Suffix RNG call is after coins and only for surviving groups.
            suffix = (rng.random((int(survives.sum()), 4)) < p).astype(int)
            prefix_value = direct_gradient(initial, p)
            terminal_value = direct_gradient(np.concatenate((initial[survives], suffix), axis=1), p)
            estimate = prefix_value.copy()
            estimate[survives] += (terminal_value-prefix_value[survives])/q[survives]
            row = next(r for r in saved["monte_carlo_checks"] if r["p"] == p and r["q"] == continuation)
            cost = int(initial.size+suffix.size)
            check(cost == row["actual_binary_actions"], "actual generated actions")
            check(row["groups"] == groups, "actual sampled groups")
            close(float(estimate.mean()), row["observed_mean"], "replayed raw-score MC mean")
            close(cost/groups, row["observed_mean_cost"], "actual cost per group")
            mean, variance, mean_cost = expected[p, 0, f"roulette_homogeneous_q{continuation:g}"]
            close([row["exact_mean"], row["exact_standard_error"], row["expected_cost"]],
                  [mean, math.sqrt(variance/groups), mean_cost], "Monte Carlo analytic reference")
            check(row["coin_decided_before_suffix_generation"] is True, "recorded coin order")
            actual_cost += cost
            replay.append({"p": p, "q": continuation, "surviving_groups": int(survives.sum()), "actual_actions": cost,
                           "mean_z_score": (float(estimate.mean())-mean)/math.sqrt(variance/groups)})
    check(actual_cost == saved["actual_binary_action_samples"] == 2823864, "all actual samples charged")
    # Static order check supplements exact reproduction of cost-sensitive RNG calls.
    source = inputs[1].read_text(encoding="utf-8")
    ast.parse(source)
    check(source.index("survives = rng.random(n)<q") < source.index("after = (rng.random((int(survives.sum()),4))<p)"),
          "source coin precedes suffix sampling")
    check("rng.random((n,8))" not in source, "no pre-generated full groups in MC")
    unchanged = {str(p.relative_to(HERE)): sha(p) for p in inputs}
    check(unchanged == before, "scientific inputs remain unchanged")
    rr = [r for r in saved["rows"] if r.get("continuation", 1.0) < 1.0]
    best, worst = (fn(rr, key=lambda r: r["cost_variance_ratio_to_fixed8"]) for fn in (min, max))
    mode_summary = {}
    for mode in cfg["coin_modes"]:
        relevant = [r for r in rr if r["continuation_mode"] == mode]
        mode_summary[mode] = {"rows": len(relevant), "ratios_below_one": sum(r["cost_variance_ratio_to_fixed8"] < 1-TOLERANCE for r in relevant),
                              "minimum_ratio": min(r["cost_variance_ratio_to_fixed8"] for r in relevant),
                              "maximum_ratio": max(r["cost_variance_ratio_to_fixed8"] for r in relevant)}
    result = {"status": "passed", "checks": CHECKS, "maximum_absolute_error": MAX_ERROR,
              "absolute_tolerance": TOLERANCE, "source_sha256": sha(Path(__file__)), "input_sha256": before,
              "inputs_unchanged": True, "imports_root_implementation": False,
              "independent_method": "Raw normalized advantages times LR scores; explicit coin-outcome enumeration; separate binomial check; exact RNG replay with actual suffix-only generation.",
              "rows_audited": len(saved["rows"]), "binary_paths_per_distribution": len(paths),
              "monte_carlo_actual_actions": actual_cost, "mc_replay": replay,
              "counterexample_interpretation_checks": counterexample_checks,
              "nontrivial_roulette": {"rows": len(rr), "better_than_fixed8": sum(r["cost_variance_ratio_to_fixed8"] < 1-TOLERANCE for r in rr),
                                      "best_row": best, "worst_row": worst, "by_mode": mode_summary},
              "practical_judgment": "Unbiased target preservation passes. Only modest, parameter-dependent variance-times-cost improvement occurs; this is insufficient evidence for a practical LLM-training advantage or a new method.",
              "limits": ["The minimum ratio is selected across this disclosed diagnostic grid, not a held-out tuning result.",
                         "Variance times expected scalar-action cost concerns repeated independent groups; it does not model tokens, GPU parallelism, optimizer nonlinearity or a strict global cost stopping rule.",
                         "Hard stopping changes the finite-K estimator target. Its smaller variance cannot be compared as an unbiased estimator of that target.",
                         "The abandoned-homogeneous sign example has true reward gradient below zero; it does not prove that abandonment hurts true reward.",
                         "Russian roulette/telescoping and conditional continuation optimization are prior methods. No novelty or LLM performance is certified."]}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "checks": CHECKS, "maximum_error": MAX_ERROR,
                      "best_ratio": best["cost_variance_ratio_to_fixed8"], "by_mode": mode_summary}, indent=2))


if __name__ == "__main__":
    main()
