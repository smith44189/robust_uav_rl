"""Independent subgroup identity, optimizer scope and score-noise audit.

Producer files are read-only. Explicit subsets and raw normalized advantages
are used as the mathematical reference, including a homogeneous reward guard.
"""
from __future__ import annotations
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CHECKS = 0
MAX_ERROR = 0.0


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, label):
    global CHECKS
    CHECKS += 1
    if not ok:
        raise AssertionError(label)


def close(a, b, label, tolerance=3e-11):
    global CHECKS, MAX_ERROR
    a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
    error = float(np.max(np.abs(a-b), initial=0.0))
    CHECKS += a.size
    MAX_ERROR = max(MAX_ERROR, error)
    if error > tolerance:
        raise AssertionError(f"{label}: {error}")


def advantages(values, ddof, epsilon):
    values = np.asarray(values, dtype=float)
    if np.unique(values).size == 1:
        return np.zeros_like(values)
    centered = values-values.mean()
    sd = math.sqrt(float(centered@centered)/(len(values)-ddof))
    return centered/(sd+epsilon)


def subset_data(rewards, k, ddof, epsilon):
    return [(np.array(subset), advantages(np.asarray(rewards)[list(subset)], ddof, epsilon))
            for subset in itertools.combinations(range(len(rewards)), k)]


def explicit_objective(ratios, subsets, clip=.2):
    return float(np.mean([np.minimum(ratios[index]*adv,
                                     np.clip(ratios[index], 1-clip, 1+clip)*adv).mean()
                          for index, adv in subsets]))


def explicit_gradient(theta, features, subsets, clip=.2):
    ratio = np.exp(features@theta)
    pieces = []
    for index, adv in subsets:
        active = ((adv > 0) & (ratio[index] < 1+clip)) | ((adv < 0) & (ratio[index] > 1-clip))
        pieces.append(np.mean((adv*ratio[index]*active)[:, None]*features[index], axis=0))
    return np.mean(pieces, axis=0)


def compressed_gradient(theta, features, coefficients, clip=.2):
    ratio = np.exp(features@theta)
    weight = coefficients["positive"]*(ratio < 1+clip)+coefficients["negative"]*(ratio > 1-clip)
    return np.mean((weight*ratio)[:, None]*features, axis=0)


def binary_count_coefficients(n, k, s, ddof):
    """Conditional-inclusion coefficients; independent of root u_values()."""
    coefficients = []
    for reward, available_successes in ((1, s-1), (0, s)):
        if (reward == 1 and s == 0) or (reward == 0 and s == n):
            coefficients.append(0.)
            continue
        total = 0.
        for other_successes in range(k):
            failures = k-1-other_successes
            available_failures = n-1-available_successes
            if not 0 <= other_successes <= available_successes or not 0 <= failures <= available_failures:
                continue
            probability = math.comb(available_successes, other_successes)*math.comb(available_failures, failures)/math.comb(n-1, k-1)
            total_successes = other_successes+reward
            if total_successes in (0, k):
                advantage = 0.
            else:
                mean = total_successes/k
                sd = math.sqrt(k*mean*(1-mean)/(k-ddof))
                advantage = (reward-mean)/sd
            total += probability*advantage
        coefficients.append(total)
    return coefficients


def main():
    output = HERE/"subgroup_theory_audit.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite independent audit")
    names = ["subgroup_loss.py", "score_noise_probe.py", "structure_probe.py",
             "protocol_score_noise.json", "run_score_noise_01/results.json"]
    hashes = {name: digest(HERE/name) for name in names}
    spec = importlib.util.spec_from_file_location("readonly_subgroup_producer", HERE/"subgroup_loss.py")
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    rng = np.random.default_rng(261012777)
    identity_cases = []
    cases = [([0, 1, 0, 1, 1, 0], 3), ([0, 1, 2, 1, 0, 2], 3),
             ([0, .25, .75, 1, 0, .25, .75, 1], 4), ([.1]*10, 3), ([.1]*10, 6)]
    for rewards, k in cases:
        n = len(rewards)
        for ddof in (0, 1):
            for epsilon in (0., 1e-6):
                coeff = producer.signed_coefficients(rewards, k, ddof, epsilon)
                subsets = subset_data(rewards, k, ddof, epsilon)
                positive, negative, included = np.zeros(n), np.zeros(n), np.zeros(n)
                for index, adv in subsets:
                    positive[index] += np.maximum(adv, 0)
                    negative[index] += np.minimum(adv, 0)
                    included[index] += 1
                positive /= included
                negative /= included
                close(coeff["positive"], positive, "positive inclusion coefficient")
                close(coeff["negative"], negative, "negative inclusion coefficient")
                for _ in range(5):
                    ratio = np.exp(rng.normal(0, .5, n))
                    close(producer.compressed_objective(ratio, coeff), explicit_objective(ratio, subsets), "pointwise clipped objective")
                levels, counts = np.unique(rewards, return_counts=True)
                visited, feasible = 0, 0
                for level in range(len(levels)):
                    remaining = counts.copy(); remaining[level] -= 1
                    ranges = [range(min(int(c), k-1)+1) for c in remaining]
                    visited += math.prod(len(r) for r in ranges)
                    feasible += sum(sum(state) == k-1 for state in itertools.product(*ranges))
                check(feasible == coeff["histogram_states"], "reported states count feasible states only")
                check(feasible <= len(levels)*math.comb(k+len(levels)-2, len(levels)-1), "composition upper bound")
                identity_cases.append({"n": n, "k": k, "levels": len(levels), "ddof": ddof, "epsilon": epsilon,
                                       "cartesian_states_visited": visited, "feasible_histogram_states": feasible})
    # Repeated deterministic Adam from identical state, using independent explicit
    # versus compressed gradients. This compares the all-subgroups reference.
    rewards, k = np.array([0, 1, 2, 1, 0, 2], dtype=float), 3
    coeff = producer.signed_coefficients(rewards, k, 0, 1e-6)
    subsets = subset_data(rewards, k, 0, 1e-6)
    features = rng.normal(size=(len(rewards), 2))
    theta = [np.array([.11, -.13]), np.array([.11, -.13])]
    first, second = [np.zeros(2), np.zeros(2)], [np.zeros(2), np.zeros(2)]
    for step in range(1, 31):
        for j in range(2):
            gradient = (explicit_gradient(theta[j], features, subsets) if j == 0
                        else compressed_gradient(theta[j], features, coeff))
            first[j] = .9*first[j]+.1*gradient
            second[j] = .999*second[j]+.001*gradient**2
            theta[j] += .03*(first[j]/(1-.9**step))/(np.sqrt(second[j]/(1-.999**step))+1e-8)
        close(theta[0], theta[1], "Adam parameter path")
        close(first[0], first[1], "Adam first state")
        close(second[0], second[1], "Adam second state")
    # A middle reward changes advantage sign across subgroups; clipping its mean
    # advantage is not the expected clipped loss.
    ternary_coeff = producer.signed_coefficients([0, 1, 2], 2, normalization_epsilon=0.)
    ratio = np.array([1., 1.5, 1.])
    exact_ternary = producer.compressed_objective(ratio, ternary_coeff)
    collapsed = float(np.mean(np.minimum(ratio*ternary_coeff["mean"], np.clip(ratio, .8, 1.2)*ternary_coeff["mean"])))
    close(exact_ternary, -.05, "ternary signed clipping counterexample")
    close(collapsed, 0., "invalid mean-then-clip result")
    # Group-dependent total-token normalization cannot be represented by the
    # count-only alpha coefficients from reward categories alone.
    rewards, lengths = np.array([0., 1., 1.]), np.array([1., 1., 3.])
    group_normalized = np.mean([float(lengths[ix]@adv/lengths[ix].sum())
                                for ix, adv in subset_data(rewards, 2, 0, 0.)])
    response_normalized = producer.compressed_objective(np.ones(3), producer.signed_coefficients(rewards, 2, normalization_epsilon=0.))
    close(group_normalized, 1/6, "group total-token denominator counterexample")
    close(response_normalized, 0., "response-token-mean target")
    close(np.mean(np.minimum([.5, 1.5], np.clip([.5, 1.5], .8, 1.2))), .85, "token clipping before mean")
    # Read and independently recompute all noise-model moment rows from the
    # conditional-inclusion coefficient vector, including covariance zero.
    noise = json.loads((HERE/"run_score_noise_01/results.json").read_text(encoding="utf-8"))
    cfg = json.loads((HERE/"protocol_score_noise.json").read_text(encoding="utf-8"))
    cache = {}
    for n in cfg["supergroup_sizes"]:
        for ddof in cfg["ddofs"]:
            array = np.array([binary_count_coefficients(n, cfg["reference_k"], s, ddof) for s in range(n+1)])
            signal = np.arange(n+1)/n*array[:, 0]
            noise_variance = (np.arange(n+1)*array[:, 0]**2+(n-np.arange(n+1))*array[:, 1]**2)/n**2
            cache[n, ddof] = signal, noise_variance
    for row in noise["rows"]:
        p, n, ddof, c = (row[key] for key in ("p", "n", "ddof", "c"))
        k, a = cfg["reference_k"], cfg["reward_score_scale"]
        s, nv = cache[n, ddof]
        fs, fnv = cache[k, ddof]
        pn = np.array([math.comb(n, j)*p**j*(1-p)**(n-j) for j in range(n+1)])
        pk = np.array([math.comb(k, j)*p**j*(1-p)**(k-j) for j in range(k+1)])
        mean, fmean = float(pn@s), float(pk@fs)
        sv, fsv = float(pn@(s-mean)**2)*a*a, float(pk@(fs-fmean)**2)*a*a
        vn, fvn = float(pn@nv), float(pk@fnv)
        total, baseline = sv+c*c*vn, (fsv+c*c*fvn)/(n/k)
        close([row["mean"], row["fixed8_mean"], row["subgroup_signal_variance"], row["fixed8_signal_variance"],
               row["subgroup_noise_unit_variance"], row["fixed8_noise_unit_variance"], row["subgroup_total_variance"],
               row["matched_disjoint_variance"], row["variance_ratio"]],
              [a*mean, a*fmean, sv, fsv, vn, fvn, total, baseline, total/baseline], "all noise-model moments")
        check(total <= baseline+3e-11, "same-response-count Rao-Blackwell variance inequality")
    check(all(digest(HERE/name) == hashes[name] for name in names), "producer and saved inputs unchanged")
    result = {
        "status": "passed", "checks": int(CHECKS), "maximum_absolute_error": MAX_ERROR,
        "source_sha256": digest(Path(__file__)), "input_sha256": hashes, "inputs_unchanged": True,
        "identity_cases": identity_cases, "adam_steps_checked": 30, "noise_moment_rows_checked": len(noise["rows"]),
        "identity_proof": {
            "target": "Uniform average over all size-k subsets S of a fixed n-response dataset; each subset uses 1/k times the sum of response losses.",
            "coefficient": "alpha_i^+=E[max(A_i(S),0)|i in S], alpha_i^-=E[min(A_i(S),0)|i in S]. The other k-1 reward counts have the multivariate hypergeometric law used in the producer.",
            "clipping": "min(rho*A,clip(rho)*A)=A^+*min(rho,clip(rho))+A^-*max(rho,clip(rho)).",
            "averaging": "Pr(i in S)=k/n cancels the subset 1/k factor, giving (1/n) sum_i [alpha_i^+ min(rho_i,clip(rho_i))+alpha_i^- max(rho_i,clip(rho_i))].",
            "token_extension": "If ratio_it is subgroup-independent and each response uses its own fixed token-mean weights, average the positive min term and negative max term over tokens separately. Averaging ratios before clipping is invalid.",
            "fixed_global_denominator": "For target (1/D) sum_{i in S,t} loss_it with subgroup-independent D, the compressed prefactor is k/(n*D), not automatically 1/n. The current scalar API does not implement token aggregation itself.",
            "conditional_scope": "Pointwise identity for fixed rewards, frozen/detached advantages and sampling-policy quantities, fixed clipping conventions and subgroup-independent ratios. It is not identity with a single full-n normalization or ordinary realized disjoint-partition GRPO."
        },
        "gradient_optimizer_scope": {
            "gradient": "Pointwise equal differentiable functions have equal gradients. At clipping knots an identical derivative/subgradient convention is required; finite-precision reductions can differ numerically.",
            "path": "Same fixed data, same forward randomness, same optimizer state/hyperparameters, same gradient and deterministic updates imply the same repeated Adam path by induction. This compares compression to explicit averaging of all subgroups at every update.",
            "exclusions": "Not a claim that ordinary random partitions, data-dependent resampling, fresh dropout per subgroup, different minibatch schedules, or an expectation-matched stochastic estimator follow the same path.",
            "sampling_target": "The finite-dataset algebra survives any fixed data. Unbiasedness for the fixed-k population kernel additionally needs iid responses and n fixed independently of their outcomes. Adaptive stop/select rules can change that population target."
        },
        "counterexamples": {
            "ternary_mean_then_clip": {"rewards": [0, 1, 2], "k": 2, "ratios": [1., 1.5, 1.], "epsilon": 0., "signed_exact_loss": exact_ternary, "collapsed_mean_loss": collapsed},
            "group_total_token_denominator": {"rewards": [0, 1, 1], "lengths": [1, 1, 3], "k": 2, "all_ratios": 1., "group_denominator_loss": float(group_normalized), "response_mean_loss": response_normalized,
                                              "limit": "Reward-only count compression fails here. A larger sufficient state including token lengths could restore exact enumeration; no general impossibility claim."},
            "ratio_mean_before_token_clip": {"ratios": [.5, 1.5], "positive_advantage": 1., "clip_epsilon": .2, "correct_token_mean": .85, "invalid_mean_ratio_loss": 1.}
        },
        "complexity": {
            "notation": "L distinct exact reward levels; remaining counts C'_j after including the focal response.",
            "actual_cartesian_iteration_count": "sum_focal_level product_j (min(C'_j,k-1)+1), at most L*k^L. Each visited tuple tests a length-L sum; accepted tuples additionally use O(L) arithmetic.",
            "implementation_time": "Unit-arithmetic upper bound O(n log n + nL + L^2*k^L), before big-integer binomial arithmetic costs.",
            "accepted_state_count": "Per focal level at most binom(k+L-2,L-1), the number of nonnegative compositions of k-1 into L counts; capacity bounds reduce it. histogram_states reports accepted states, not Cartesian tuples visited.",
            "possible_direct_composition_time": "A different implementation enumerating only feasible compositions could use O(L^2*binom(k+L-2,L-1)) arithmetic plus setup. That bound must not be attributed to the current Cartesian loops.",
            "space": "O(n+L) working arrays excluding big-integer temporary arithmetic; no list of all binom(n,k) subsets is stored by the producer.",
            "alphabet_scope": "np.unique uses exact floating equality. Reward binning or replacing continuous scores by <=4 levels changes the target and is outside the identity."
        },
        "valid_joint_policy_noise": {
            "model": "R~Bernoulli(sigmoid(b+a*theta)), Y~Normal(c*theta,1), independent, reward R. At theta=0 the policy score is a(R-p)+cY; its conditional noise is a genuine policy-score component.",
            "fixed_noise_variance": "Conditional on a mixed k-group, sum_i A_i^2=k-ddof when normalization epsilon is zero. The noise variance is c^2*(k-ddof)/k^2; multiply by 1-p^k-(1-p)^k.",
            "subgroup_noise_variance": "For n responses with s successes, mean coefficients satisfy alpha_1=n*u_n(s)/s and alpha_0=-n*u_n(s)/(n-s). Thus conditional noise variance is c^2*u_n(s)^2*(1/s+1/(n-s)), with zero for homogeneous counts.",
            "total_variance": "Conditional noise mean is zero and Y is independent, so signal variance plus expected conditional noise variance is exact. Matched disjoint n/k groups have fixed-k variance divided by n/k.",
            "limits": "These formulas require epsilon=0, scalar score model, iid responses and fixed n. They establish estimator moments, not neural optimization or token/GPU cost benefits."
        },
        "numerical_edge_found": {"producer_hash_when_found": "e349e18e7821fe331b578dd3e75f993beF6D586F482C171474B7E5E568BC008F".lower(),
                                 "input": "rewards=[.1]*10, epsilon=0, k=3 or 6", "original_observation": "All mean coefficients were -1 at k3 or +1 at k6 because a tiny rounded homogeneous standard deviation bypassed the zero guard.",
                                 "required_resolution": "Detect homogeneous occupied reward levels structurally before floating normalization. This audit requires the mathematically zero result and records the tested producer hash."},
        "novelty_judgment": "This is exact finite-alphabet compression of a complete U-statistic/clipped surrogate. The algebra, Rao-Blackwell variance comparison and deterministic-optimizer equivalence are not claimed novel. A distinct computational or learning contribution needs separate evidence."
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "checks": int(CHECKS), "maximum_error": MAX_ERROR,
                      "noise_rows": len(noise["rows"]), "producer_hash": hashes["subgroup_loss.py"]}, indent=2))


if __name__ == "__main__":
    main()
