"""Independent algebra, exact finite-distribution and engineering CI checks.

This performs no policy learning or new experimental grid. It checks the
finite-confidence module against scalar/Fraction derivations and exact bounded
observation distributions, preserving earlier scientific artifacts.
"""
from __future__ import annotations

import hashlib
from fractions import Fraction as F
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
from finite_confidence import finite_difference_bounds, possible_tail_subsets, static_tail_design

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
CHECKS, MAX_ERROR = 0, 0.0


def check(condition, label):
    global CHECKS
    CHECKS += 1
    if not bool(condition):
        raise AssertionError(label)


def close(actual, expected, label, tolerance=2e-12):
    global MAX_ERROR
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    check(a.shape == b.shape, label+" shape")
    check(np.isfinite(a).all() and np.isfinite(b).all(), label+" finite")
    error = float(np.max(np.abs(a-b))) if a.size else 0.0
    MAX_ERROR = max(MAX_ERROR, error)
    check(error <= tolerance, label+f" error {error}")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independent_subsets(lo, hi, k):
    output = []
    for selected in itertools.combinations(range(len(lo)), k):
        outside = [j for j in range(len(lo)) if j not in selected]
        if not outside or max(lo[j] for j in selected) <= min(hi[j] for j in outside):
            output.append(selected)
    return output


def risk(values, subsets):
    return min(sum(values[j] for j in s)/len(s) for s in subsets)


def exact_algebra_checks():
    rng = np.random.default_rng(261012601)
    fixtures = 0
    for n in range(1, 7):
        for k in range(1, n+1):
            for _ in range(12):
                lo = [F(int(x), 8) for x in rng.integers(-8, 9, n)]
                hi = [x+F(int(d), 8) for x, d in zip(lo, rng.integers(0, 9, n))]
                expected = independent_subsets(lo, hi, k)
                all_s, mask = possible_tail_subsets(list(map(float, lo)), list(map(float, hi)), k)
                check([tuple(s) for s in all_s[mask]] == expected, "exact static weak-rank feasibility, including k=N")
                # Each feasible set has an explicit endpoint witness.
                for selected in expected:
                    values = [lo[j] if j in selected else hi[j] for j in range(n)]
                    check(sum(values[j] for j in selected)/k == sum(sorted(values)[:k])/k, "static support tail witness")
                a = [lo[j]+(hi[j]-lo[j])*F(int(rng.integers(0, 9)), 8) for j in range(n)]
                b = [lo[j]+(hi[j]-lo[j])*F(int(rng.integers(0, 9)), 8) for j in range(n)]
                av = [sum(a[j] for j in s)/k for s in expected]
                bv = [sum(b[j] for j in s)/k for s in expected]
                matrix = [[aa-bb for bb in bv] for aa in av]
                delta = min(av)-min(bv)
                check(min(max(row) for row in matrix) == max(min(matrix[i][j] for i in range(len(matrix))) for j in range(len(bv))) == delta, "exact additive minmax=maxmin risk-difference identity")
                lower, upper = [], []
                for row in matrix:
                    lower.append([x-F(int(rng.integers(0, 17)), 8) for x in row])
                    upper.append([x+F(int(rng.integers(0, 17)), 8) for x in row])
                lower_strong = min(max(row) for row in lower)
                lower_weak = max(min(lower[i][j] for i in range(len(lower))) for j in range(len(bv)))
                upper_strong = max(min(upper[i][j] for i in range(len(upper))) for j in range(len(bv)))
                upper_weak = min(max(row) for row in upper)
                check(lower_weak <= lower_strong <= delta <= upper_strong <= upper_weak, "entrywise interval monotonicity and correct minmax orientation")
                check(risk(lo, expected) <= risk(a, expected) <= risk(hi, expected), "known-support functional interval")
                fixtures += 1
    return {"fraction_fixtures": fixtures, "weak_ties_and_full_pool_tail_tested": True,
            "identity": "min_S max_T D_ST = max_T min_S D_ST = F_candidate-F_current, for additive D_ST",
            "stronger_valid_interval": "[min_S max_T L_ST, max_T min_S U_ST]"}


def independent_formula(mc, mo, nc, no, bc, bo, k, delta, m, method):
    lc, uc = map(list, bc)
    lo, uo = map(list, bo)
    sc, so = independent_subsets(lc, uc, k), independent_subsets(lo, uo, k)
    support_lo, support_hi = risk(lc, sc)-risk(uo, so), risk(uc, sc)-risk(lo, so)
    if method == "pair_aggregate":
        logarithm = math.log(len(sc)*len(so)*math.pi**2*m*m/(3*delta))
        points, proxy, radii = [], [], []
        for s in sc:
            points.append([])
            proxy.append([])
            radii.append([])
            for t in so:
                center = sum(mc[i] for i in s)/k-sum(mo[j] for j in t)/k
                variance = (sum((uc[i]-lc[i])**2/nc[i] for i in s)+sum((uo[j]-lo[j])**2/no[j] for j in t))/(k*k)
                points[-1].append(center)
                proxy[-1].append(variance)
                radii[-1].append(math.sqrt(.5*variance*logarithm))
        lower = min(max(p-r for p, r in zip(pp, rr)) for pp, rr in zip(points, radii))
        upper = max(min(points[i][j]+radii[i][j] for i in range(len(sc))) for j in range(len(so)))
        details = {"pair_estimates": points, "pair_variance_proxy": proxy, "pair_radii": radii}
    else:
        logarithm = math.log(2*len(lc)*math.pi**2*m*m/(3*delta))
        rc = [(u-l)*math.sqrt(logarithm/(2*n)) for l, u, n in zip(lc, uc, nc)]
        ro = [(u-l)*math.sqrt(logarithm/(2*n)) for l, u, n in zip(lo, uo, no)]
        cl = [max(l, a-r) for l, a, r in zip(lc, mc, rc)]
        cu = [min(u, a+r) for u, a, r in zip(uc, mc, rc)]
        ol = [max(l, a-r) for l, a, r in zip(lo, mo, ro)]
        ou = [min(u, a+r) for u, a, r in zip(uo, mo, ro)]
        lower, upper = risk(cl, sc)-risk(ou, so), risk(cu, sc)-risk(ol, so)
        details = {"candidate_coordinate_lower": cl, "candidate_coordinate_upper": cu,
                   "current_coordinate_lower": ol, "current_coordinate_upper": ou}
    return max(lower, support_lo), min(upper, support_hi), details


def formula_checks():
    rng = np.random.default_rng(261012602)
    for iteration in range(240):
        n = int(rng.integers(1, 7))
        k = int(rng.integers(1, n+1))
        lc, lo = rng.uniform(-1, 1, (2, n))
        uc, uo = lc+rng.uniform(.01, .3, n), lo+rng.uniform(.01, .3, n)
        mc, mo = lc+rng.random(n)*(uc-lc), lo+rng.random(n)*(uo-lo)
        nc, no = rng.integers(1, 100001, (2, n))
        delta, m = (.025 if iteration%2 else .05), int(rng.integers(1, 246))
        for method in ("pair_aggregate", "coordinate"):
            result = finite_difference_bounds(mc, mo, nc, no, (lc, uc), (lo, uo), k, delta, m, method)
            low, high, expected = independent_formula(mc, mo, nc, no, (lc, uc), (lo, uo), k, delta, m, method)
            close([result["lower"], result["upper"]], [low, high], "scalar independent interval formula")
            for name, value in expected.items():
                close(result[name], value, "scalar independent "+name)
            expected_decision = "accept" if low > 0 else "reject" if high <= 0 else "undecided"
            check(result["decision"] == expected_decision, "strict acceptance and nonpositive rejection")
            check(result["certified"] == (expected_decision == "accept") and result["nonimprovement_certified"] == (expected_decision == "reject"), "separate accepted/rejected flags")
            check(result["evaluation_samples"] == int(nc.sum()+no.sum()), "both routes' sample cost")
            stats = result["simultaneous_statistics"]
            radius_log = math.log(stats*math.pi**2*m*m/(3*delta))
            close(2*math.exp(-radius_log)*stats, 6*delta/(math.pi**2*m*m), "per-checkpoint failure union over every statistic")
            # Tightening total delta must widen, never tighten, the same interval.
            tighter = finite_difference_bounds(mc, mo, nc, no, (lc, uc), (lo, uo), k, delta/2, m, method)
            check(tighter["lower"] <= result["lower"]+1e-12 and tighter["upper"] >= result["upper"]-1e-12, "direct .05 versus screened .025 has nested finite intervals")
    partial = sum(6*.05/(math.pi**2*m*m) for m in range(1, 100001))
    check(0 < .05-partial < 6*.05/(math.pi**2*100000), "summable time union and integral remainder bound")
    return {"random_unequal_count_heterogeneous_support_cases": 240, "methods_per_case": 2,
            "delta_values": [.025, .05], "checkpoint_indices": "1..245",
            "time_union": "sum_m 6 delta/(pi^2 m^2)=delta; no optional-stopping restriction beyond fixed evaluation schedule"}


def exact_distribution_checks():
    """Exact unequal-count independent Bernoulli sums, not Gaussian simulation."""
    counts, probabilities = [3, 4, 5, 6], [F(1, 4), F(1, 2), F(3, 4), F(1, 4)]
    distribution = {}
    for successes in itertools.product(*(range(n+1) for n in counts)):
        probability = F(1)
        for x, n, p in zip(successes, counts, probabilities):
            probability *= math.comb(n, x)*p**x*(1-p)**(n-x)
        value = sum(F(successes[i], counts[i]) for i in (0, 1))/2-sum(F(successes[i], counts[i]) for i in (2, 3))/2
        distribution[value] = distribution.get(value, F(0))+probability
    check(sum(distribution.values()) == 1, "exact bounded distribution mass")
    target = sum(probabilities[:2])/2-sum(probabilities[2:])/2
    check(sum(x*p for x, p in distribution.items()) == target, "exact unbiased independent-route difference")
    variance = sum((x-target)**2*p for x, p in distribution.items())
    expected_variance = sum(probabilities[i]*(1-probabilities[i])/counts[i] for i in range(4))/4
    check(variance == expected_variance, "exact paired-task weighted variance under route independence")
    records = []
    for delta in (.025, .05, .4):
        result = finite_difference_bounds([float(p) for p in probabilities[:2]], [float(p) for p in probabilities[2:]], counts[:2], counts[2:], ([0, 0], [1, 1]), ([0, 0], [1, 1]), 2, delta, 1)
        radius = float(result["pair_radii"][0, 0])
        probability = sum(p for value, p in distribution.items() if abs(float(value-target)) > radius)
        bound = 6*delta/math.pi**2
        check(float(probability) <= bound, "exact finite-distribution error below per-pair/time allocation")
        records.append({"delta": delta, "radius": radius, "exact_failure_probability": float(probability), "hoeffding_allocation": bound})
    return {"support_points": len(distribution), "raw_binomial_outcome_combinations": math.prod(n+1 for n in counts),
            "counts_candidate_current": counts, "exact_target": str(target), "exact_variance": str(variance), "checks": records}


def engineering_checks():
    cases = []
    for gap, expected in ((0.0, "reject"), (1e-9, "accept"), (-1e-9, "reject")):
        current = np.array([.1, .2, .3, .4])
        candidate = current+gap
        for method in ("pair_aggregate", "coordinate"):
            output = finite_difference_bounds(candidate, current, [1]*4, [1]*4, (candidate, candidate), (current, current), 2, .05, 1, method)
            check(output["decision"] == expected, "exact zero/equality support uses strict improvement")
            close([output["lower"], output["upper"]], [gap, gap], "known deterministic return support collapses interval")
            cases.append({"gap": gap, "method": method, "decision": output["decision"]})
    bounds = (np.array([.10, .35, .36, .80]), np.array([.325, .575, .585, 1.025]))
    design = static_tail_design(bounds, bounds, 2)
    check(design["union_active_mask"].tolist() == [True, True, True, False], "static support permits inactive fourth task")
    counts = [10000, 10000, 10000, 1]
    candidate, current = np.array([.22, .47, .48, .91]), np.array([.20, .45, .46, .92])
    outputs = {}
    for method in ("pair_aggregate", "coordinate"):
        outputs[method] = finite_difference_bounds(candidate, current, counts, counts, bounds, bounds, 2, .05, 3, method)
        altered_c, altered_o = candidate.copy(), current.copy()
        altered_c[3], altered_o[3] = .80, 1.025
        altered = finite_difference_bounds(altered_c, altered_o, counts, counts, bounds, bounds, 2, .05, 3, method)
        close([altered["lower"], altered["upper"]], [outputs[method]["lower"], outputs[method]["upper"]], "inactive return cannot influence certificate")
    check(outputs["pair_aggregate"]["lower"] > outputs["coordinate"]["lower"], "direct aggregate is stronger in matched-count fixture")
    check(outputs["pair_aggregate"]["upper"] < outputs["coordinate"]["upper"], "direct aggregate avoids separate-route radius addition in fixture")
    uncertain = finite_difference_bounds([.2]*4, [.2]*4, [10]*4, [10]*4, ([0]*4, [.225]*4), ([0]*4, [.225]*4), 2, .05, 1)
    check(uncertain["decision"] == "undecided", "overlapping noisy zero-improvement interval remains undecided")
    base = dict(candidate_means=[.1, .1], current_means=[.1, .1], candidate_counts=[10, 10], current_counts=[10, 10], candidate_bounds=([0, 0], [.225, .225]), current_bounds=([0, 0], [.225, .225]), k=1, delta=.05, round_index=1)
    invalid = [{"candidate_counts": [0, 1]}, {"current_counts": [1.1, 2]}, {"round_index": 0}, {"round_index": 1.5}, {"round_index": True}, {"delta": 0}, {"delta": 1}, {"k": 0}, {"k": 3}, {"k": True}, {"candidate_means": [np.nan, .1]}, {"candidate_means": [.3, .1]}, {"candidate_bounds": ([.2, 0], [.1, .2])}, {"method": "unknown"}, {"improvement_threshold": np.inf}]
    for changes in invalid:
        try:
            finite_difference_bounds(**(base|changes))
        except ValueError:
            check(True, "invalid input rejected")
        else:
            check(False, "invalid input accepted: "+repr(changes))
    return {"exact_sign_cases": cases, "inactive_task_invariance": True,
            "matched_count_aggregate_vs_coordinate_fixture": {method: {key: value[key] for key in ("lower", "upper", "decision")} for method, value in outputs.items()},
            "invalid_inputs_rejected": len(invalid)}


def main():
    output = HERE/"finite_confidence_verification.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite a completed independent verification")
    started = time.perf_counter()
    protected = []
    for directory in ("run_stage1_01", "run_stage2_01", "run_stage2_confirmation_01", "run_support_pruned_01"):
        protected.extend(path for path in (PARENT/directory).rglob("*") if path.is_file())
    protected.extend(PARENT.glob("*.py"))
    protected.extend(PARENT.glob("protocol*.json"))
    protected.extend((HERE/"finite_confidence.py", Path(__file__).resolve()))
    before = {str(path): sha(path) for path in protected}
    sections = {"exact_algebra": exact_algebra_checks(), "independent_formulas": formula_checks(),
                "exact_bounded_distribution": exact_distribution_checks(), "engineering": engineering_checks()}
    for path, digest in before.items():
        check(sha(path) == digest, "previous artifacts and verified sources unchanged")
    result = {"status": "passed", "checks": CHECKS, "maximum_numeric_error": MAX_ERROR,
              "runtime_seconds": time.perf_counter()-started, "sections": sections,
              "unchanged_input_files": len(before), "source_sha256": sha(HERE/"finite_confidence.py"),
              "verifier_sha256": sha(__file__),
              "confidence_contract": {"policies": "Frozen candidate/current, possibly selected conditional on independent proposal data",
                                      "schedule": "Every route/task count checkpoint, including partial last round, fixed conditional on independent proposal and gate before any finite-evaluation return",
                                      "streams": "Independent across task and between current/candidate; no CRN primary",
                                      "stopping": "Time-uniform across every positive integer checkpoint index by summable union",
                                      "direct_total_delta": .05, "screened_directional_delta": .025, "screened_finite_delta": .025,
                                      "direct_half_diagnostic_delta": .025,
                                      "screen_negative": "Only a local derivative screen-out, not a finite-return nonimprovement certificate"},
              "limitations": ["No learning experiment or broad grid was run by this verifier.",
                              "Numerical tests support the algebra/implementation; the stated Hoeffding union argument supplies coverage under its assumptions.",
                              "Observations within a trajectory may be dependent; each complete trajectory return must be independent across fresh rollout replicates.",
                              "Evaluation-return-adaptive counts are not supported by the checkpoint-index bound.",
                              "Coordinate and pair methods each spend the supplied total delta separately; do not intersect them at unchanged total delta.",
                              "A negative directional screen is not finite-step rejection; only upper<=0 from finite evaluation certifies nonimprovement."]}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "checks", "maximum_numeric_error", "runtime_seconds", "unchanged_input_files")}, indent=2))


if __name__ == "__main__":
    main()
