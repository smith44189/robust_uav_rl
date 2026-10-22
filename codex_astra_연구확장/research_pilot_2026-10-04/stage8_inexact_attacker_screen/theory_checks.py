"""Exact, bounded analytic checks for the first inexact-attacker screen.

This file derives classical facts; it proposes neither a new algorithm nor an
RL result. Only fractions.Fraction is used for mathematical computations.
The examples are fixed below, not selected from an experimental grid.

Convention: defender x minimizes x^T A q over the simplex, attacker q
maximizes it. Risk R(x)=max_j (A^T x)_j. The finite defender step is the
Euclidean simplex projection of x-eta*A*q, with exactly the same eta for
the exact and inexact counterfactual at the same x.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from fractions import Fraction as F
from pathlib import Path


CHECKS: list[dict] = []


def check(name, condition, **evidence):
    CHECKS.append({"name": name, "passed": bool(condition), **evidence})
    if not condition:
        raise AssertionError(name)


def dot(a, b):
    return sum((u * v for u, v in zip(a, b)), F(0))


def sub(a, b):
    return tuple(u - v for u, v in zip(a, b))


def norm2(a):
    return dot(a, a)


def centered(a):
    mean = sum(a, F(0)) / len(a)
    return tuple(u - mean for u in a)


def gradient(A, q):
    return tuple(dot(row, q) for row in A)


def column_values(A, x):
    return tuple(dot(x, col) for col in zip(*A))


def risk(A, x):
    return max(column_values(A, x))


def active(A, x):
    values = column_values(A, x)
    return tuple(j for j, value in enumerate(values) if value == max(values))


def simplex_projection(z):
    """Exact sort/threshold projection; checked independently by KKT below."""
    ordered = sorted(z, reverse=True)
    running = F(0)
    threshold = None
    for k, value in enumerate(ordered, 1):
        running += value
        candidate = (running - 1) / k
        if value > candidate:
            threshold = candidate
    assert threshold is not None
    return tuple(max(F(0), value - threshold) for value in z)


def step(A, x, q, eta, tag):
    g = gradient(A, q)
    z = tuple(u - eta * v for u, v in zip(x, g))
    result = simplex_projection(z)
    positive = [i for i, value in enumerate(result) if value > 0]
    threshold = z[positive[0]] - result[positive[0]]
    check(tag + "/projection_feasible", min(result) >= 0 and sum(result) == 1)
    check(tag + "/projection_KKT", all(
        z[i] - result[i] == threshold if result[i] > 0 else z[i] <= threshold
        for i in range(len(z))))
    return result


def comparison(A, x, q_exact, q_inexact, eta, tag):
    exact_x = step(A, x, q_exact, eta, tag + "/exact")
    inexact_x = step(A, x, q_inexact, eta, tag + "/inexact")
    base = risk(A, x)
    exact_gap = base - dot(x, gradient(A, q_exact))
    inexact_gap = base - dot(x, gradient(A, q_inexact))
    check(tag + "/reference_is_exact_BR", exact_gap == 0)
    return {
        "A": A, "x": x, "eta": eta,
        "exact_q": q_exact, "inexact_q": q_inexact,
        "oracle_gap_exact": exact_gap, "oracle_gap_inexact": inexact_gap,
        "risk_before": base, "exact_x_after": exact_x,
        "inexact_x_after": inexact_x, "risk_after_exact": risk(A, exact_x),
        "risk_after_inexact": risk(A, inexact_x),
        "exact_risk_change": risk(A, exact_x) - base,
        "inexact_risk_change": risk(A, inexact_x) - base,
        "inexact_minus_exact_after_risk": risk(A, inexact_x) - risk(A, exact_x),
        "active_columns_before": active(A, x),
        "active_columns_after_exact": active(A, exact_x),
        "active_columns_after_inexact": active(A, inexact_x),
    }


def epsilon_subgradient_all_z(A, x, q, tag):
    """Exhaust all kinks/endpoints of the 2D piecewise-affine difference.

    z=(p,1-p). The minimum over p in [0,1] of R(z)-R(x)-g.(z-x)+eps
    occurs at an endpoint or pairwise affine-column intersection. Thus this
    finite check proves the inequality on the entire two-action simplex.
    It is in addition to, not a replacement for, the general algebraic proof.
    """
    assert len(A) == 2
    candidates = {F(0), F(1)}
    for j in range(len(A[0])):
        for k in range(j):
            denominator = (A[0][j] - A[1][j]) - (A[0][k] - A[1][k])
            if denominator:
                p = (A[1][k] - A[1][j]) / denominator
                if 0 <= p <= 1:
                    candidates.add(p)
    g = gradient(A, q)
    eps = risk(A, x) - dot(x, g)
    slacks = []
    for p in sorted(candidates):
        z = (p, 1 - p)
        slack = risk(A, z) - risk(A, x) - dot(g, sub(z, x)) + eps
        check(tag + "/all_z_breakpoint_" + str(p), slack >= 0)
        # Direct identity: the subgradient slack equals R(z)-L(z,q).
        check(tag + "/slack_identity_" + str(p), slack == risk(A, z) - dot(z, g))
        slacks.append({"z": z, "slack": slack})
    return {"epsilon": eps, "minimum_slack_over_entire_simplex": min(v["slack"] for v in slacks),
            "breakpoint_evaluations": slacks}


def main():
    A = ((F(1), F(0)), (F(0), F(1)))
    e1, e2 = (F(1), F(0)), (F(0), F(1))
    x = (F(51, 100), F(49, 100))

    controlled = comparison(A, x, e1, e2, F(1, 100), "controlled")
    check("controlled/exact_decreases", controlled["exact_risk_change"] == -F(1, 200))
    check("controlled/inexact_increases", controlled["inexact_risk_change"] == F(1, 200))
    check("controlled/same_active_column_both_steps", controlled["active_columns_before"] ==
          controlled["active_columns_after_exact"] == controlled["active_columns_after_inexact"] == (0,))
    check("controlled/no_projection_boundary", min(controlled["exact_x_after"]) > 0 and
          min(controlled["inexact_x_after"]) > 0)
    check("controlled/extra_harm", controlled["inexact_minus_exact_after_risk"] == F(1, 100))

    overshoot = comparison(A, x, e1, (F(1, 2), F(1, 2)), F(1, 10), "overshoot")
    check("overshoot/exact_BR_increases_risk", overshoot["exact_risk_change"] == F(3, 100))
    check("overshoot/exact_changes_active_column", overshoot["active_columns_after_exact"] == (1,))
    check("overshoot/nonzero_gap_can_have_better_finite_step",
          overshoot["oracle_gap_inexact"] == F(1, 100) and
          overshoot["inexact_risk_change"] == 0 and
          overshoot["risk_after_inexact"] < overshoot["risk_after_exact"])

    tie = comparison(A, (F(1, 2), F(1, 2)), e1, (F(1, 2), F(1, 2)),
                     F(1, 10), "exact_tie")
    check("tie/both_attacker_choices_exact", tie["oracle_gap_inexact"] == 0)
    check("tie/arbitrary_exact_subgradient_can_ascend", tie["exact_risk_change"] == F(1, 20))
    check("tie/exact_mixed_subgradient_can_stay_optimal", tie["inexact_risk_change"] == 0)
    tie["inexact_label_caveat"] = "Both attacker choices are EXACT here; shared comparison schema only."

    small_gap = []
    for denominator in (10, 100, 1000, 1000000):
        delta = F(1, denominator)
        x_delta = (F(1, 2) + delta, F(1, 2) - delta)
        epsilon = risk(A, x_delta) - dot(x_delta, gradient(A, e2))
        error_squared = norm2(sub(gradient(A, e2), gradient(A, e1)))
        check("small_gap/unique_BR_" + str(denominator), active(A, x_delta) == (0,))
        check("small_gap/epsilon_" + str(denominator), epsilon == 2 * delta)
        check("small_gap/constant_gradient_error_" + str(denominator), error_squared == 2)
        small_gap.append({"delta": delta, "epsilon": epsilon, "gradient_error_squared": error_squared,
                          "projected_tangent_gradient_error_squared": norm2(sub(centered(e2), centered(e1)))})

    epsilon_checks = {
        "controlled_inexact": epsilon_subgradient_all_z(A, x, e2, "epsilon/controlled"),
        "overshoot_mixture": epsilon_subgradient_all_z(A, x, (F(1, 2), F(1, 2)), "epsilon/mixture"),
        "exact_tie": epsilon_subgradient_all_z(A, (F(1, 2), F(1, 2)), e1, "epsilon/tie"),
    }

    # A fixed three-step arithmetic check of the classical telescoping bound;
    # these are NOT experimental learning baselines or a searched benchmark.
    trajectory = [(e2, F(1, 100)), ((F(3, 4), F(1, 4)), F(1, 50)), (e1, F(1, 20))]
    star = (F(1, 2), F(1, 2))
    start = x
    weighted_risk_gap = weighted_epsilon = squared_step_gradient = eta_sum = F(0)
    weighted_x = (F(0), F(0))
    trajectory_records = []
    for t, (q, eta) in enumerate(trajectory):
        g = gradient(A, q)
        eps = risk(A, x) - dot(x, g)
        x_next = step(A, x, q, eta, "telescoping/" + str(t))
        lhs = norm2(sub(x_next, star))
        rhs = norm2(sub(x, star)) - 2 * eta * (risk(A, x) - risk(A, star)) + 2 * eta * eps + eta**2 * norm2(g)
        check("telescoping/one_step_bound_" + str(t), lhs <= rhs)
        weighted_risk_gap += eta * (risk(A, x) - risk(A, star))
        weighted_epsilon += eta * eps
        squared_step_gradient += eta**2 * norm2(g)
        eta_sum += eta
        weighted_x = tuple(a + eta * b for a, b in zip(weighted_x, x))
        trajectory_records.append({"x_before": x, "q": q, "eta": eta, "epsilon": eps,
                                   "squared_distance_after": lhs, "bound_rhs": rhs})
        x = x_next
    bound = (norm2(sub(start, star)) + squared_step_gradient) / (2 * eta_sum) + weighted_epsilon / eta_sum
    average_x = tuple(v / eta_sum for v in weighted_x)
    average_gap = risk(A, average_x) - risk(A, star)
    check("telescoping/weighted_mean_value_bound", weighted_risk_gap / eta_sum <= bound)
    check("telescoping/Jensen_and_averaged_iterate", average_gap <= weighted_risk_gap / eta_sum)

    # Unique active-column margin bounds inactive attacker probability.
    margin_x, margin_q, eta = (F(3, 5), F(2, 5)), (F(9, 10), F(1, 10)), F(1, 10)
    exact_g, approximate_g = e1, gradient(A, margin_q)
    margin = column_values(A, margin_x)[0] - column_values(A, margin_x)[1]
    eps = risk(A, margin_x) - dot(margin_x, approximate_g)
    inactive_mass = margin_q[1]
    diameter_squared = norm2(sub(centered(e1), centered(e2)))
    gradient_error_squared = norm2(sub(centered(approximate_g), centered(exact_g)))
    bound_error_squared = diameter_squared * (eps / margin)**2
    check("margin/inactive_mass_bound", inactive_mass <= eps / margin)
    check("margin/tangent_gradient_bound", gradient_error_squared <= bound_error_squared)
    x_next = step(A, margin_x, margin_q, eta, "margin/update")
    alignment = dot(centered(exact_g), centered(approximate_g))
    critical_eta = margin / dot(centered(approximate_g), sub(e1, e2))
    check("margin/stays_in_same_active_region", eta < critical_eta and active(A, x_next) == (0,))
    check("margin/positive_alignment", alignment > 0)
    check("margin/exact_risk_change_in_active_region", risk(A, x_next) - risk(A, margin_x) == -eta * alignment)

    # Separate SMOOTH quadratic sanity check; raw maximum risk is not smooth.
    smooth_x, c = (F(7, 10), F(3, 10)), (F(1, 2), F(1, 2))
    true_g, approx_g, smooth_eta, L = sub(smooth_x, c), (F(3, 20), -F(3, 20)), F(1, 2), F(1)
    smooth_next = simplex_projection(tuple(v - smooth_eta * g for v, g in zip(smooth_x, approx_g)))
    d, error = sub(smooth_next, smooth_x), sub(true_g, approx_g)
    before, after = norm2(sub(smooth_x, c)) / 2, norm2(sub(smooth_next, c)) / 2
    check("smooth/descent_lemma_equality", after == before + dot(true_g, d) + L * norm2(d) / 2)
    check("smooth/projection_variational_inequality", dot(approx_g, d) <= -norm2(d) / smooth_eta)
    check("smooth/error_small_enough_for_descent", norm2(error) < (1 / smooth_eta - L / 2)**2 * norm2(d))
    check("smooth/actual_descent", after < before)

    result = {
        "status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(Path(__file__).resolve()),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "arithmetic": "All mathematical checks use exact fractions.Fraction; decimals are display only.",
        "scope": "Fixed analytic counterexamples and classical inequalities. No RL, new algorithm, searched grid, or novelty claim.",
        "conventions": {"loss": "L(x,q)=x^T A q, x and q probability simplexes",
                        "risk": "R(x)=max_j (A^T x)_j",
                        "oracle_gap": "epsilon=R(x)-L(x,q)",
                        "update": "x_plus=EuclideanProjection_simplex(x-eta*A*q)",
                        "counterfactual": "Hold initial x, matrix, projection, and step eta fixed; change only q."},
        "examples": {"controlled_inexact_harm_without_switching": controlled,
                     "exact_BR_overshoot_and_gap_nonmonotonicity": overshoot,
                     "exact_BR_tie_subgradient_choice": tie,
                     "vanishing_value_gap_nonvanishing_gradient_error": small_gap},
        "standard_results_not_novel": {
            "epsilon_subgradient": {
                "inequality": "R(z)>=R(x)+(Aq)^T(z-x)-epsilon for every z.",
                "proof": "R(z)>=z^T A q=x^T A q+(Aq)^T(z-x)=R(x)-epsilon+(Aq)^T(z-x).",
                "finite_checks_over_entire_2D_simplex": epsilon_checks},
            "projected_distance_recursion": "||x_next-xstar||^2<=||x-xstar||^2-2eta(R(x)-Rstar)+2eta*epsilon+eta^2||Aq||^2",
            "averaged_bound": {
                "inequality": "R(sum eta_t*x_t/sum eta_t)-Rstar <= [||x0-xstar||^2+sum eta_t^2||Aq_t||^2]/[2sum eta_t]+sum eta_t*epsilon_t/sum eta_t",
                "assumptions": "Convex simplex, linear payoff, exact Euclidean projection, feasible q_t, positive eta_t, and exact gaps only for analysis/evaluation.",
                "caveat": "Averaged-iterate objective guarantee is not one-step monotonic risk descent and does not certify unknown neural attacker gaps.",
                "fixed_three_step_records": trajectory_records, "bound": bound,
                "averaged_iterate_gap": average_gap, "weighted_value_gap": weighted_risk_gap / eta_sum},
            "margin_descent": {
                "assumptions": "Unique maximizing column jstar, margin Delta>0 to all other columns; update stays inside simplex and preserves this active column.",
                "inactive_mass": "sum_{j!=jstar}q_j <= epsilon/Delta",
                "gradient_error": "||P_T(Aq-a_jstar)|| <= D*epsilon/Delta, D=max_j||P_T(a_j-a_jstar)||",
                "risk_change": "If d=-eta*P_T(Aq) stays feasible and preserves jstar, R(x+d)-R(x)=-eta*<P_T a_jstar,P_T Aq>; positive alignment suffices for descent.",
                "sufficient_alignment": "D*epsilon/Delta < ||P_T a_jstar|| ensures positive alignment if exact tangent gradient is nonzero.",
                "active_region_condition": "For each j, Delta_j-eta*<P_T Aq,a_jstar-a_j> > 0, plus x-eta*P_T Aq>=0.",
                "caveat": "Delta can vanish near ties; raw loss gap alone gives no uniform gradient accuracy or finite-step descent.",
                "exact_example": {"x": margin_x, "q": margin_q, "eta": eta, "margin": margin,
                                  "epsilon": eps, "inactive_mass": inactive_mass,
                                  "gradient_error_squared": gradient_error_squared,
                                  "gradient_error_bound_squared": bound_error_squared,
                                  "active_region_eta_upper_strict": critical_eta,
                                  "alignment": alignment, "risk_change": risk(A, x_next) - risk(A, margin_x)}},
            "smoothness_alternative": {
                "condition": "For a DIFFERENT L-smooth objective f and projected update d, f(x+d)-f(x)<=-(1/eta-L/2)||d||^2+||gradient_f-g||*||d||.",
                "descent": "eta<2/L and ||gradient_f-g||<(1/eta-L/2)||d|| with d!=0 suffice.",
                "caveat": "The unregularized maximum of affine columns generally is not smooth; this alternative is not a theorem about the raw matrix-game risk.",
                "quadratic_example": {"x": smooth_x, "c": c, "g": approx_g, "eta": smooth_eta,
                                      "risk_before": before, "risk_after": after, "error_squared": norm2(error)}}},
        "interpretation_limits": [
            "Counterexamples demonstrate possible causal harm from an inexact attack under a fixed update, not its frequency in the UAV experiments.",
            "Near-tie small gap fails to control gradient error; it DOES still give the standard epsilon-subgradient/averaged-value bound.",
            "Even a zero-gap exact attacker need not produce one-step risk descent. Max switching, tie selection, and step size must be distinguished from attacker inexactness.",
            "Exact BR counterfactual here is an evaluation diagnostic; feeding it into a practical method would use unavailable oracle information unless explicitly declared.",
            "No observed attack maximum or neural critic residual is promoted to an upper bound on the unknown true attack optimization gap.",
            "The bare bilinear game belongs to classical convex-concave optimization; these examples and bounds are not a research contribution."],
        "primary_references": [{
            "title": "Dimitri P. Bertsekas, Convex Optimization Algorithms, Chapter 6, Sections 6.3 and 6.3.2",
            "url": "https://www.mit.edu/~dimitrib/Chapter_6_Web_Posted.pdf",
            "relevance": "Classical projected subgradients, epsilon-subgradients, and the distinction between objective descent and distance/averaged guarantees."}],
        "checks": CHECKS, "checks_total": len(CHECKS),
        "checks_passed": sum(v["passed"] for v in CHECKS),
    }
    output = Path(__file__).with_name("theory_checks_results.json")
    output.write_text(json.dumps(serialize(result), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"status": result["status"], "checks": len(CHECKS),
                      "output": str(output), "source_sha256": result["source_sha256"]}, ensure_ascii=True))


def serialize(value):
    if isinstance(value, F):
        return {"exact": str(value), "decimal": float(value)}
    if isinstance(value, dict):
        return {str(k): serialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize(v) for v in value]
    return value


if __name__ == "__main__":
    main()
