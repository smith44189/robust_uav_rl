"""Independent deterministic verification of eta_minimax_lower_bound.md.

No producer imports, transition samples, or policy training. Decimal bisection
only instantiates the analytically proved inverse roots; grids are sanity
checks, not substitutes for the proof. Writes only the adjacent owned JSON.
"""
from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "research_reset_2026-10-13"
PROTECTED_NAMES = [
    "theory_safe_regret.py", "theory_safe_regret.md", "theory_safe_regret.json",
    "learning_diagnostic_theory.md", "learning_diagnostic_theory.json",
    "boundary_learnability_theory.md", "boundary_learnability_theory.json",
    "eta_safe_learning_upper_bound.md", "eta_safe_learning_upper_bound.json",
]
GAMMA = .8
ELL = math.sqrt(3 / 8)
HIGH = .9
CHECKS = 0
MAX_ERROR = 0.0
GROUPS: dict[str, int] = {}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    GROUPS[label] = GROUPS.get(label, 0) + 1
    if not bool(ok):
        raise AssertionError((CHECKS, label))


def close(a, b, label: str, tolerance: float = 2e-12) -> None:
    global MAX_ERROR
    error = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    MAX_ERROR = max(MAX_ERROR, error)
    check(error <= tolerance, label)


def coords(p: float, u: float = 1.) -> tuple[float, float]:
    # Direct occupancy/raw-proxy calculation, independent of closed x,y.
    q = np.array([1 - GAMMA, GAMMA * p / 2, GAMMA * p / 2, GAMMA * (1 - p)])
    mu = np.array([1 - GAMMA, GAMMA * p * (1 - u) / 2,
                   GAMMA * p * (1 + u) / 2, GAMMA * (1 - p)])
    raw = np.array([0., -1., 1., 1.])
    centered = raw - q @ raw
    w = centered / math.sqrt(q @ centered**2)
    z = (mu - q) / np.sqrt(q)
    v = np.sqrt(q) * w
    x = float(mu @ w)
    # Orthogonal residual avoids subtractive cancellation at u=0.
    y = float(np.linalg.norm(z - x * v))
    return x, y


def utility(p: float, u: float, r: float) -> float:
    x, y = coords(p, u)
    return r * x - math.sqrt(1 - r * r) * y


def interval_pair_max(A: float, B: float) -> float:
    candidates = [A * r + B * math.sqrt(1 - r * r) for r in [ELL, HIGH]]
    if A > 0 and B > 0:
        stationary = A / math.hypot(A, B)
        if ELL < stationary < HIGH:
            candidates.append(A * stationary + B * math.sqrt(1 - stationary**2))
    return max(candidates)


def exact_continuum_regret(p: float, u: float) -> float:
    x, y = coords(p, u)
    # Full policy comparator: each side of u=0 is affine, so its vertices
    # -1,0,1 suffice for maximizing F_r at any r.
    return max(interval_pair_max(coords(p, v)[0] - x, y - coords(p, v)[1])
               for v in [-1., 0., 1.])


def dec_coefficients(p: Decimal) -> tuple[Decimal, Decimal]:
    g = Decimal(4) / 5
    D = 1 - g * (1 - p)**2
    x = g.sqrt() * p / D.sqrt()
    y = (g * p - x * x).sqrt()
    ell = (Decimal(3) / 8).sqrt()
    a = ell * x - (Decimal(5) / 8).sqrt() * y
    b = Decimal(".9") * x - Decimal(".19").sqrt() * y
    return a, b


def inverse_d(target: Decimal) -> Decimal:
    lo, hi = Decimal(".45"), Decimal(".5")
    for _ in range(230):
        mid = (lo + hi) / 2
        if -dec_coefficients(mid)[0] > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def binary_kl(p: Decimal, q: Decimal) -> Decimal:
    return p * (p / q).ln() + (1 - p) * ((1 - p) / (1 - q)).ln()


def main() -> None:
    protected_before = {name: sha(OLD / name) for name in PROTECTED_NAMES}
    protected_before["current_proof"] = sha(ROOT / "eta_minimax_lower_bound.md")
    F = Fraction
    exact_checks = {
        "global_xprime_square_lower": F(650**2, 89**2 * 109) > F(4, 9),
        "global_y_square_lower": F(312, 2725) > F(1, 9),
        "local_xprime_upper": F(4, 5) * F(3, 5)**2 / F(379, 500)**3 < F(9, 10)**2,
        "local_y_lower": F(63, 500) > F(7, 20)**2,
        "local_y_upper": F(63, 400) < F(2, 5)**2,
        "ell_lower": F(3, 8) > F(3, 5)**2,
        "ell_upper": F(3, 8) < F(5, 8)**2,
        "sqrt_one_minus_ell_upper": F(5, 8) < F(4, 5)**2,
        "local_a_prime_lower": F(3, 5) * F(7, 10) - F(4, 5) * F(17, 70) > F(1, 5),
        "local_a_prime_upper": F(5, 8) * F(9, 10) + F(4, 5) * F(17, 70) < 1,
        "b_lower": F(9, 10) * F(9, 20) - F(1, 2) * F(2, 5) > F(1, 5),
        "b_upper": F(9, 10) * F(1, 2) < F(1, 2),
        "active_cap": F(1, 5) / (F(1, 5) + F(1, 100)) > F(3, 4),
        "negative_policy_exclusion": F(1, 40) < F(1, 5) * F(1, 2),
        "bernoulli_variance_floor": F(9, 20) * F(11, 20) > F(1, 5),
        "global_monotonicity_lower": F(2, 3) * F(3, 5) - F(2, 5) * F(4, 5) > 0,
        "bounded_reward_rate_constant": F(200000) / F(1, 5)**4 == 125000000,
    }
    for label, valid in exact_checks.items():
        check(valid, "fraction_" + label)

    for p in np.linspace(.4, .6, 101):
        D = 1 - GAMMA * (1 - p)**2
        x = math.sqrt(GAMMA) * p / math.sqrt(D)
        y = math.sqrt(GAMMA * p - x * x)
        xp = math.sqrt(GAMMA) * (1 - GAMMA * (1 - p)) / D**1.5
        yp = (GAMMA - 2 * x * xp) / (2 * y)
        close(coords(p), [x, y], "closed_coordinates_vs_occupancy")
        check(xp >= 2 / 3 and y >= 1 / 3 and yp <= 2 / 5,
              "global_analytic_bounds_sanity")
        for r in [ELL, HIGH]:
            check(r * xp - math.sqrt(1 - r * r) * yp > 0,
                  "global_coefficient_monotonicity")
        if .45 <= p <= .5:
            a_prime = ELL * xp - math.sqrt(1 - ELL**2) * yp
            check(.2 <= a_prime <= 1., "local_derivative_bounds_sanity")
            check(.2 <= utility(p, 1., HIGH) <= .5,
                  "local_high_coefficient_bounds_sanity")

    pairs = []
    with localcontext() as ctx:
        ctx.prec = 80
        for eta_text in [".005", ".0025", ".001", ".0001", ".00001", ".000001"]:
            for eps_text in [".025", ".0125", ".005", ".001", ".0001"]:
                eta, eps = Decimal(eta_text), Decimal(eps_text)
                c1, c2 = Decimal(".5"), Decimal(".5") + 10 * eps
                p1, p2 = inverse_d(eta / c1), inverse_d(eta / c2)
                a1, b1 = dec_coefficients(p1)
                a2, b2 = dec_coefficients(p2)
                check(abs(-a1 - eta / c1) < Decimal("1e-65"), "decimal_first_inverse_root")
                check(abs(-a2 - eta / c2) < Decimal("1e-65"), "decimal_second_inverse_root")
                check(Decimal(".45") <= p1 < p2 < Decimal(".5"), "hard_pair_location")
                dp = p2 - p1
                check(Decimal(80) / 3 * eta * eps <= dp <= 200 * eta * eps,
                      "inverse_root_separation_bounds")
                g1lo, g2lo = c1 - eps / b1, c2 - eps / b2
                check(0 < g1lo < c1 < g2lo < c2 <= Decimal(".75"),
                      "acceptable_policy_sets_disjoint")
                check(g2lo >= Decimal(".5") + 5 * eps, "explicit_answer_gap")
                for cap, a, bb in [(c1, a1, b1), (c2, a2, b2)]:
                    check(cap < bb / (bb - a), "strictly_active_eta_constraint")
                    check(abs(a * cap + eta) < Decimal("1e-65"), "cap_exact_eta_safety")
                    check(eps < bb * cap, "nonpositive_output_cannot_succeed")
                k12, k21 = binary_kl(p1, p2), binary_kl(p2, p1)
                bound_kl = Decimal(200000) * eta**2 * eps**2
                check(0 < k12 <= 5 * dp**2 <= bound_kl, "forward_kl_bound")
                check(0 < k21 <= 5 * dp**2 <= bound_kl, "reverse_kl_bound")
                sample_bounds = {}
                for delta_text in [".01", ".05", ".2", ".25", ".49"]:
                    delta = Decimal(delta_text)
                    test_kl = binary_kl(1 - delta, delta)
                    check(test_kl > 0, "test_kl_positive")
                    if delta <= Decimal(".25"):
                        check(test_kl >= (1 / delta).ln() / 4, "explicit_log_delta_lower")
                    check(test_kl / k12 >= test_kl / bound_kl,
                          "sample_lower_bound_relaxation")
                    sample_bounds[delta_text] = {
                        "closed_lower": float(test_kl / bound_kl),
                        "pair_exact_kl_lower_p1": float(test_kl / k12),
                        "pair_exact_kl_lower_p2": float(test_kl / k21),
                    }
                # An independent full-occupancy continuum check of the answer
                # set characterization. Avoid floating classification exactly
                # on either boundary; Decimal checks above cover those edges.
                for pp, cap, bb in [(p1, c1, b1), (p2, c2, b2)]:
                    pf, cf, bf = float(pp), float(cap), float(bb)
                    eta_f, eps_f = float(eta), float(eps)
                    opt_regret = bf * (1 - cf)
                    for u in np.linspace(-1., 1., 81):
                        F_low = utility(pf, float(u), ELL)
                        reg = exact_continuum_regret(pf, float(u))
                        if abs(F_low + eta_f) > 2e-12 and abs(reg - opt_regret - eps_f) > 2e-12:
                            success = F_low >= -eta_f and reg <= opt_regret + eps_f
                            in_interval = cf - eps_f / bf <= u <= cf
                            check(success == in_interval, "full_continuum_success_interval")
                    close(exact_continuum_regret(pf, cf), opt_regret,
                          "cap_full_continuum_optimum")
                pairs.append({
                    "eta": eta_text, "epsilon": eps_text,
                    "p1_decimal": str(p1), "p2_decimal": str(p2),
                    "p_separation": float(dp), "p_separation_over_eta_epsilon": float(dp / (eta * eps)),
                    "cap1": float(c1), "cap2": float(c2),
                    "acceptable1": [float(g1lo), float(c1)],
                    "acceptable2": [float(g2lo), float(c2)],
                    "kl_p1_p2": str(k12), "kl_p2_p1": str(k21),
                    "sample_lower_bounds": sample_bounds,
                })

    interval_checks = []
    for plo, phi in [(.4, .45), (.45, .49), (.49, .5), (.49, .51), (.5, .55), (.4, .6)]:
        dlo = max(0., -utility(plo, 1., ELL))
        bhi = utility(phi, 1., HIGH)
        for eta in [.0001, .001, .01, .1]:
            ustar = 1. if dlo == 0 else min(bhi / (bhi + dlo), eta / dlo)
            reference = linprog([0, 1], A_ub=[[dlo, -1], [-bhi, -1], [dlo, 0]],
                                b_ub=[0, -bhi, eta], bounds=[(0, 1), (None, None)],
                                method="highs")
            check(reference.success, "interval_optimizer_independent_lp_success")
            close(max(dlo * ustar, bhi * (1 - ustar)), reference.fun,
                  "interval_optimizer_vs_lp")
            for p in np.linspace(plo, phi, 17):
                check(utility(p, ustar, ELL) >= -eta - 2e-12,
                      "interval_optimizer_safety_sanity")
            interval_checks.append({"interval": [plo, phi], "eta": eta,
                                    "u": ustar, "global_objective": reference.fun})
        for u in [0., .2, .5, .75, 1.]:
            bound = max(dlo * u, bhi * (1 - u))
            values = [exact_continuum_regret(p, u) for p in np.linspace(plo, phi, 17)]
            close(max(values), bound, "model_interval_endpoint_identity_sanity")

    protected_after = {name: sha(OLD / name) for name in PROTECTED_NAMES}
    protected_after["current_proof"] = sha(ROOT / "eta_minimax_lower_bound.md")
    for name in protected_before:
        check(protected_before[name] == protected_after[name], "protected_hash_unchanged")
    result = {
        "status": "passed", "date": "2026-10-13", "checks": CHECKS,
        "checks_by_group": GROUPS, "max_float_identity_error": MAX_ERROR,
        "decimal_precision": 80, "root_bisection_steps": 230,
        "environment_transition_samples": 0, "policy_training_updates": 0,
        "verification_scope": "Deterministic algebraic checks only; proof in adjacent Markdown, not inference from numerical grids.",
        "theorem": {
            "eta_range": "0 < eta <= 1/200", "epsilon_range": "0 < epsilon <= 1/40",
            "delta_range": "0 < joint_delta < 1/2",
            "normalized_lower_bound": "E[N_root] >= kl(1-delta,delta)/(200000 eta^2 epsilon^2)",
            "quantifier": "For every uniformly correct algorithm, each of two constructed models p_i(eta,epsilon) satisfies the bound; not a pointwise assertion at fixed p or p0.",
            "benchmark": "Optimal eta-safe full-policy robust-value regret, not exact-safe optimum or same-hidden-reward regret.",
            "separate_errors": "replace joint_delta by delta_safety+delta_performance, requiring sum<1/2",
            "bounded_reward_lower_bound": "E[N_root] >= kl(1-delta,delta)/(125000000 eta_real^2 epsilon_real^2)",
            "bounded_ranges": "eta_real<=1/1000, epsilon_real<=1/200; R_real=.5+.2 Z in [0,1]",
            "upper_matching": "Previous fixed-N upper bound has matching eta,epsilon,log(1/delta) exponents for this family; constants not sharp.",
            "prior_scope": "The inverse-square Slater-margin and accuracy product exponent and policy-mixture sensitivity mechanism are already in Vaswani-Yang-Szepesvari 2206.06270; this proof is a direct correlated-proxy-family realization, not a new exponent.",
            "information_access": "Unknown scalar p; adaptive generative rows allowed; only root informative; no exact reference occupancy q oracle or true reward oracle.",
        },
        "rational_inequality_checks": exact_checks,
        "hard_pairs": pairs, "interval_optimizer_checks": interval_checks,
        "protected_inputs_sha256": protected_before,
        "protected_inputs_unchanged": protected_before == protected_after,
        "source_sha256": sha(Path(__file__)),
        "proof_sha256": sha(ROOT / "eta_minimax_lower_bound.md"),
        "primary_sources": [
            "https://arxiv.org/html/2206.06270",
            "https://www.jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf",
        ],
    }
    (ROOT / "eta_minimax_lower_bound.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "checks": CHECKS,
                      "max_float_identity_error": MAX_ERROR,
                      "hard_pairs": len(pairs), "transition_samples": 0}))


if __name__ == "__main__":
    main()
