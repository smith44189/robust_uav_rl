"""Finite-sample validation layer for the existing three-state family.

This does not introduce a new policy optimizer. The continuous rule is the
existing interval-minimax rule, now with a CP confidence set and a certificate
against the full eta-safe optimum. Default units are standardized rewards.
Only observed root counts, public constants and candidate action balances enter
inference. There is no true-p or true-q input.
"""
from __future__ import annotations

import numbers
import numpy as np
from scipy.stats import beta


GAMMA = .8
LOW = np.sqrt(3 / 8)
HIGH = .9
P_MIN = .4
P_MAX = .6
OUTWARD_NUMERICAL_GUARD = 1e-12


def _validate(eta, delta, reward_scale, epsilon=None):
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("eta must be finite and nonnegative")
    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("delta must lie in (0,1)")
    if not np.isfinite(reward_scale) or reward_scale <= 0:
        raise ValueError("reward_scale must be finite and positive")
    if epsilon is not None and (not np.isfinite(epsilon) or epsilon < 0):
        raise ValueError("epsilon must be finite and nonnegative")


def coefficients(p, reward_scale=1.):
    p = np.asarray(p, dtype=float)
    if np.any(~np.isfinite(p)) or np.any((p < P_MIN) | (p > P_MAX)):
        raise ValueError("this certificate is restricted to p in [.4,.6]")
    dnorm = 1 - GAMMA * (1 - p) ** 2
    x = np.sqrt(GAMMA) * p / np.sqrt(dnorm)
    y = np.sqrt(np.maximum(0., GAMMA * p - x * x))
    a = reward_scale * (LOW * x - np.sqrt(1 - LOW * LOW) * y)
    b = reward_scale * (HIGH * x - np.sqrt(1 - HIGH * HIGH) * y)
    return a, b


def clopper_pearson_interval(successes, n, delta=.05):
    if (not isinstance(n, numbers.Integral) or isinstance(n, bool) or n <= 0
            or not isinstance(successes, numbers.Integral) or isinstance(successes, bool)
            or not 0 <= successes <= n):
        raise ValueError("integer n>0 and 0<=successes<=n are required")
    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("delta must lie in (0,1)")
    low = 0. if successes == 0 else float(beta.ppf(delta / 2, successes, n - successes + 1))
    high = 1. if successes == n else float(beta.ppf(1 - delta / 2, successes + 1, n - successes))
    # The mathematical interval is exact in the frequentist, non-asymptotic
    # sense. scipy inversion is floating-point, not formal interval arithmetic.
    low = max(0., float(np.nextafter(low - OUTWARD_NUMERICAL_GUARD, -np.inf)))
    high = min(1., float(np.nextafter(high + OUTWARD_NUMERICAL_GUARD, np.inf)))
    clipped = [max(P_MIN, low), min(P_MAX, high)]
    return {"unrestricted_interval": [low, high], "p_interval": clipped,
            "empty": bool(clipped[0] > clipped[1]), "delta": float(delta),
            "successes": int(successes), "n": int(n),
            "method": "Clopper-Pearson equal-tail binomial interval",
            "numerical_outward_guard": OUTWARD_NUMERICAL_GUARD}


def optimal_value_from_coefficients(d, b, eta):
    """Exact eta-safe full-regret optimum G(d,b); d>=0,b>0."""
    if d < 0 or b <= 0 or eta < 0:
        raise ValueError("expected d>=0,b>0,eta>=0")
    if d == 0:
        return 0.
    return float(max(d * b / (d + b), b * max(1 - eta / d, 0.)))


def interval_summary(low, high, eta, reward_scale=1.):
    if not P_MIN <= low <= high <= P_MAX:
        raise ValueError("a nonempty subinterval of [.4,.6] is required")
    a, b = coefficients(np.asarray([low, high]), reward_scale)
    d_hi = max(0., -float(a[0]))
    d_lo = max(0., -float(a[1]))
    benchmark_lower = optimal_value_from_coefficients(d_lo, float(b[0]), eta)
    cap = 1. if d_hi == 0 else min(1., eta / d_hi)
    breakpoint = 1. if d_hi == 0 else float(b[1] / (b[1] + d_hi))
    return {"p_interval": [float(low), float(high)],
            "a_low": float(a[0]), "a_high": float(a[1]),
            "d_low": d_lo, "d_high": d_hi,
            "b_low": float(b[0]), "b_high": float(b[1]),
            "eta_safe_full_regret_optimum_lower": benchmark_lower,
            "robust_safety_cap": cap,
            "robust_regret_breakpoint": breakpoint}


def candidate_bounds(u, summary, eta, epsilon=None):
    if not np.isfinite(u) or not 0 <= u <= 1:
        raise ValueError("u must lie in [0,1]; negative u is dominated by reference")
    safety_lower = float(u * summary["a_low"])
    regret_upper = float(max(summary["d_high"] * u, summary["b_high"] * (1 - u)))
    gap_upper = max(0., regret_upper - summary["eta_safe_full_regret_optimum_lower"])
    safe = bool(safety_lower >= -eta)
    return {"u": float(u), "worst_improvement_lower": safety_lower,
            "full_regret_upper": regret_upper,
            "eta_safe_full_optimum_lower": summary["eta_safe_full_regret_optimum_lower"],
            "regret_excess_upper": gap_upper,
            "safety_certified": safe,
            "joint_epsilon_certified": bool(safe and epsilon is not None and gap_upper <= epsilon)}


def _base(successes, n, eta, delta, reward_scale, epsilon):
    _validate(eta, delta, reward_scale, epsilon)
    interval = clopper_pearson_interval(successes, n, delta)
    result = {"confidence": interval, "eta": float(eta), "delta": float(delta),
              "epsilon": None if epsilon is None else float(epsilon),
              "reward_scale": float(reward_scale),
              "statistical_scope": "fixed-n uniform model confidence; selection after observing this confidence set is allowed",
              "uses_true_p_or_q": False,
              "optimizer_novelty_claim": False}
    if interval["empty"]:
        result.update(status="empty_model_confidence_set", selected={
            "u": 0., "selection_role": "structurally_safe_reference_fallback",
            "safety_certified": True, "joint_epsilon_certified": False,
            "regret_excess_upper": None}, candidates=[])
        return result, None
    summary = interval_summary(*interval["p_interval"], eta, reward_scale)
    result["interval_summary"] = summary
    return result, summary


def certify_bank(successes, n, candidates_u, eta=.003, delta=.05,
                 epsilon=None, reward_scale=1.):
    bank = np.asarray(candidates_u, dtype=float)
    if bank.ndim != 1 or not 1 <= len(bank) <= 8 or np.any(~np.isfinite(bank)) or np.any((bank < 0) | (bank > 1)):
        raise ValueError("provide between 1 and 8 candidate u values in [0,1]")
    result, summary = _base(successes, n, eta, delta, reward_scale, epsilon)
    result["mode"] = "fixed_candidate_bank_validation"
    if summary is None:
        return result
    rows = [{**candidate_bounds(float(u), summary, eta, epsilon), "candidate_index": int(i)}
            for i, u in enumerate(bank)]
    feasible = [row for row in rows if row["safety_certified"]]
    if feasible:
        selected = dict(min(feasible, key=lambda row: (row["full_regret_upper"], row["candidate_index"])))
        selected["selection_role"] = "minimum_regret_upper_among_certified_bank"
    else:
        selected = candidate_bounds(0., summary, eta, epsilon)
        selected.update(candidate_index=None, selection_role="structurally_safe_reference_fallback")
    result.update(status="joint_certificate" if selected["joint_epsilon_certified"] else "safety_only",
                  selected=selected, candidates=rows)
    return result


def certify_continuous(successes, n, eta=.003, delta=.05,
                       epsilon=None, reward_scale=1.):
    result, summary = _base(successes, n, eta, delta, reward_scale, epsilon)
    result["mode"] = "existing_interval_minimax_with_validation_certificate"
    if summary is None:
        return result
    u = min(summary["robust_safety_cap"], summary["robust_regret_breakpoint"])
    if u > 0:
        u = max(0., float(np.nextafter(u - 1e-12, -np.inf)))
    selected = candidate_bounds(u, summary, eta, epsilon)
    selected["selection_role"] = "existing_continuous_interval_minimax_rule"
    result.update(status="joint_certificate" if selected["joint_epsilon_certified"] else "safety_only",
                  selected=selected)
    return result
