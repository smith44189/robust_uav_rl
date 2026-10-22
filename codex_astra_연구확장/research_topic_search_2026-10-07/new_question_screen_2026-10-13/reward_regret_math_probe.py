"""Independent geometry audit: deterministic numeric inputs, no RL samples."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np


def curve_max(a, b, low, high):
    points = [low, high]
    if a > 0 and b > 0:
        stationary = a/math.hypot(a, b)
        if low <= stationary <= high:
            points.append(stationary)
    return max(a*r+b*math.sqrt(max(0., 1-r*r)) for r in points)


def main():
    checks = 0
    max_violation = 0.
    max_norm_error = 0.
    def leq(a, b, tol=1e-10):
        nonlocal checks, max_violation
        checks += 1
        max_violation = max(max_violation, float(a-b), 0.)
        assert a <= b+tol, (a, b)

    intervals = [(0., 1.), (.1, .9), (0., .7), (.3, 1.), (.2, .4)]
    max_ratio = 0.
    cases = 0
    for seed in range(1, 101):
        # Fixed arithmetic point clouds, deliberately containing dominated points.
        i = np.arange(1, 9)
        x = np.sin(i*seed*.713)+.3*np.cos(i*.317)
        y = 1.+np.cos(i*seed*.419)
        for low, high in intervals:
            dphi = math.acos(low)-math.acos(high)
            kappa = 1/math.cos(dphi/2)
            endpoint = []
            continuum = []
            for j in range(len(x)):
                a, b = x-x[j], y[j]-y
                e = max(float(np.max(a*r+b*math.sqrt(1-r*r))) for r in [low, high])
                c = max(curve_max(aa, bb, low, high) for aa, bb in zip(a, b))
                endpoint.append(e);continuum.append(c)
                # Check independent dense sampling never exceeds analytic maximum.
                rr = np.linspace(low, high, 101)
                sampled = np.max(a[:, None]*rr+b[:, None]*np.sqrt(1-rr*rr))
                leq(float(sampled), c)
                if not np.any((a > 1e-12) & (b > 1e-12)):
                    leq(c, e)
                    leq(e, c)
            tstar = min(endpoint)
            leq(min(continuum), tstar);leq(tstar, min(continuum))
            for e, c in zip(endpoint, continuum):
                leq(c-tstar, kappa*(e-tstar))
                if e-tstar > 1e-10:
                    max_ratio = max(max_ratio, (c-tstar)/(e-tstar))
            cases += 1

    # Eq9 norm representation for full-support reference and normalized proxy.
    q = np.array([.1, .2, .15, .25, .3])
    raw = np.array([-2., -1., 0., 1., 2.])
    proxy = raw-q@raw;proxy /= math.sqrt(q@(proxy*proxy))
    for n in range(1, 101):
        mu = .2+.1*np.sin(np.arange(5)*n*.517)
        mu /= mu.sum()
        density = mu/q
        xx = mu@proxy
        residual = np.sqrt(q)*(density-1-xx*proxy)
        yy = np.linalg.norm(residual)
        difference = q@((density-1)**2)-xx*xx
        err = abs(yy*yy-difference)
        max_norm_error = max(max_norm_error, err)
        leq(err, 1e-12)

    # Universal endpoint identity is false away from weak Pareto efficiency.
    # Candidate (x,y)=(0,1), alternative=(1,0).
    nonpareto_endpoint = 1.
    nonpareto_full = curve_max(1., 1., 0., 1.)
    leq(math.sqrt(2.), nonpareto_full);leq(nonpareto_full, math.sqrt(2.))
    assert nonpareto_full > nonpareto_endpoint
    checks += 1

    # Same-reward regret has a residual-difference NORM, not difference of norms.
    # Efficient tradeoff points (0,0) and (1,1) give A=1,C=1 for same-reward regret.
    # Both are Pareto efficient for x high/y low, yet r+sqrt(1-r^2) peaks inside.
    same_reward_endpoint = max(.2+math.sqrt(.96), .9+math.sqrt(.19))
    same_reward_full = curve_max(1., 1., .2, .9)
    assert same_reward_full > same_reward_endpoint
    checks += 1

    source = Path(__file__).resolve()
    result = {
        "date": "2026-10-13", "status": "passed", "checks": checks,
        "finite_policy_pointcloud_interval_cases": cases,
        "max_inequality_violation_before_tolerance": max_violation,
        "max_norm_identity_error": max_norm_error,
        "largest_observed_continuum_gap_over_endpoint_gap": max_ratio,
        "nonpareto_counterexample": {"endpoint_regret": nonpareto_endpoint,
                                      "continuum_regret": nonpareto_full},
        "different_same_reward_regret_counterexample": {"endpoint": same_reward_endpoint,
                                                        "continuum": same_reward_full},
        "interpretation": "Numeric checks support the separate proof; they do not establish novelty, a sharp approximation factor, or neural-policy global optimization.",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "random_draws": 0, "policy_responses": 0, "training_updates": 0,
    }
    destination = source.with_name("reward_regret_math_probe_results.json")
    if destination.exists():
        raise FileExistsError("Preserve previous results")
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
