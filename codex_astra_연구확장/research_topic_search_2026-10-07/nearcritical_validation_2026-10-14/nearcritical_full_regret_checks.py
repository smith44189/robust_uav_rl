"""Independent deterministic checks; no producer imports or environment samples.

Finite common-policy menus check analytic comparator inequalities, not a global
occupancy optimizer. The continuum statements are proved in the paired note.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import math
import time

import numpy as np


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "orientation_validation_2026-10-14"
COUNT = Counter()
MAX_ERROR = 0.
TOL = 2e-10


def check(name, predicate):
    values = np.asarray(predicate, dtype=bool)
    COUNT[name] += int(values.size)
    if not np.all(values):
        raise AssertionError((name, np.flatnonzero(~values).tolist()[:12]))


def close(name, actual, expected, tolerance=TOL):
    global MAX_ERROR
    err = np.abs(np.asarray(actual) - np.asarray(expected))
    MAX_ERROR = max(MAX_ERROR, float(np.max(err)))
    check(name, err <= tolerance)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def geometry(transition, raw, gamma=.8):
    n, states = transition.shape
    actions = n // states
    rho = np.full(states, 1 / states)
    indicator = np.repeat(np.eye(states), actions, axis=1)
    tref = transition.reshape(states, actions, states).mean(axis=1)
    dref = np.linalg.solve(np.eye(states) - gamma * tref.T, (1 - gamma) * rho)
    q = np.repeat(dref / actions, actions)
    flow = indicator - gamma * transition.T
    mat = flow * np.sqrt(q)[None, :]
    proj = np.eye(n) - mat.T @ np.linalg.solve(mat @ mat.T, mat)
    mean = q @ raw
    sigma = np.sqrt(q @ ((raw - mean) ** 2))
    v = np.sqrt(q) * (raw - mean) / sigma
    a = proj @ v
    c = np.linalg.norm(a)
    u = a / c
    s = np.sqrt(max(0., 1 - c * c))
    tau = float(np.min(np.sqrt(q[u < 0]) / (-u[u < 0])))
    nominal = q + np.sqrt(q) * tau * u
    check("ray_nominal_nonnegative", nominal >= -TOL)
    nominal = np.maximum(nominal, 0.)
    pi = nominal.reshape(states, actions)
    pi = pi / pi.sum(axis=1, keepdims=True)
    return dict(P=transition, q=q, flow=flow, A=mat, proj=proj, sigma=sigma,
                v=v, c=c, s=s, u=u, tau=tau, pi=pi, raw=raw, gamma=gamma)


def occupancies(model, policies):
    p = model["P"]
    n, states = p.shape
    actions = n // states
    rho = np.full(states, 1 / states)
    result = []
    for pi in policies:
        tpi = np.einsum("sa,saj->sj", pi, p.reshape(states, actions, states))
        d = np.linalg.solve(np.eye(states) - model["gamma"] * tpi.T,
                            (1 - model["gamma"]) * rho)
        mu = (d[:, None] * pi).ravel()
        result.append((mu - model["q"]) / np.sqrt(model["q"]))
        close("actual_flow", model["flow"] @ mu, (1 - model["gamma"]) * rho)
        close("actual_total_probability", mu.sum(), 1.)
        check("actual_nonnegative", mu >= -TOL)
    return np.asarray(result)


def coordinates(model, z):
    x = z @ model["v"]
    y = np.sqrt(np.maximum(0., np.sum(z * z, axis=-1) - x * x))
    return x, y


def utility(model, z, r):
    x, y = coordinates(model, z)
    return r * x - np.sqrt(1 - r * r) * y


def pairwise_regret(model, z, lower, upper):
    """Exact continuum supremum against the SAME finite common comparator menu."""
    x, y = coordinates(model, z)
    # Rows are decision policies, columns are comparators.
    a = x[None, :] - x[:, None]
    b = y[:, None] - y[None, :]
    low = a * lower + b * np.sqrt(1 - lower * lower)
    high = a * upper + b * np.sqrt(1 - upper * upper)
    value = np.maximum(low, high)
    denom = np.sqrt(a * a + b * b)
    peak = np.divide(a, denom, out=np.zeros_like(a), where=denom > 0)
    interior = (a > 0) & (b > 0) & (peak >= lower) & (peak <= upper)
    value = np.where(interior, np.maximum(value, denom), value)
    return value.max(axis=1), value


def algebra_checks():
    # These numerical derivative/endpoint checks are not the proof of the
    # continuum inequality; they guard orientation and comparator signs.
    cases = 0
    for a, b in product([-2., -.3, 0., .2, 1.7], repeat=2):
        for lo, hi in [(.1, .9), (.6, .95), (.8, 1.)]:
            endpoints = [a * lo + b * np.sqrt(1 - lo * lo),
                         a * hi + b * np.sqrt(1 - hi * hi)]
            if a > 0 and b > 0:
                peak = a / np.hypot(a, b)
                if lo <= peak <= hi:
                    endpoints.append(np.hypot(a, b))
            analytic = max(endpoints)
            grid = np.linspace(lo, hi, 2001)
            sampled = a * grid + b * np.sqrt(np.maximum(0., 1 - grid * grid))
            check("pairwise_analytic_dominates_grid", sampled <= analytic + TOL)
            cases += 1
    return {"analytic_pair_coefficient_cases": cases}


def varying_q_checks():
    # Randomness only specifies finite population model parameters; no
    # transition observations or trajectories are drawn.
    rng = np.random.default_rng(2026101403)
    ell, high, kappa0 = 1 / np.sqrt(2), .95, .1
    c_floor = np.sqrt(1 - (ell + kappa0) ** 2)
    reports = []
    for states in [2, 3, 5]:
        actions = 2
        n = states * actions
        base = .7 / states + .3 * rng.dirichlet(np.ones(states), size=n)
        target = .7 / states + .3 * rng.dirichlet(np.ones(states), size=n)
        raw0 = rng.normal(size=n)
        initial = geometry(base, raw0)
        centered = np.sqrt(initial["q"]) * (raw0 - initial["q"] @ raw0)
        tangent = initial["proj"] @ centered
        normal = centered - tangent
        check("proxy_basis_nondegenerate", np.linalg.norm(tangent) > .01 and np.linalg.norm(normal) > .01)
        tangent /= np.linalg.norm(tangent)
        normal /= np.linalg.norm(normal)
        raw = (tangent + normal) / np.sqrt(2 * initial["q"])
        base_g = geometry(base, raw)
        close("base_proxy_critical_calibration", base_g["s"], ell)
        base_policy_menu = []
        for ps in product([0., .5, 1.], repeat=states):
            base_policy_menu.append(np.column_stack([1 - np.asarray(ps), ps]))
        qvalues = []
        for shift in [-.08, -.025, .025, .08]:
            true_p = base + shift * (target - base)
            hat_p = base + (shift + .0125) * (target - base)
            true, hat = geometry(true_p, raw), geometry(hat_p, raw)
            qvalues.append(true["q"])
            kappa = abs(true["s"] - ell)
            check("true_nearcritical_range", kappa <= kappa0)
            check("true_high_above_critical", true["s"] < high)
            check("full_transition_support", (true_p > 0) & (hat_p > 0))
            check("genuine_reference_movement", np.max(np.abs(true["q"] - base_g["q"])) > 1e-7)
            policies = list(base_policy_menu) + [true["pi"], hat["pi"]]
            z = occupancies(true, policies)
            z0, zh = z[-2], z[-1]
            close("true_ray_deployment", z0, true["tau"] * true["u"])
            check("reference_in_menu", np.min(np.linalg.norm(z, axis=1)) < TOL)
            close("whitened_kernel", z @ true["A"].T, np.zeros((len(z), states)))
            x, y = coordinates(true, z)
            norm = np.linalg.norm(z, axis=1)
            zbound = np.sqrt(1 / np.min(true["q"]) - 1)
            check("simplex_whitened_radius", norm <= zbound + TOL)
            c_cal = min(c_floor, true["c"])
            bcal = zbound * kappa / c_cal
            low_i, low_j = utility(true, z, ell), utility(true, z, true["s"])
            check("utility_interval_shift", np.abs(low_i - low_j) <= bcal + TOL)
            ri, pairs_i = pairwise_regret(true, z, ell, high)
            rj, pairs_j = pairwise_regret(true, z, true["s"], high)
            check("regret_nonnegative_common_menu", (ri >= -TOL) & (rj >= -TOL))
            if true["s"] >= ell:
                check("interval_nested_positive", (ri - rj >= -TOL) & (ri - rj <= 2 * bcal + TOL))
            else:
                check("interval_nested_negative", (ri - rj <= TOL) & (ri - rj >= -2 * bcal - TOL))
            check("regret_shift_oscillation", np.max(ri - rj) - np.min(ri - rj) <= 2 * bcal + TOL)
            close("critical_maxray_endpoint_identity_finite_menu", rj[-2], np.max(utility(true, z, high)) - utility(true, z0, high))
            a_h = high * true["c"] - np.sqrt(1 - high * high) * true["s"]
            active = int(np.argmin(np.where(true["u"] < 0, np.sqrt(true["q"]) / np.maximum(-true["u"], 1e-300), np.inf)))
            g0 = np.sqrt(np.min(true["q"])) / zbound
            check("active_denominator_floor", -true["u"][active] >= g0 - TOL)
            ce = np.sqrt(2 * true["s"] * zbound / true["c"] + 1 / true["c"] ** 2)
            ccrit = a_h * ce / g0
            distance = float(np.linalg.norm(zh - z0))
            alpha = z @ true["u"]
            transverse = z - alpha[:, None] * true["u"]
            close("critical_loss_identity", low_j,
                  true["c"] * (true["s"] * alpha - np.sqrt(true["s"] ** 2 * alpha ** 2 + np.sum(transverse ** 2, axis=1))))
            deployment_error = float(np.linalg.norm(zh - hat["tau"] * true["u"]))
            alpha_lower = hat["tau"] - deployment_error
            check("deployed_positive_axis", alpha_lower > 0)
            critical_loss_bound = true["c"] * deployment_error ** 2 / (2 * true["s"] * alpha_lower)
            check("actual_deployed_quadratic_safety", -low_j[-1] <= critical_loss_bound + TOL)
            check("public_safety_plus_calibration", -low_i[-1] <= critical_loss_bound + bcal + TOL)
            eta_results = []
            for eta in [1e-5, 1e-3, .03]:
                eta_prime = eta + bcal
                check("relaxed_slack_in_range", eta_prime <= 1)
                # Whole-interval safety is also explicitly checked. For x<0,
                # F is convex in r and can attain a minimum in the interior;
                # such policies are dominated by the reference, so omit them
                # from the menu optimum without changing its attainable best.
                safe = (low_i >= -eta - TOL) & (x >= -TOL)
                check("public_safe_menu_nonempty", np.any(safe))
                check("safety_set_containment", low_j[safe] >= -eta_prime - TOL)
                check("eta_transverse_bound", np.linalg.norm(transverse[safe], axis=1) <= ce * np.sqrt(eta_prime) + TOL)
                check("eta_axis_facet_bound", alpha[safe] <= true["tau"] + np.linalg.norm(transverse[safe], axis=1) / g0 + TOL)
                public_opt = float(np.min(ri[safe]))
                public_gap = float(ri[-1] - public_opt)
                bound = distance + ccrit * np.sqrt(eta_prime) + 2 * bcal
                check("nearcritical_regret_bound_common_menu", public_gap <= bound + TOL)
                eta_results.append(dict(eta=eta, actual_common_menu_regret_excess=public_gap,
                                        proven_inequality_rhs_with_true_geometry=bound))
            reports.append(dict(states=states, actions=actions, shift=shift,
                                true_critical=true["s"], estimated_critical=hat["s"],
                                calibration_defect=kappa, calibration_uniform_bound=bcal,
                                reference_q=true["q"].tolist(), estimated_q=hat["q"].tolist(),
                                menu_size=len(z), actual_model_row_l1_error=float(np.max(np.sum(abs(true_p - hat_p), axis=1))),
                                actual_maxray_distance=distance,
                                actual_public_low_improvement=float(low_i[-1]),
                                actual_critical_low_improvement=float(low_j[-1]),
                                eta_cases=eta_results))
        check("varying_q_family_not_constant", np.max(np.ptp(np.asarray(qvalues), axis=0)) > 1e-6)
    return reports


def floor_counterexample():
    g = np.array([1, 1, -1, -1]) / 2
    b = np.array([1, -1, 1, -1]) / 2
    n = (-17 * g + 4 * b) / np.sqrt(305)
    m = (4 * g + 17 * b) / np.sqrt(305)
    proxy = 2 * (n + m) / np.sqrt(2)
    p0 = np.column_stack([1 - np.array([.2, .4, .6, .8]), [.2, .4, .6, .8]])
    indicator = np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]])
    e0 = indicator - .8 * p0.T
    ell = 1 / np.sqrt(2)
    report = []
    for eta in [None, 1e-6, 1e-4, .001]:
        phi = .01 if eta is None else np.arcsin(ell + 2 * eta) - np.pi / 4
        rot = np.eye(4) + (np.cos(phi) - 1) * (np.outer(n, n) + np.outer(m, m)) + np.sin(phi) * (np.outer(n, m) - np.outer(m, n))
        p = (indicator - e0 @ rot).T / .8
        true = geometry(p, proxy)
        z = occupancies(true, [true["pi"]])[0]
        check("normal_counterexample_valid_transitions", (p >= .1) & (p <= .9))
        close("normal_counterexample_common_q", true["q"], np.full(4, .25))
        close("normal_counterexample_c_formula", true["c"], (np.cos(phi) - np.sin(phi)) / np.sqrt(2))
        close("normal_counterexample_s_formula", true["s"], (np.cos(phi) + np.sin(phi)) / np.sqrt(2))
        close("normal_counterexample_axis_formula", true["u"], np.cos(phi) * m - np.sin(phi) * n)
        loss = -float(utility(true, z, ell))
        close("normal_counterexample_exact_maxray_loss", loss, true["tau"] * np.sin(phi))
        defect = true["s"] - ell
        lower = .5 * defect / np.sqrt(1 - ell * ell)
        check("normal_counterexample_safety_floor", loss >= lower - TOL)
        check("normal_counterexample_positive_floor", loss > 0)
        if eta is not None:
            close("kappa_two_eta", defect, 2 * eta)
            check("O_eta_without_constant_is_unsafe", loss > eta)
            check("O_eta_floor_above_sqrt2_eta", lower >= np.sqrt(2) * eta - TOL)
        report.append(dict(phi=float(phi), eta=eta, kappa=float(defect),
                           tau=true["tau"], actual_normalized_loss=loss,
                           analytic_loss_floor=float(lower),
                           loss_over_eta=None if eta is None else loss / eta,
                           exact_model_used=True, environment_samples=0))
    return report


def constants_and_scaling():
    cases = 0
    for rho in [0., .25, .5, .9]:
        for ccrit in [.5, 2., 10.]:
            for eps in [.01, .1]:
                eta = min(1 / (1 + rho), eps ** 2 / (16 * ccrit ** 2 * (1 + rho)),
                          np.inf if rho == 0 else eps / (8 * rho))
                b = rho * eta
                check("sample_condition_performance_arithmetic", ccrit * np.sqrt(eta + b) + 2 * b + eps / 2 <= eps + TOL)
                check("sample_condition_safety_arithmetic", (1 - rho) * eta + b <= eta + TOL)
                for scale in [.03, .2]:
                    eta_real, b_real = scale * eta, scale * b
                    close("bounded_unit_regret_scaling", scale * ccrit * np.sqrt(eta + b),
                          ccrit * np.sqrt(scale * (eta_real + b_real)))
                    close("bounded_unit_calibration_scaling", scale * 2 * b, 2 * b_real)
                cases += 1
    return {"sufficient_condition_scalar_cases": cases}


def main():
    start = time.perf_counter()
    protected = sorted(p for p in PRIOR.iterdir() if p.is_file() and p.suffix in {".md", ".json", ".py"})
    hashes = {str(p): digest(p) for p in protected}
    algebra = algebra_checks()
    models = varying_q_checks()
    counterexamples = floor_counterexample()
    scalar = constants_and_scaling()
    for p in protected:
        check("previous_artifacts_unchanged", digest(p) == hashes[str(p)])
    output = {
        "status": "passed", "date": "2026-10-14",
        "checks": int(sum(COUNT.values())), "check_counts": dict(COUNT),
        "maximum_absolute_identity_error": MAX_ERROR, "identity_tolerance": TOL,
        "environment_samples_generated": 0, "producer_code_imports": False,
        "source_sha256": digest(Path(__file__)),
        "proof_sha256": digest(HERE / "nearcritical_full_regret.md"),
        "protected_previous_artifacts": hashes, "previous_artifacts_unchanged": True,
        "scope": {
            "theorem": "actual max-ray output; unknown varying q; empirical P may be outside the calibration class",
            "safety_bound": "Csafe*epsilonP^2+b, b=Z*kappa/c_floor",
            "full_public_regret_excess_bound": "Cmodel*epsilonP+Ccrit*sqrt(eta+b)+2b",
            "eta_inverse_rate_condition": "b<=rho*eta for a fixed rho<1, plus stated eta-epsilon and local-error conditions",
            "big_O_kappa_alone_is_not_sufficient": True,
            "fixed_kappa_floor_scope": "a real safety floor for the unchanged maximum-ray learner, not impossibility for every learner",
            "numerical_benchmark": "finite COMMON policy menu with analytic continuum-r supremum; not full-occupancy optimization",
            "full_occupancy_claim_basis": "analytic proof, not the numerical finite menus",
            "novelty_claim": False,
        },
        "algebra": algebra, "varying_q_cases": models,
        "normal_rotation_safety_floor_examples": counterexamples,
        "scaling_and_sufficient_conditions": scalar,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (HERE / "nearcritical_full_regret_checks.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: output[key] for key in ["status", "checks", "maximum_absolute_identity_error", "environment_samples_generated", "elapsed_seconds"]}))


if __name__ == "__main__":
    main()
