"""Independent deterministic checks of the stationary-policy lower proof.

No producer imports, no environment samples, no fitting, and no source mutation.
The proof is analytic; finite meshes only check algebra/implementation mistakes.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction as Qf
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import math
import time

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "eta_policy_learning_2026-10-13"
GAMMA = .8
RHO = np.array([.5, .5])
Q = np.full(4, .25)
G = np.array([1., 1., -1., -1.]) / 2
B = np.array([1., -1., 1., -1.]) / 2
K = np.array([1., -1., -1., 1.]) / 2
N_AXIS = (-17 * G + 4 * B) / np.sqrt(305.)
M_AXIS = (4 * G + 17 * B) / np.sqrt(305.)
V = (N_AXIS + M_AXIS) / np.sqrt(2.)
E_AXIS = (M_AXIS - N_AXIS) / np.sqrt(2.)
C = np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]])
P0 = np.column_stack([1 - np.array([.2, .4, .6, .8]), [.2, .4, .6, .8]])
E0 = C - GAMMA * P0.T
LOW = 1 / np.sqrt(2.)
HIGH = .9
A_HIGH = (HIGH - np.sqrt(1 - HIGH ** 2)) / np.sqrt(2.)
COUNTS = Counter()
MAX_ERROR = 0.
TOL = 2e-12


def check(name, condition):
    a = np.asarray(condition, dtype=bool)
    COUNTS[name] += int(a.size)
    if not np.all(a):
        raise AssertionError((name, np.flatnonzero(~a).tolist()[:10]))


def close(name, actual, expected, tolerance=TOL):
    global MAX_ERROR
    error = np.abs(np.asarray(actual) - np.asarray(expected))
    MAX_ERROR = max(MAX_ERROR, float(np.max(error)))
    check(name, error <= tolerance)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def model(theta):
    rotation = (np.eye(4)
                + (np.cos(theta) - 1) * (np.outer(E_AXIS, E_AXIS) + np.outer(K, K))
                + np.sin(theta) * (np.outer(K, E_AXIS) - np.outer(E_AXIS, K)))
    flow = E0 @ rotation
    transition = (C - flow).T / GAMMA
    return transition, flow, rotation.T @ M_AXIS, rotation.T @ K, rotation.T @ N_AXIS


def occupancy(theta, policies):
    """Actual occupancy, via an independent two-state stationary formula."""
    policies = np.asarray(policies, dtype=float).reshape(-1, 2, 2)
    transition, flow, u, kt, nt = model(theta)
    state_transition = np.einsum("nsa,saj->nsj", policies, transition.reshape(2, 2, 2))
    p01 = state_transition[:, 0, 1]
    p11 = state_transition[:, 1, 1]
    d1 = ((1 - GAMMA) / 2 + GAMMA * p01) / (1 - GAMMA * (p11 - p01))
    d = np.column_stack([1 - d1, d1])
    mu = (d[:, :, None] * policies).reshape(-1, 4)
    z = 2 * (mu - Q)
    alpha, beta = z @ u, z @ kt
    coords = z @ np.column_stack([G, B, K])
    a = 2 * policies[:, :, 1] - 1
    gt, bt, jt = G @ u, B @ u, -K @ u
    lstat = bt * (a[:, 0] - a[:, 1]) + jt * a.sum(axis=1) - 2 * gt * a.prod(axis=1)
    low = (alpha - np.sqrt(alpha * alpha + 2 * beta * beta)) / 2
    high = HIGH * alpha / np.sqrt(2) - np.sqrt(1 - HIGH * HIGH) * np.sqrt(alpha * alpha / 2 + beta * beta)
    return dict(mu=mu, z=z, d=d, alpha=alpha, beta=beta, coords=coords,
                a=a, lstat=lstat, low=low, high=high, u=u, kt=kt, nt=nt, flow=flow)


def policy_from_occupancy(mu):
    pi = np.asarray(mu, dtype=float).reshape(2, 2)
    check("constructed_nominal_nonnegative", pi >= -TOL)
    pi = np.maximum(pi, 0.)
    return pi / pi.sum(axis=1, keepdims=True)


def ray_policy(theta, fraction=1.):
    u = model(theta)[2]
    maximum = float(np.min(.5 / (-u[u < 0.])))
    return policy_from_occupancy(Q + .5 * maximum * fraction * u)


def max_ray(theta):
    u = model(theta)[2]
    return float(np.min(.5 / (-u[u < 0.])))


def rational_checks():
    # The algebraic identity is checked with exact rational arithmetic, without
    # using the MDP construction or invoking a numerical symbolic simplifier.
    for gz, bz, kz, gu, bu, ju in product(
            [Qf(-2, 5), Qf(0), Qf(3, 5)], repeat=6):
        a0 = -(bz + kz) / (1 + gz)
        a1 = -(bz - kz) / (1 - gz)
        lhs = bu * (a0 - a1) + ju * (a0 + a1) - 2 * gu * a0 * a1
        cross = (bu * kz + ju * bz, -ju * gz - gu * kz, gu * bz - bu * gz)
        rhs = -2 * (cross[0] + kz * cross[1] + bz * cross[2]) / (1 - gz * gz)
        check("exact_fraction_cross_product_identity", lhs == rhs)
    constants = {
        "normal_b_bound": Qf(1613, 200) / 34 < Qf(1, 4),
        "axis_B_bound": Qf(6787, 7000) > Qf(24, 25),
        "J_lower_sine_bound": Qf(7, 10) * Qf(599, 600) > Qf(2, 3),
        "denominator": 1 - Qf(16, 25) ** 2 == Qf(369, 625),
        "L_factor": 2 * (1 + Qf(1, 4) + Qf(1, 10)) / Qf(369, 625) < 5,
        "high_gain_minimum": Qf(8, 35) - Qf(1, 20) == Qf(5, 28),
        "alpha_minimum": Qf(5, 28) / Qf(2, 5) == Qf(25, 56),
        "alpha_rounded": Qf(25, 56) > Qf(11, 25),
        "imbalance_numerator": Qf(11, 25) * Qf(22, 25) - Qf(3, 100) > Qf(7, 20),
        "imbalance_bound": Qf(7, 20) / Qf(41, 25) == Qf(35, 164),
        "imbalance_rounded": Qf(35, 164) > Qf(1, 5),
        "separation_margin": -10 + Qf(2, 5) * Qf(2, 3) * 40 == Qf(2, 3),
        "theta_bound": 40 ** 2 * Qf(1, 160000) == Qf(1, 100),
        "per_query_KL_constant": Qf(6400 * 100, 9) < 80000,
        "bounded_eta_range": Qf(1, 5) / 160000 == Qf(1, 800000),
        "bounded_epsilon_range": Qf(1, 5) / 20 == Qf(1, 100),
        "bounded_KL_factor": 80000 * 5 == 400000,
        "exact_safety_even_coefficient": Qf(34 ** 2, 305) < 4,
        "exact_safety_odd_dominates": Qf(1, 10) < Qf(4, 15),
    }
    for name, value in constants.items():
        check("constant_" + name, value)
    return {name: bool(value) for name, value in constants.items()}


def mesh_checks():
    action_values = np.linspace(0., 1., 41)
    policies = np.asarray([[[1 - p, p], [1 - q, q]] for p, q in product(action_values, repeat=2)])
    basis = np.column_stack([np.ones(4) / 2, G, B, K])
    close("orthogonal_basis", basis.T @ basis, np.eye(4))
    close("proxy_mean", Q @ (2 * V), 0.)
    close("proxy_variance", Q @ ((2 * V) ** 2), 1.)
    close("base_row_norm", np.sum(E0 ** 2, axis=1), np.full(2, 66 / 125))
    check("transition_Lipschitz_sufficient", 66 / 125 < GAMMA ** 2)
    check("high_coefficient_bounds", .32 < A_HIGH < .4)
    largest_l_beta = 0.
    for theta in np.linspace(-.1, .1, 41):
        transition, flow, u, kt, nt = model(theta)
        check("transition_range", (transition >= .1 - TOL) & (transition <= .9 + TOL))
        close("transition_row_sums", transition.sum(axis=1), np.ones(4))
        close("common_reference_flow", flow @ Q, (1 - GAMMA) * RHO)
        close("kernel_axes", flow @ np.column_stack([u, kt]), np.zeros((2, 2)))
        close("fixed_attainable_proxy_fraction", V @ u, 1 / np.sqrt(2))
        close("proxy_transverse_orthogonal", V @ kt, 0.)
        close("unit_tangent_normal", np.column_stack([u, kt, nt]).T @ np.column_stack([u, kt, nt]), np.eye(3))
        gu = (-13 + 21 * np.cos(theta)) / (2 * np.sqrt(305))
        bu = (21 + 13 * np.cos(theta)) / (2 * np.sqrt(305))
        ju = np.sin(theta) / np.sqrt(2)
        close("axis_component_formula", [G @ u, B @ u, K @ u], [gu, bu, -ju])
        check("normal_component_bound", np.abs([G @ nt, B @ nt, K @ nt]) <= np.array([1., .25, .1]) + TOL)
        check("axis_component_bounds", bu >= .96 and abs(ju) <= .08)
        check("active_facet_four", int(np.argmin(u)) == 3)
        check("max_ray_bounds", 5 / 7 - TOL <= max_ray(theta) <= 1 + TOL)
        check("safe_ray_high_gain", A_HIGH * max_ray(theta) >= 8 / 35 - TOL)
        stats = occupancy(theta, policies)
        mu, z, d, alpha, beta = [stats[x] for x in ("mu", "z", "d", "alpha", "beta")]
        close("actual_occupancy_flow", mu @ flow.T, np.broadcast_to((1 - GAMMA) * RHO, (len(mu), 2)))
        close("actual_occupancy_normalization", mu.sum(axis=1), np.ones(len(mu)))
        check("actual_occupancy_nonnegative", mu >= -TOL)
        check("state_marginal_bound", (d >= .18 - TOL) & (d <= .82 + TOL))
        close("kernel_decomposition", z, alpha[:, None] * u + beta[:, None] * kt)
        gz, bz, kz = stats["coords"].T
        a = stats["a"]
        close("policy_reconstruction_a0", a[:, 0], -(bz + kz) / (1 + gz))
        close("policy_reconstruction_a1", a[:, 1], -(bz - kz) / (1 - gz))
        cross = np.cross(np.broadcast_to([gu, bu, -ju], (len(mu), 3)), stats["coords"])
        lfromcross = -2 * (cross[:, 0] + kz * cross[:, 1] + bz * cross[:, 2]) / (1 - gz ** 2)
        close("L_cross_product_identity_actual_policy", stats["lstat"], lfromcross)
        check("L_beta_uniform_bound", np.abs(stats["lstat"]) <= 5 * np.abs(beta) + TOL)
        nonzero = np.abs(beta) > 1e-9
        largest_l_beta = max(largest_l_beta, float(np.max(np.abs(stats["lstat"][nonzero] / beta[nonzero]))))
        check("low_utility_nonpositive", stats["low"] <= TOL)
        # A separate linear-system occupancy calculation checks the scalar formula.
        for i in [0, 137, 840, 1412, 1680]:
            t_pi = np.einsum("sa,saj->sj", policies[i], transition.reshape(2, 2, 2))
            dsolve = np.linalg.solve(np.eye(2) - GAMMA * t_pi.T, (1 - GAMMA) * RHO)
            close("independent_linear_system_occupancy", d[i], dsolve)
    return dict(policy_mesh_size=len(policies), theta_mesh_size=41,
                max_observed_abs_L_over_abs_beta=largest_l_beta)


def bernoulli_kl(p, q):
    p, q = np.asarray(p), np.asarray(q)
    return p * np.log1p((p - q) / q) + (1 - p) * np.log1p((q - p) / (1 - q))


def hard_pair_checks():
    reports = []
    epsilon = .025
    base_grid = np.asarray([[[1 - p, p], [1 - q, q]] for p, q in product(np.linspace(0., 1., 41), repeat=2)])
    for eta in [1 / 160000, 1e-6, 1e-7, 1e-8]:
        t = 40 * np.sqrt(eta)
        policies = list(base_grid)
        # Each policy is fixed before it is deployed in both true models.
        for sign in [-1, 1]:
            for shift in np.linspace(-2., 2., 41) * np.sqrt(eta):
                nominal_theta = float(np.clip(sign * t + shift, -.1, .1))
                for fraction in [.8, .85, .9, .95, .975, 1.]:
                    policies.append(ray_policy(nominal_theta, fraction))
        policies = np.asarray(policies)
        u_t = model(t)[2]
        gt, bt = G @ u_t, B @ u_t
        a = 2 * policies[:, :, 1] - 1
        discriminator = bt * (a[:, 0] - a[:, 1]) - 2 * gt * a.prod(axis=1)
        envelopes = {}
        details = {}
        for sign in [-1, 1]:
            theta = sign * t
            stats = occupancy(theta, policies)
            minimum_high = A_HIGH * max_ray(theta) - epsilon
            # This is a NECESSARY success envelope. No numerical optimum is used.
            envelope = (stats["low"] >= -eta - 1e-14) & (stats["high"] >= minimum_high)
            check("hard_pair_envelope_nonempty", np.any(envelope))
            envelopes[sign] = envelope
            check("safe_beta_bound", np.abs(stats["beta"][envelope]) <= 2 * np.sqrt(eta) + TOL)
            check("nearoptimal_alpha_bound", stats["alpha"][envelope] >= 11 / 25 - TOL)
            check("nearoptimal_action_sum_bound", a[envelope].sum(axis=1) <= -.4 + TOL)
            check("L_statistic_bound", np.abs(stats["lstat"][envelope]) <= 10 * np.sqrt(eta) + TOL)
            margin = sign * discriminator[envelope]
            check("success_discriminator_separation", margin >= (2 / 3) * np.sqrt(eta) - TOL)
            # A true maximum-safe ray has a certified <=2sqrt(eta) gap to the
            # eta-safe full optimum, from the already-proved upper argument.
            witness = occupancy(theta, [ray_policy(theta)])
            check("true_maxray_witness_exact_safe", abs(float(witness["low"][0])) <= TOL)
            check("true_maxray_witness_epsilon_sufficient", 2 * np.sqrt(eta) <= epsilon)
            details[str(sign)] = dict(envelope_count=int(envelope.sum()),
                                     minimum_D_signed=float(np.min(margin)),
                                     maximum_beta_abs=float(np.max(np.abs(stats["beta"][envelope]))),
                                     maximum_action_sum=float(np.max(a[envelope].sum(axis=1))))
        check("no_shared_necessary_success_envelope", ~np.any(envelopes[-1] & envelopes[1]))
        plus = model(t)[0][:, 1]
        minus = model(-t)[0][:, 1]
        kl_forward = bernoulli_kl(plus, minus)
        kl_reverse = bernoulli_kl(minus, plus)
        check("row_KL_nonnegative", np.r_[kl_forward, kl_reverse] >= -TOL)
        check("row_transition_Lipschitz", np.abs(plus - minus) <= 2 * t + TOL)
        check("row_KL_upper_bound", np.r_[kl_forward, kl_reverse] <= 80000 * eta + TOL)
        reports.append(dict(eta_normalized=eta, eta_bounded=.2 * eta,
                            theta_minus=-t, theta_plus=t,
                            epsilon_for_numerical_envelope=epsilon,
                            policies_checked_in_both_models=len(policies),
                            analytic_D_separation_margin=(2 / 3) * np.sqrt(eta),
                            forward_row_KL=kl_forward.tolist(), reverse_row_KL=kl_reverse.tolist(),
                            KL_bound=80000 * eta,
                            numerical_necessary_envelopes=details))
    return reports


def exact_safety_checks():
    policies = np.asarray([ray_policy(0., frac) for frac in [.9, .95, 1.]])
    a = 2 * policies[:, :, 1] - 1
    zero = occupancy(0., policies)
    close("zero_model_ray_exact_safety", zero["low"], np.zeros(len(policies)))
    close("zero_model_L", zero["lstat"], np.zeros(len(policies)))
    check("zero_model_nontrivial_action_sum", a.sum(axis=1) <= -.4)
    margins = []
    for theta in [-.1, -.03, -.001, -.00001, .00001, .001, .03, .1]:
        stats = occupancy(theta, policies)
        gu, bu = G @ stats["u"], B @ stats["u"]
        g0, b0 = G @ M_AXIS, B @ M_AXIS
        even = (bu - b0) * (a[:, 0] - a[:, 1]) - 2 * (gu - g0) * a.prod(axis=1)
        odd = (np.sin(theta) / np.sqrt(2)) * a.sum(axis=1)
        close("exact_boundary_even_odd_identity", stats["lstat"], even + odd)
        check("exact_boundary_even_bound", np.abs(even) <= theta ** 2 + TOL)
        check("exact_boundary_odd_bound", np.abs(odd) >= (4 / 15) * abs(theta) - TOL)
        check("exact_boundary_policy_unsafe_neighbor", stats["low"] < 0.)
        check("exact_boundary_nonzero_L", np.abs(stats["lstat"]) >= (4 / 15) * abs(theta) - theta ** 2 - TOL)
        margins.append(dict(theta=theta, max_low=float(np.max(stats["low"])),
                            min_abs_L=float(np.min(np.abs(stats["lstat"])))))
    return margins


def main():
    start = time.perf_counter()
    protected = sorted(p for p in OLD.iterdir() if p.is_file() and p.suffix in {".md", ".json", ".py"})
    protected += [p for p in [HERE / "max_ray_core.py", HERE / "run_max_ray_confirmation.py",
                             HERE / "protocol_max_ray_confirmation.json"] if p.exists()]
    before = {str(p): digest(p) for p in protected}
    constants = rational_checks()
    mesh = mesh_checks()
    pairs = hard_pair_checks()
    exact = exact_safety_checks()
    for p in protected:
        check("protected_artifact_unchanged", digest(p) == before[str(p)])
    result = {
        "status": "passed",
        "date": "2026-10-14",
        "role": "independent deterministic algebra and deployed-policy checks; analytic proof in paired Markdown",
        "checks": int(sum(COUNTS.values())),
        "check_counts": dict(COUNTS),
        "maximum_absolute_identity_error": MAX_ERROR,
        "absolute_identity_tolerance": TOL,
        "actual_environment_samples": 0,
        "producer_code_imported": False,
        "analytic_theorem": {
            "policy_output_class": "arbitrary stationary stochastic policy; randomized learner output permitted",
            "not_covered": ["hidden deployment-time mixtures", "nonstationary adaptive deployment policies",
                            "jointly optimal epsilon dependence", "a lower bound at every fixed theta"],
            "success": "joint eta-safety and epsilon-near-optimality for the true full-policy full-r robust-value regret",
            "eta_normalized_max": 1 / 160000,
            "epsilon_normalized_max": 1 / 20,
            "delta_range": "0 < delta < 1/2",
            "theta_hard_pair": "+/-40sqrt(eta_normalized)",
            "expected_total_query_lower_normalized": "kl(1-delta,delta)/(80000*eta)",
            "reward_scale": .2,
            "eta_bounded_max": 1 / 800000,
            "epsilon_bounded_max": 1 / 100,
            "expected_total_query_lower_bounded": "kl(1-delta,delta)/(400000*eta_bounded)",
            "separate_error_budgets": "replace joint delta by delta_safety+delta_performance < 1/2",
            "matching_upper_scope": "fixed epsilon and eta_bounded <= epsilon_bounded^2/(16*.2), also obey lower eta cap",
            "fixed_epsilon_005_experiment_eta_inside_explicit_lower_range": [1e-6],
            "fixed_epsilon_005_experiment_eta_outside_explicit_lower_range": [2e-6, 3e-6],
            "exact_safety_corollary": "no uniformly jointly correct, almost-surely finite learner at theta=0 for delta<.5",
            "novelty": "not established; standard adaptive testing argument plus explicit family-specific separation"
        },
        "rational_constants": constants,
        "policy_mesh": mesh,
        "hard_pairs": pairs,
        "exact_safety_neighbor_checks": exact,
        "protected_artifact_sha256": before,
        "protected_artifacts_unchanged": True,
        "source_sha256": digest(Path(__file__)),
        "proof_sha256": digest(HERE / "orientation_minimax_lower_bound.md"),
        "primary_reference": "https://www.jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf (Lemma 1)",
        "elapsed_seconds": time.perf_counter() - start,
    }
    output = HERE / "orientation_minimax_lower_bound.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["status", "checks", "maximum_absolute_identity_error",
                                             "actual_environment_samples", "elapsed_seconds"]}))


if __name__ == "__main__":
    main()
