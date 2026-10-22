"""Independent finite-class roulette optimization and nonlinear-update checks.

No imports or edits of previous scientific sources. This is an exact-small-model
mathematical audit, not new rollout sampling, model training, or a new method.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHECKS = 0
MAX_ERROR = 0.0
TOL = 2e-9


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, label):
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(label)


def close(a, b, label, tolerance=TOL):
    global CHECKS, MAX_ERROR
    err = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    MAX_ERROR = max(MAX_ERROR, err)
    CHECKS += 1
    if err > tolerance:
        raise AssertionError(f"{label}: {err}")


def objective(q, variance, a, d, base_cost):
    v = variance+np.sum(a*(1/q-1))
    c = base_cost+np.dot(d, q)
    return float(v*c)


def objective_gradient(q, variance, a, d, base_cost):
    v = variance+np.sum(a*(1/q-1))
    c = base_cost+np.dot(d, q)
    return -a*c/q**2+d*v


def active_set_solution(variance, probabilities, residual_second_moments,
                        remaining_costs, base_cost, q_min=.05):
    """Enumerate all bound/free faces, using their analytic stationary point.

    For strictly positive a,d and base_cost, every face with a free coordinate
    has at most one interior stationary point: t^2=m_fixed/A_fixed.
    If A_fixed<=0 there is no interior stationary point on that face.
    Boundaries are covered by smaller-dimensional faces. Corners are included.
    Thus comparison of all feasible candidates attains the global minimum.
    """
    a = probabilities*residual_second_moments
    d = probabilities*remaining_costs
    A = float(variance-a.sum())
    check(np.all(a > 0) and np.all(d > 0) and base_cost > 0 and variance > 0,
          "strictly positive coefficients for this implementation")
    candidates = []
    for face in itertools.product(("lower", "free", "upper"), repeat=len(a)):
        q = np.array([q_min if f == "lower" else 1.0 for f in face])
        free = np.asarray([f == "free" for f in face])
        fixed = ~free
        if free.any():
            adjusted_A = A+np.sum(a[fixed]/q[fixed])
            adjusted_cost = base_cost+np.dot(d[fixed], q[fixed])
            if adjusted_A <= 0:
                continue
            t = math.sqrt(adjusted_cost/adjusted_A)
            q[free] = t*np.sqrt(a[free]/d[free])
            if np.any(q[free] < q_min-1e-12) or np.any(q[free] > 1+1e-12):
                continue
        val = objective(q, variance, a, d, base_cost)
        candidates.append((val, q, face))
    val, q, face = min(candidates, key=lambda z: z[0])
    v = variance+np.sum(a*(1/q-1))
    c = base_cost+np.dot(d, q)
    gradient = objective_gradient(q, variance, a, d, base_cost)
    residual = max(float(np.max(np.where(q > q_min+1e-10, np.maximum(gradient, 0), 0))),
                   float(np.max(np.where(q < 1-1e-10, np.maximum(-gradient, 0), 0))))
    check(residual < 1e-8, "analytic optimum KKT")
    close(q, np.clip(math.sqrt(c/v)*np.sqrt(a/d), q_min, 1), "clamped stationary characterization", 2e-10)
    fixed_cost = base_cost+d.sum()
    all_one_condition = bool(np.all(residual_second_moments/remaining_costs >= variance/fixed_cost-1e-14))
    close(objective(np.ones(len(a)), variance, a, d, base_cost), variance*fixed_cost, "fixed reference")
    if all_one_condition:
        close(val, variance*fixed_cost, "all-one sufficient global criterion")
    else:
        check(val < variance*fixed_cost-1e-12, "all-one necessary global criterion")
    return {"q": q.tolist(), "A": A, "variance": float(v), "cost": float(c),
            "cost_variance": val, "ratio_to_fixed": val/(variance*fixed_cost),
            "face": list(face), "candidate_count": len(candidates),
            "all_one_global_condition": all_one_condition, "kkt_residual": residual}


def numerical_verification(solution, variance, probabilities, b, remaining_costs, base_cost, q_min=.05):
    a, d = probabilities*b, probabilities*remaining_costs
    numerical_values = []
    successful_values = []
    status_reports = []
    for start in itertools.product((q_min, .25, .5, .75, 1.), repeat=2):
        fit = minimize(objective, np.array(start), args=(variance, a, d, base_cost),
                       jac=objective_gradient, method="L-BFGS-B", bounds=[(q_min, 1.)]*2,
                       options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 1000})
        numerical_values.append(float(fit.fun))
        status_reports.append({"start": list(start), "success": bool(fit.success),
                               "status": int(fit.status), "message": str(fit.message),
                               "objective": float(fit.fun)})
        if fit.success:
            successful_values.append(float(fit.fun))
        check(float(fit.fun) >= solution["cost_variance"]-TOL, "numeric candidate not below analytic optimum")
    check(bool(successful_values), "at least one successful independent numerical solve")
    close(min(successful_values), solution["cost_variance"], "successful multistart numerical objective", 2e-9)
    grid = np.linspace(q_min, 1, 801)
    q1, q2 = grid[:, None], grid[None, :]
    grid_values = (variance+a[0]*(1/q1-1)+a[1]*(1/q2-1))*(base_cost+d[0]*q1+d[1]*q2)
    check(float(grid_values.min()) >= solution["cost_variance"]-1e-12, "dense grid cannot beat analytic global optimum")
    return {"multistart_count": len(numerical_values), "best_successful_numeric": min(successful_values),
            "numerical_statuses": status_reports,
            "dense_grid_side": len(grid), "dense_grid_minimum": float(grid_values.min())}


def raw_gradient(paths, p, ddof):
    r = np.asarray(paths, dtype=float)
    dev = r-r.mean(axis=-1, keepdims=True)
    sd = np.sqrt(np.sum(dev*dev, axis=-1)/(r.shape[-1]-ddof))
    adv = np.divide(dev, sd[..., None], out=np.zeros_like(dev), where=sd[..., None] > 0)
    return np.mean(adv*(r-p), axis=-1)


def main():
    output = HERE/"theory_audit.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite theory audit")
    inputs = [ROOT/"protocol.json", ROOT/"stopping_probe.py", ROOT/"run_01/results.json"]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    cfg = json.loads(inputs[0].read_text(encoding="utf-8"))
    q_min = .05
    synthetic = []
    specifications = [
        ("positive_A_interior", 1., [.1, .4]),
        ("negative_A_partial_continuation", .02, [.2, .001]),
        ("negative_A_all_one", .01, [.1, .02]),
        ("positive_A_lower_bound_active", 1., [.0001, .4])]
    for name, variance, b in specifications:
        probability = np.array([.5, .5])
        b = np.asarray(b)
        costs = np.array([4., 4.])
        sol = active_set_solution(variance, probability, b, costs, 4., q_min)
        numeric = numerical_verification(sol, variance, probability, b, costs, 4., q_min)
        synthetic.append({"name": name, "fixed_variance": variance, "class_probability": probability.tolist(),
                          "conditional_residual_second_moment": b.tolist(), "solution": sol, "numerical_check": numeric})
    check(synthetic[1]["solution"]["A"] < 0 and synthetic[1]["solution"]["ratio_to_fixed"] < 1,
          "negative A does not force all q one")
    check(synthetic[2]["solution"]["all_one_global_condition"], "non-improvement control")
    # Apply only the two-class reference requested here; full count-conditioned
    # optimization and learning experiments belong to the root implementation.
    paths = np.array(list(itertools.product((0, 1), repeat=8)))
    mask = np.ptp(paths[:, :4], axis=1) == 0
    two_class = []
    for p in cfg["probabilities"]:
        weights = np.array([math.prod(p if r else 1-p for r in path) for path in paths])
        pi = np.array([weights[mask].sum(), weights[~mask].sum()])
        for ddof in cfg["ddofs"]:
            g = raw_gradient(paths, p, ddof)
            h = raw_gradient(paths[:, :4], p, ddof)
            mean = float(weights@g)
            variance = float(weights@((g-mean)**2))
            b = np.array([weights[part]@((g[part]-h[part])**2)/pi[j]
                          for j, part in enumerate((mask, ~mask))])
            sol = active_set_solution(variance, pi, b, np.array([4., 4.]), 4., q_min)
            q_path = np.where(mask, sol["q"][0], sol["q"][1])
            stop, go = h, h+(g-h)/q_path
            close((1-q_path)*stop+q_path*go, g, "every path coin expectation")
            variance_by_coins = float(weights@((1-q_path)*(stop-mean)**2+q_path*(go-mean)**2))
            close(variance_by_coins, sol["variance"], "optimized variance explicit coin enumeration")
            two_class.append({"p": p, "ddof": ddof, "class_order": ["homogeneous", "mixed"],
                              "class_probability": pi.tolist(), "conditional_residual_second_moment": b.tolist(),
                              "fixed_mean": mean, "fixed_variance": variance, "solution": sol})
    # Exact nonlinear optimizer counterexample. This is a generic scalar RR
    # construction, not asserted to be one of the binary GRPO paths above.
    fixed, prefix, q = .25, -1., .25
    values, probabilities = np.array([-1., 4.]), np.array([.75, .25])
    close(prefix+(fixed-prefix)/q, values[1], "roulette continuation outcome")
    close(probabilities@values, fixed, "nonlinear counterexample same mean")
    clipped = float(probabilities@np.clip(values, -1., 1.))
    adam_epsilon = 1e-8
    adam = float(probabilities@(values/(np.abs(values)+adam_epsilon)))
    check(clipped < 0 < fixed, "clipping flips expected update sign")
    check(adam < 0 < fixed/(abs(fixed)+adam_epsilon), "first Adam step flips expected sign")
    extra = float(probabilities@((values-fixed)**2))
    eta, curvature, theta = .1, 2., .3
    J = lambda x: -.5*curvature*x*x
    difference = float(probabilities@J(theta+eta*values)-J(theta+eta*fixed))
    close(difference, -.5*curvature*eta*eta*extra, "smooth concave quadratic exact noise penalty")
    check(all(sha(p) == hashes[str(p.relative_to(ROOT))] for p in inputs), "old inputs unchanged")
    best = min(two_class, key=lambda row: row["solution"]["ratio_to_fixed"])
    result = {
        "status": "passed", "checks": CHECKS, "maximum_absolute_error": MAX_ERROR,
        "numerical_absolute_tolerance": TOL, "source_sha256": sha(Path(__file__)),
        "input_sha256": hashes, "inputs_unchanged": True, "root_source_imported": False,
        "engineering_note": "Initial audit required every numerical start to report success. One L-BFGS-B line search returned ABNORMAL at an objective within 8.9e-16 of the analytic minimum. The final audit preserves every status, requires a successful optimum match, checks all candidates against the analytic minimum, and independently compares a dense grid. No numerical tolerance or scientific input changed.",
        "configuration_before_outputs": {"q_min": q_min, "base_cost": 4, "suffix_cost": 4,
                                         "two_classes": ["homogeneous", "mixed"], "uses_existing_p_grid": True},
        "identity": {
            "assumptions": "Square-integrable vector G, prefix-measurable H and q in (0,1], independent continuation coin conditional on the full potential path, unchanged policy during the group.",
            "estimator": "Z=H+I/q*(G-H)",
            "mean": "E[Z|full potential path]=G; E Z=E G",
            "extra_trace_covariance": "tr Cov(Z)-tr Cov(G)=E[(1/q-1)*||G-H||^2]",
            "proof": "Conditional coin mean is G and conditional covariance trace is (1/q-1)||G-H||^2. Apply total covariance.",
            "scope": "Standard conditional inverse-probability/Russian-roulette identity; not novel. Fixed-K GRPO target need not equal the true reward gradient."
        },
        "global_continuation_optimization": {
            "objective": "V(q)C(q), V=V0+sum a_c(1/q_c-1)=A+sum a_c/q_c, C=m+sum d_c q_c, a=pi*b, d=pi*remaining_cost.",
            "stationary_form": "q_c=clip(t*sqrt(a_c/d_c),q_min,1), t=sqrt(C/V). On a face, A_F=A+sum_fixed a/q and m_F=m+sum_fixed d*q. Free stationary coordinates require A_F>0 and t=sqrt(m_F/A_F).",
            "global_proof": "A compact positive box has a minimum. On each open face, every free partial derivative vanishes; substituting the stationary form cancels free cross terms and yields A_F*t^2=m_F. There is at most one such interior candidate if A_F>0, none otherwise. Enumerating all faces, including corners, therefore includes a global minimum.",
            "negative_A_warning": "A=V0-E||G-H||^2 can be negative. This eliminates the all-interior stationary point, not all partially saturated solutions.",
            "all_continue_criterion": "For positive V0, costs, pi and q_min<1, q_c=1 for all c is globally optimal iff b_c/remaining_cost_c >= V0/C_fixed for every class.",
            "criterion_necessity": "At q=1, derivative in q_c is d_c*V0-a_c*C_fixed. If positive, decreasing this q improves the objective.",
            "criterion_sufficiency": "If a_c >= (V0/C_fixed)*d_c, then V(q) >= (V0/C_fixed)*(m+sum d_c/q_c). Multiplying by C(q), weighted Cauchy-Schwarz with a base-cost coordinate q0=1 gives V(q)C(q) >= V0*C_fixed.",
            "degenerate_cases": "V0=0 already has zero variance-cost at full continuation. Zero-probability classes can be removed. If b_c=0, G=H almost surely in that class and no continuation is needed in principle; the implemented positive-a reference excludes that special case.",
            "scope": "Generic finite-class cost-variance optimization, not a GRPO-specific new theorem. Oracle residual moments must not be presented as observable for free."
        },
        "synthetic_face_checks": synthetic,
        "two_prefix_class_results": two_class,
        "best_two_class_posthoc_grid_row": best,
        "optimizer_implications": {
            "sgd_smooth_bound": "If J has L-Lipschitz gradient on the relevant segment and theta+=theta+eta*Z, then |E J(theta+eta*Z)-E J(theta+eta*G)| <= L*eta^2/2 * E||Z-G||^2. Expand at theta+eta*G and use path-conditional mean zero of Z-G.",
            "concavity": "For concave J, conditional Jensen gives E J(theta+eta*Z) <= E J(theta+eta*G) for the same group. More groups at equal expected cost is a separate comparison.",
            "usual_ascent_bound": "E J(theta+eta*Z) >= J(theta)+eta*grad J(theta)^T E G-(L*eta^2/2)*E||Z||^2. E G is not assumed equal to grad J.",
            "nonlinear_warning": "Preserving E G does not preserve expected gradient clipping, normalized/Adam steps, clipping of policy ratios with different targets, or the distribution of future iterates.",
            "generic_clipping_counterexample": {"G_constant": fixed, "H": prefix, "q": q, "Z": values.tolist(), "probability": probabilities.tolist(),
                                                "mean_Z": float(probabilities@values), "mean_clipped_Z": clipped,
                                                "first_adam_epsilon": adam_epsilon, "mean_first_adam_direction": adam,
                                                "fixed_first_adam_direction": fixed/(abs(fixed)+adam_epsilon)},
            "exact_quadratic_check": {"eta": eta, "curvature": curvature, "extra_variance": extra, "expected_reward_difference": difference},
            "real_cost_limit": "V*C is the asymptotic variance per expected independent-group budget. It omits token lengths, GPU batching, optimizer state and hard-cap stopping effects."
        },
        "novelty_audit": {
            "Lazy_ABC": {"url": "https://arxiv.org/pdf/1405.7867", "sections": "Section 3, Appendix B, Appendix C Theorem 2", "overlap": "Conditional randomized continuation, inverse-probability preservation, second-moment/cost square-root tuning and multiple stopping decisions are prior ideas."},
            "randomized_telescopes": {"url": "https://proceedings.mlr.press/v97/beatson19a/beatson19a.pdf", "sections": "Sections 2, 5, 6", "overlap": "Unbiased gradient telescopes and computation-aware estimator tuning are prior ideas. Optimality statements there have specific covariance assumptions."},
            "candidate_gate": "No substantive new theoretical contribution established. A GRPO-specific attainable variance-cost advantage plus optimizer-aware learning benefit is still required; the identities and this small oracle optimization do not meet that bar."
        }
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "checks": CHECKS, "max_error": MAX_ERROR,
                      "best_two_class_ratio": best["solution"]["ratio_to_fixed"],
                      "best_two_class_p": best["p"], "best_two_class_ddof": best["ddof"],
                      "negative_A_improving": synthetic[1]["solution"]}, indent=2))


if __name__ == "__main__":
    main()
