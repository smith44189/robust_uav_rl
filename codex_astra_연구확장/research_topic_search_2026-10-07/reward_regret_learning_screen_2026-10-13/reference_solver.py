"""Known-model occupancy reference with explicit primal/dual gap certificates.

SLSQP only proposes solutions. Every bound is obtained from a feasible occupancy
or a repaired dual-feasible point of the ORIGINAL unsmoothed convex problem.
This is numerical primal/dual certification, not rational/interval arithmetic.
No environment samples are generated. Previous producer modules are not imported.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "new_question_screen_2026-10-13"
SMOOTHING_SCHEDULE = (1e-3, 1e-5, 1e-7, 1e-9, 0.0)
DUAL_MARGIN = 5e-12
CERTIFICATE_TOLERANCE = 2e-7


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy_occupancy(policy, transition, initial, gamma):
    transition_policy = np.einsum("sa,san->sn", policy, transition)
    state = np.linalg.solve(np.eye(len(initial))-gamma*transition_policy.T,
                            (1-gamma)*initial)
    return (state[:, None]*policy).ravel()


def build_model(transition, initial, raw_proxy, gamma):
    transition = np.asarray(transition, dtype=float)
    initial = np.asarray(initial, dtype=float)
    raw = np.asarray(raw_proxy, dtype=float).ravel()
    ns, na, _ = transition.shape
    assert 0 <= gamma < 1 and np.all(transition >= 0)
    assert np.max(np.abs(transition.sum(2)-1)) < 1e-12
    assert initial.min() >= 0 and abs(initial.sum()-1) < 1e-12
    q = policy_occupancy(np.full((ns, na), 1/na), transition, initial, gamma)
    assert q.min() > 0
    centered = raw-q@raw
    reward = centered/np.sqrt(q@(centered*centered))
    e = np.sqrt(q)
    a = e*reward
    projection = np.eye(len(q))-np.outer(e, e)-np.outer(a, a)
    B = projection/np.sqrt(q)[None, :]
    E = np.zeros((ns, ns*na))
    for state in range(ns):
        for action in range(na):
            E[:, state*na+action] = -gamma*transition[state, action]
            E[state, state*na+action] += 1
    b = (1-gamma)*initial
    return dict(P=transition, initial=initial, raw=raw, gamma=gamma,
                ns=ns, na=na, q=q, reward=reward, B=B, E=E, b=b)


def repair_occupancy(mu, model):
    """Turn a numerical primal proposal into an occupancy of a valid policy."""
    policy = np.maximum(np.asarray(mu), 0).reshape(model["ns"], model["na"])
    totals = policy.sum(1)
    for s in range(model["ns"]):
        policy[s] = policy[s]/totals[s] if totals[s] > 1e-16 else 1/model["na"]
    return policy_occupancy(policy, model["P"], model["initial"], model["gamma"])


def statistics(mu, model):
    return float(model["reward"]@mu), float(np.linalg.norm(model["B"]@mu))


def norm_and_gradient(mu, model, tau):
    projected = model["B"]@mu
    magnitude = float(np.sqrt(projected@projected+tau*tau))
    gradient = model["B"].T@projected/magnitude if magnitude > 1e-15 else np.zeros_like(mu)
    return magnitude, gradient


def payoff(mu, model, correlation):
    x, y = statistics(mu, model)
    return correlation*x-np.sqrt(1-correlation**2)*y


def primal_endpoint(model, correlation):
    s = np.sqrt(1-correlation**2)
    rvec = model["reward"]
    mu = model["q"].copy()
    candidates = [mu.copy()]
    logs = []
    for tau in SMOOTHING_SCHEDULE:
        def objective(v):
            norm, gradient = norm_and_gradient(v, model, tau)
            return -correlation*(rvec@v)+s*norm, -correlation*rvec+s*gradient
        result = minimize(objective, mu, jac=True, method="SLSQP",
                          bounds=[(0, None)]*len(mu),
                          constraints=[{"type": "eq", "fun": lambda v: model["E"]@v-model["b"],
                                        "jac": lambda v: model["E"]}],
                          options={"ftol": 1e-13, "maxiter": 1500})
        mu = repair_occupancy(result.x, model)
        candidates.append(mu.copy())
        logs.append({"tau": tau, "status": int(result.status), "success": bool(result.success),
                     "iterations": int(result.nit), "true_payoff": payoff(mu, model, correlation),
                     "smoothing_uniform_payoff_error_bound": float(s*tau)})
    mu = max(candidates, key=lambda v: payoff(v, model, correlation))
    return mu, logs


def feasible_dual(model, correlations, benchmarks, alpha, w, potential):
    """Construct a dual feasible point without trusting the optimizer status.

    For f=sum_j alpha_j(V_j-r_j R.mu+s_j||Bmu||),
    ||w||<=sum alpha*s and E.T*potential<=-sum alpha*r*R+B.T*w
    imply f(mu)>=sum alpha*V+b.potential for all feasible mu.
    E.T*1=(1-gamma)*1 lets us repair every dual slack simultaneously.
    """
    alpha = np.asarray(alpha, float)
    alpha = np.maximum(alpha, 0)
    alpha /= alpha.sum()
    radius = float(alpha@np.sqrt(1-correlations**2))
    rbar = float(alpha@correlations)
    w = np.asarray(w, float).copy()
    wn = float(np.linalg.norm(w))
    if wn > radius:
        w *= radius/wn
    cost = -rbar*model["reward"]+model["B"].T@w
    potential = np.asarray(potential, float).copy()
    excess = max(0., float(np.max(model["E"].T@potential-cost)))
    potential -= (excess+DUAL_MARGIN)/(1-model["gamma"])
    slack = cost-model["E"].T@potential
    bound = float(alpha@benchmarks+model["b"]@potential)
    return {
        "alpha": alpha.tolist(), "norm_dual_vector": w.tolist(),
        "flow_potential": potential.tolist(), "norm_radius": radius,
        "norm_dual_length": float(np.linalg.norm(w)), "minimum_dual_slack": float(slack.min()),
        "lower_bound_convex_objective": bound,
        "potential_shift": float((excess+DUAL_MARGIN)/(1-model["gamma"])),
        "repair_margin": DUAL_MARGIN,
    }


def optimize_dual(model, correlations, benchmarks, fixed_alpha=None):
    """Solve the dual for a tight certificate; any repaired iterate is valid."""
    correlations = np.asarray(correlations, float)
    benchmarks = np.asarray(benchmarks, float)
    n, ns = len(model["q"]), model["ns"]
    variable_alpha = fixed_alpha is None
    assert len(correlations) in (1, 2)
    certificates, logs = [], []
    starts = (0.0, 0.5, 1.0) if variable_alpha else (float(fixed_alpha[0]),)
    for start in starts:
        def unpack(v):
            alpha = np.asarray([v[0], 1-v[0]]) if variable_alpha else np.asarray(fixed_alpha)
            offset = int(variable_alpha)
            return alpha, v[offset:offset+n], v[offset+n:]
        def objective(v):
            alpha, _, potential = unpack(v)
            gradient = np.zeros_like(v)
            if variable_alpha:
                gradient[0] = -(benchmarks[0]-benchmarks[1])
            gradient[-ns:] = -model["b"]
            return -float(alpha@benchmarks+model["b"]@potential), gradient
        def linear_slack(v):
            alpha, w, potential = unpack(v)
            return -(alpha@correlations)*model["reward"]+model["B"].T@w-model["E"].T@potential
        def linear_jac(v):
            columns = []
            if variable_alpha:
                columns.append((-(correlations[0]-correlations[1])*model["reward"])[:, None])
            return np.hstack(columns+[model["B"].T, -model["E"].T])
        def norm_slack(v):
            alpha, w, _ = unpack(v)
            return float(alpha@np.sqrt(1-correlations**2)-np.linalg.norm(w))
        def norm_jac(v):
            _, w, _ = unpack(v)
            gradient = np.zeros_like(v)
            offset = int(variable_alpha)
            if variable_alpha:
                gradient[0] = np.sqrt(1-correlations[0]**2)-np.sqrt(1-correlations[1]**2)
            length = np.linalg.norm(w)
            if length > 1e-15:
                gradient[offset:offset+n] = -w/length
            return gradient
        alpha0 = np.asarray([start, 1-start]) if variable_alpha else np.asarray(fixed_alpha)
        initial = feasible_dual(model, correlations, benchmarks, alpha0, np.zeros(n), np.zeros(ns))
        v0 = np.r_[([start] if variable_alpha else []), np.zeros(n), initial["flow_potential"]]
        bounds = ([(0, 1)] if variable_alpha else [])+[(None, None)]*(n+ns)
        result = minimize(objective, v0, method="SLSQP", jac=True, bounds=bounds,
                          constraints=[{"type": "ineq", "fun": linear_slack, "jac": linear_jac},
                                       {"type": "ineq", "fun": norm_slack, "jac": norm_jac}],
                          options={"ftol": 1e-13, "maxiter": 3000})
        alpha, w, potential = unpack(result.x)
        certificate = feasible_dual(model, correlations, benchmarks, alpha, w, potential)
        certificates.append(certificate)
        logs.append({"alpha_start": start, "status": int(result.status), "success": bool(result.success),
                     "iterations": int(result.nit), "certified_lower_bound": certificate["lower_bound_convex_objective"]})
    return max(certificates, key=lambda c: c["lower_bound_convex_objective"]), logs


def primal_regret(model, correlations, benchmark_lower):
    correlations = np.asarray(correlations, float)
    scale = np.sqrt(1-correlations**2)
    mu = model["q"].copy()
    candidates, logs = [mu.copy()], []
    for tau in SMOOTHING_SCHEDULE:
        def constraint(v):
            norm, _ = norm_and_gradient(v[:-1], model, tau)
            return v[-1]-benchmark_lower+correlations*(model["reward"]@v[:-1])-scale*norm
        def constraint_jac(v):
            _, ng = norm_and_gradient(v[:-1], model, tau)
            return np.c_[correlations[:, None]*model["reward"]-scale[:, None]*ng, np.ones(2)]
        t0 = max(benchmark_lower-np.asarray([payoff(mu, model, r) for r in correlations]))+tau
        result = minimize(lambda v: (float(v[-1]), np.r_[np.zeros(len(mu)), 1.]),
                          np.r_[mu, t0], jac=True, method="SLSQP",
                          bounds=[(0, None)]*len(mu)+[(None, None)],
                          constraints=[{"type": "eq", "fun": lambda v: model["E"]@v[:-1]-model["b"],
                                        "jac": lambda v: np.c_[model["E"], np.zeros(model["ns"])]},
                                       {"type": "ineq", "fun": constraint, "jac": constraint_jac}],
                          options={"ftol": 1e-13, "maxiter": 2000})
        mu = repair_occupancy(result.x[:-1], model)
        candidates.append(mu.copy())
        logs.append({"tau": tau, "status": int(result.status), "success": bool(result.success),
                     "iterations": int(result.nit), "true_lower_benchmark_objective": float(max(
                         benchmark_lower-np.asarray([payoff(mu, model, r) for r in correlations]))),
                     "smoothing_uniform_loss_error_bound": float(max(scale)*tau)})
    mu = min(candidates, key=lambda v: max(benchmark_lower-np.asarray([payoff(v, model, r) for r in correlations])))
    return mu, logs


def solve_reference(transition, initial, raw_proxy, gamma=0.8, interval=(0.1, 0.9)):
    """Return a JSON-friendly full-occupancy reference and numerical bounds."""
    model = build_model(transition, initial, raw_proxy, gamma)
    correlations = np.asarray(interval, float)
    assert 0 < correlations[0] < correlations[1] < 1
    endpoint = []
    for r in correlations:
        mu, primal_logs = primal_endpoint(model, float(r))
        dual, dual_logs = optimize_dual(model, np.asarray([r]), np.asarray([0.]), fixed_alpha=[1.])
        lower = payoff(mu, model, float(r))
        upper = -dual["lower_bound_convex_objective"]
        assert upper >= lower-2e-11
        endpoint.append({"r": float(r), "occupancy": mu.tolist(),
                         "policy": (mu.reshape(model["ns"], model["na"])/mu.reshape(model["ns"], model["na"]).sum(1)[:, None]).tolist(),
                         "value_lower": lower, "value_upper": upper, "global_gap": upper-lower,
                         "dual_certificate": dual, "primal_solver_logs": primal_logs, "dual_solver_logs": dual_logs})
    vlo = np.asarray([e["value_lower"] for e in endpoint])
    vhi = np.asarray([e["value_upper"] for e in endpoint])
    mu, primal_logs = primal_regret(model, correlations, vlo)
    dual, dual_logs = optimize_dual(model, correlations, vlo)
    values = np.asarray([payoff(mu, model, r) for r in correlations])
    lower = dual["lower_bound_convex_objective"]
    upper = float(max(vhi-values))
    global_gap = upper-lower
    flow_error = float(np.max(np.abs(model["E"]@mu-model["b"])))
    assert global_gap >= -2e-11 and flow_error < 1e-12
    assert abs(mu.sum()-1) < 1e-12 and mu.min() >= -1e-12
    assert max(e["global_gap"] for e in endpoint) <= CERTIFICATE_TOLERANCE
    assert global_gap <= CERTIFICATE_TOLERANCE
    return {"status": "numerically_certified", "gamma": gamma, "interval": correlations.tolist(),
            "reference_occupancy": model["q"].tolist(), "normalized_proxy": model["reward"].tolist(),
            "orthogonal_density_operator": model["B"].tolist(), "flow_matrix": model["E"].tolist(),
            "flow_rhs": model["b"].tolist(), "endpoint_benchmarks": endpoint,
            "minimax": {"occupancy": mu.tolist(),
                        "policy": (mu.reshape(model["ns"], model["na"])/mu.reshape(model["ns"], model["na"]).sum(1)[:, None]).tolist(),
                        "regret_lower": lower, "regret_upper": upper, "global_gap": global_gap,
                        "endpoint_payoffs": values.tolist(),
                        "selected_endpoint_regret_lower": (vlo-values).tolist(),
                        "selected_endpoint_regret_upper": (vhi-values).tolist(),
                        "dual_certificate": dual, "primal_solver_logs": primal_logs, "dual_solver_logs": dual_logs},
            "feasibility": {"flow_max_abs_error": flow_error, "mass_error": float(abs(mu.sum()-1)),
                            "minimum_occupancy": float(mu.min()), "minimum_reference_occupancy": float(model["q"].min())},
            "certificate_tolerance": CERTIFICATE_TOLERANCE,
            "certificate_scope": "Feasible-primal and repaired norm-ball/flow-dual bounds in floating point. SLSQP status is not a certificate. No interval-arithmetic/rational proof claim.",
            "smoothing_scope": "Continuation only proposes candidates. All saved bounds evaluate the original unsmoothed objective. The per-stage bias bound is scale*tau and no smoothing bias is left in final bounds.",
            "benchmark_error_handling": "Lower benchmark values define the primal search and a valid global lower bound. Upper benchmark values define the reported feasible-policy upper bound, so endpoint solve errors are included.",
            "mathematical_problems": 3, "optimizer_calls": sum(len(e["primal_solver_logs"])+len(e["dual_solver_logs"]) for e in endpoint)+len(primal_logs)+len(dual_logs),
            "actual_environment_samples": 0, "actual_policy_responses": 0, "training_updates": 0}


def main():
    output = HERE / "reference_solver_audit.json"
    if output.exists():
        raise FileExistsError("Existing reference output is preserved.")
    protected = [Path(__file__), PRIOR/"reward_regret_probe.py", PRIOR/"protocol_regret_probe.json",
                 PRIOR/"reward_regret_probe_results.json"]
    hashes = {str(p): sha(p) for p in protected}
    cfg = json.loads((PRIOR/"protocol_regret_probe.json").read_text(encoding="utf-8"))
    reference = solve_reference(cfg["transitions"], cfg["initial_state_probability"], cfg["raw_proxy_reward"])
    model = build_model(cfg["transitions"], cfg["initial_state_probability"], cfg["raw_proxy_reward"], .8)
    menu = np.asarray(list(itertools.product(cfg["policy_action1_probabilities"], repeat=3)))
    mus = np.asarray([policy_occupancy(np.c_[1-p, p], model["P"], model["initial"], .8) for p in menu])
    vals = np.asarray([[payoff(mu, model, r) for r in (.1, .9)] for mu in mus])
    vlo = np.asarray([e["value_lower"] for e in reference["endpoint_benchmarks"]])
    vhi = np.asarray([e["value_upper"] for e in reference["endpoint_benchmarks"]])
    menu_lo = (vlo-vals).max(1)
    menu_hi = (vhi-vals).max(1)
    best = int(np.argmin(menu_hi))
    # Valid feasible-set comparison uses the SAME full-MDP benchmarks.
    assert reference["minimax"]["regret_upper"] <= float(menu_lo.min())+CERTIFICATE_TOLERANCE
    prior_data = json.loads((PRIOR/"reward_regret_probe_results.json").read_text(encoding="utf-8"))
    old = next(c for c in prior_data["cases"] if c["gamma"] == .8 and c["interval"] == [.1, .9])
    reference["finite_menu_comparison"] = {
        "menu_size": len(menu), "same_full_MDP_benchmarks": True,
        "menu_optimum_lower": float(menu_lo.min()), "menu_optimum_upper": float(menu_hi.min()),
        "best_menu_policy_action1": menu[best].tolist(),
        "full_occupancy_optimum_no_worse": True,
        "old_menu_own_benchmark_optimum": old["endpoint_optimum_regret"],
        "menu_own_benchmark_recomputed": float((vals.max(0)-vals).max(1).min()),
        "warning": "Old menu regret also restricts the benchmark policy. Expanding both decision and comparator sets gives no generic ordering; the feasible-set comparison above uses common full-MDP benchmarks."
    }
    # Cross-check projector formula against chi-square and state-action flow.
    errors = []
    for v in mus:
        x, y = statistics(v, model)
        errors.extend([abs(y*y-(np.sum((v-model["q"])**2/model["q"])-x*x)),
                       float(np.max(np.abs(model["E"]@v-model["b"]))), abs(v.sum()-1)])
    assert max(errors) < 1e-11
    assert abs(reference["finite_menu_comparison"]["menu_own_benchmark_recomputed"]-old["endpoint_optimum_regret"]) < 1e-11
    assert all(sha(p) == digest for p, digest in hashes.items())
    reference["source_and_input_hashes"] = hashes
    reference["inputs_unchanged"] = True
    reference["menu_identity_and_flow_max_error"] = max(errors)
    reference["date"] = "2026-10-13"
    reference["scope"] = "Oracle evaluation/reference only; no sampling or learned transition is used. Full occupancy optimization, not a finite menu search."
    output.write_text(json.dumps(reference, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": reference["status"],
                      "endpoint_value_bounds": [[e["value_lower"], e["value_upper"]] for e in reference["endpoint_benchmarks"]],
                      "global_regret_bounds": [reference["minimax"]["regret_lower"], reference["minimax"]["regret_upper"]],
                      "menu_regret_bounds_common_benchmark": [float(menu_lo.min()), float(menu_hi.min())],
                      "optimizer_calls": reference["optimizer_calls"], "samples": 0}, indent=2))


if __name__ == "__main__":
    main()
