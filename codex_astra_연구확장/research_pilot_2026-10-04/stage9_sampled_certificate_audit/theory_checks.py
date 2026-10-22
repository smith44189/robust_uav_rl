"""Classical fixed-defender attacker certificates: exact analytic audit.

No learning, sample simulation, parameter search, or novelty claim. Finite
counterexamples and conditional certificate arithmetic use Fraction exactly.
Only the display of Hoeffding radii uses floating-point logarithms/square roots.
Run directly to write theory_checks_results.json beside this source file.
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math


CHECKS = []


def check(name, condition):
    CHECKS.append({"name": name, "passed": bool(condition)})
    if not condition:
        raise AssertionError(name)


def dot(a, b):
    return sum((x*y for x, y in zip(a, b)), F(0))


def solve(matrix, vector):
    """Exact Gaussian elimination with rational row pivoting."""
    n = len(vector)
    a = [list(map(F, row)) + [F(vector[i])] for i, row in enumerate(matrix)]
    for j in range(n):
        pivot = next(i for i in range(j, n) if a[i][j])
        a[j], a[pivot] = a[pivot], a[j]
        divisor = a[j][j]
        a[j] = [v/divisor for v in a[j]]
        for i in range(n):
            if i != j:
                multiple = a[i][j]
                a[i] = [u-multiple*v for u, v in zip(a[i], a[j])]
    return tuple(row[-1] for row in a)


def transition_and_reward(r, p, y):
    n = len(r)
    py = tuple(tuple(sum(y[s][b]*p[s][b][t] for b in range(len(y[s])))
                     for t in range(n)) for s in range(n))
    ry = tuple(dot(r[s], y[s]) for s in range(n))
    return py, ry


def evaluate(r, p, y, gamma):
    py, ry = transition_and_reward(r, p, y)
    n = len(r)
    matrix = tuple(tuple(F(s == t)-gamma*py[s][t] for t in range(n)) for s in range(n))
    return solve(matrix, tuple((1-gamma)*v for v in ry))


def backups(r, p, v, gamma):
    return tuple(tuple((1-gamma)*r[s][b]+gamma*dot(p[s][b], v)
                       for b in range(len(r[s]))) for s in range(len(r)))


def optimal(r, p, gamma):
    policies = [tuple(tuple(F(b == a) for b in range(len(r[s]))) for s, a in enumerate(actions))
                for actions in product(*[range(len(row)) for row in r])]
    values = [evaluate(r, p, y, gamma) for y in policies]
    vstar = tuple(max(v[s] for v in values) for s in range(len(r)))
    check("stationary_optimum_exists_" + str(len(CHECKS)), vstar in values)
    return vstar, policies[values.index(vstar)]


def occupancy(p, y, rho, gamma):
    dummy_r = tuple(tuple(F(0) for _ in row) for row in y)
    py, _ = transition_and_reward(dummy_r, p, y)
    n = len(y)
    return solve(tuple(tuple(F(s == t)-gamma*py[t][s] for t in range(n)) for s in range(n)), rho)


def gradient_and_fw(r, p, y, rho, gamma):
    v = evaluate(r, p, y, gamma)
    q = backups(r, p, v, gamma)
    d = occupancy(p, y, rho, gamma)
    g = tuple(tuple(d[s]*q[s][b] for b in range(len(y[s]))) for s in range(len(y)))
    fw = sum(max(g[s])-dot(y[s], g[s]) for s in range(len(y)))
    return g, fw, d, v, q


def projected_mapping(g, y, eta):
    result = []
    for row, policy in zip(g, y):
        assert len(row) == 2
        p0 = min(F(1), max(F(0), policy[0]+eta*(row[0]-row[1])/2))
        result.append(((p0-policy[0])/eta, ((1-p0)-policy[1])/eta))
    return tuple(result)


def interval_certificate(v, y, lower, upper, gamma, reward_width):
    alpha = max(max(row)-v[s] for s, row in enumerate(upper))
    beta = min(dot(y[s], row)-v[s] for s, row in enumerate(lower))
    raw = (alpha-beta)/(1-gamma)
    return {"alpha": alpha, "beta": beta, "raw_upper": raw,
            "gap_upper": min(reward_width, max(F(0), raw))}


def serial(value):
    if isinstance(value, F):
        return {"exact": str(value), "decimal": float(value)}
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    return value


def main():
    root = Path(__file__).resolve().parent
    gamma = F(9, 10)
    rho1 = (F(1),)
    y1 = ((F(1), F(0)),)
    p1 = (((F(1),), (F(1),)),)
    unseen = []
    for label, rewards in [("all_actions_bad", ((F(-1), F(-1)),)),
                           ("unobserved_action_good", ((F(-1), F(1)),))]:
        vy = evaluate(rewards, p1, y1, gamma)
        vstar, _ = optimal(rewards, p1, gamma)
        q = backups(rewards, p1, vy, gamma)
        policy_residual = max(abs(dot(y1[s], q[s])-vy[s]) for s in range(len(vy)))
        optimality_residual = max(max(q[s])-vy[s] for s in range(len(vy)))
        gap = dot(rho1, tuple(a-b for a, b in zip(vstar, vy)))
        check(label + "/observed_action_identical", rewards[0][0] == -1 and p1[0][0] == (F(1),))
        check(label + "/policy_evaluation_residual_zero", policy_residual == 0)
        check(label + "/normalization_factor_is_tight", gap == optimality_residual/(1-gamma))
        unseen.append({"model": label, "reward_means": rewards, "current_policy_value": vy,
                       "optimal_value": vstar, "true_gap": gap,
                       "policy_evaluation_residual": policy_residual,
                       "optimality_residual": optimality_residual,
                       "observed_data": "Every on-policy sample is (state0,action0,reward=-1,next_state0).",
                       "likelihood_of_any_finite_on_policy_dataset": F(1)})
    check("unobserved_action/gaps_0_vs_2", unseen[0]["true_gap"] == 0 and unseen[1]["true_gap"] == 2)

    # Coordination through an unvisited state makes even the TRUE direct-policy
    # projected gradient zero. Positive but tiny coverage yields tiny residuals.
    r2 = ((F(0), F(0)), (F(0), F(1)))
    p2 = (((F(1), F(0)), (F(0), F(1))),
          ((F(0), F(1)), (F(0), F(1))))
    bad_y = ((F(1), F(0)), (F(1), F(0)))
    vstar2, optimal_y2 = optimal(r2, p2, gamma)
    coverage_examples = []
    for kappa in (F(0), F(1, 100), F(1, 10000), F(1, 2)):
        rho = (1-kappa, kappa)
        g, fw, d, v, q = gradient_and_fw(r2, p2, bad_y, rho, gamma)
        mapping = projected_mapping(g, bad_y, F(1))
        mapping_norm_squared = sum(dot(row, row) for row in mapping)
        gap = dot(rho, tuple(a-b for a, b in zip(vstar2, v)))
        residual = max(max(q[s])-v[s] for s in range(2))
        check("coverage/fw_" + str(kappa), fw == kappa)
        check("coverage/mapping_" + str(kappa), mapping_norm_squared == kappa**2/2)
        check("coverage/gap_" + str(kappa), gap == gamma+(1-gamma)*kappa)
        check("coverage/bellman_bound_" + str(kappa), gap <= residual/(1-gamma))
        record = {"rho": rho, "current_y": bad_y, "true_gradient": g, "unnormalized_occupancy": d,
                  "Frank_Wolfe_gap": fw, "projected_mapping_eta": F(1),
                  "projected_mapping_norm_squared": mapping_norm_squared,
                  "true_BR_gap": gap, "true_Bellman_optimality_residual": residual}
        if kappa:
            dstar = occupancy(p2, optimal_y2, rho, gamma)
            mismatch = max(a/b for a, b in zip(dstar, d))
            coarse = fw/((1-gamma)*min(rho))
            check("coverage/mismatch_bound_" + str(kappa), gap <= mismatch*fw)
            check("coverage/coarse_bound_" + str(kappa), gap <= coarse)
            record.update({"optimal_to_current_occupancy_ratio": mismatch,
                           "mismatch_times_FW_bound": mismatch*fw,
                           "rho_min_bound_before_reward_range_cap": coarse})
        else:
            check("coverage/zero_true_projected_gradient_positive_gap", mapping_norm_squared == 0 and gap == gamma)
            record["missing_coverage"] = "State1 is unvisited under current policy; changing both state choices improves return."
        coverage_examples.append(record)

    # Logit stationarity is parameterization-sensitive, even in a fully observed
    # one-state problem with both actions available in the mathematical model.
    softmax_examples = []
    for probability in (F(1, 100), F(1, 10000), F(1, 1000000)):
        y = ((1-probability, probability),)
        r = ((F(0), F(1)),)
        g, fw, d, vy, q = gradient_and_fw(r, p1, y, rho1, gamma)
        logit_derivative = probability*(1-probability)*(g[0][1]-g[0][0])
        direct_mapping = projected_mapping(g, y, F(1, 10))
        direct_mapping_norm_squared = sum(dot(row, row) for row in direct_mapping)
        gap = 1-vy[0]
        check("softmax/value_" + str(probability), vy[0] == probability)
        check("softmax/gradient_" + str(probability), logit_derivative == probability*(1-probability))
        check("softmax/direct_mapping_not_small_" + str(probability), direct_mapping_norm_squared == F(1, 2))
        softmax_examples.append({"good_action_probability": probability, "true_gap": gap,
                                "scalar_logit_derivative": logit_derivative,
                                "direct_policy_projected_mapping_norm_squared": direct_mapping_norm_squared})

    # A deliberately fixed algebraic confidence-envelope example. The centers
    # here are exact backups; the supplied width is an ASSUMPTION for checking
    # the deterministic implication, not a claim about sample size or coverage.
    positive_y = ((F(0), F(1)), (F(1, 10), F(9, 10)))
    positive_rho = (F(1, 2), F(1, 2))
    true_v = evaluate(r2, p2, positive_y, gamma)
    critic = (F(4, 5), F(9, 10))
    centers = backups(r2, p2, critic, gamma)
    half_width = F(1, 1000)
    lower = tuple(tuple(v-half_width for v in row) for row in centers)
    upper = tuple(tuple(v+half_width for v in row) for row in centers)
    cert = interval_certificate(critic, positive_y, lower, upper, gamma, F(1))
    true_gap = dot(positive_rho, tuple(a-b for a, b in zip(vstar2, true_v)))
    check("positive/true_gap", true_gap == F(19, 200))
    check("positive/certificate", cert["gap_upper"] == F(3, 25))
    check("positive/covers_true_gap", true_gap <= cert["gap_upper"] < 1)
    for s in range(2):
        check("positive/optimal_value_upper_" + str(s), vstar2[s] <= critic[s]+cert["alpha"]/(1-gamma))
        check("positive/policy_value_lower_" + str(s), true_v[s] >= critic[s]+cert["beta"]/(1-gamma))
    exact_value_backups = backups(r2, p2, true_v, gamma)
    exact_residual = max(max(row)-true_v[s] for s, row in enumerate(exact_value_backups))
    check("positive/exact_value_residual_bound", exact_residual/(1-gamma) == F(1, 10) and true_gap <= F(1, 10))

    protocol_path = root / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf8"))
    M = len(protocol["games"])*12*len(protocol["per_row_sample_sizes"])
    S, delta = 3, F(1, 20)
    reward_tail_per_row = delta/(2*M)
    transition_tail_per_coordinate = delta/(2*M*S)
    check("confidence/M_240", M == 240)
    check("confidence/total_failure_allocation", M*reward_tail_per_row+M*S*transition_tail_per_coordinate == delta)
    radii = []
    for n in protocol["per_row_sample_sizes"]:
        reward_radius = math.sqrt(2*math.log(4*M/float(delta))/n)
        transition_radius = math.sqrt(math.log(4*M*S/float(delta))/(2*n))
        # Independent evaluation of Hoeffding tails checks range/factor errors.
        reward_tail = 2*math.exp(-n*reward_radius**2/2)
        transition_tail = 2*math.exp(-2*n*transition_radius**2)
        check("confidence/reward_tail_" + str(n), abs(reward_tail-float(reward_tail_per_row)) < 1e-15)
        check("confidence/transition_tail_" + str(n), abs(transition_tail-float(transition_tail_per_coordinate)) < 1e-15)
        radii.append({"n": n, "reward_mean_radius": reward_radius,
                      "transition_coordinate_radius": transition_radius})

    # Shared model comparison: simple common-offset cancellation, not novelty.
    # Known family A_theta (not an unconstrained rectangular reward family).
    shared_model = []
    for theta in (F(3, 10), F(1, 2), F(7, 10)):
        a = ((theta, theta-F(1, 5)), (theta-F(1, 10), theta-F(3, 10)))
        old_risk, new_risk = max(a[0]), max(a[1])
        check("shared_model/constant_difference_" + str(theta), new_risk-old_risk == -F(1, 10))
        shared_model.append({"theta": theta, "A": a, "old_risk": old_risk,
                             "new_risk": new_risk, "difference": new_risk-old_risk})
    independent_upper = F(3, 5)-F(3, 10)
    check("shared_model/independent_interval_inconclusive", independent_upper == F(3, 10))

    upstream = root.parent / "stage8_inexact_attacker_screen" / "games.py"
    result = {
        "status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(Path(__file__).resolve()),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "upstream_games_py_sha256": hashlib.sha256(upstream.read_bytes()).hexdigest(),
        "scope": "Exact finite counterexamples and standard conditional inequalities. No sampled outcomes, attacker training, new theorem, or claim of neural applicability.",
        "arithmetic": "Fractions are exact; decimal values and Hoeffding radius displays use floating point.",
        "notation": {
            "fixed_defender_induced_MDP": "r_x(s,b)=sum_a x(s,a)r(s,a,b); P_x(s,b)=sum_a x(s,a)P(s,a,b)",
            "normalized_value": "V_y=(1-gamma)*(I-gamma*P_xy)^(-1)*r_xy",
            "target_gap": "epsilon_BR=rho^T(V_star-V_y)",
            "Bellman_backup": "B_b(v)=(1-gamma)*r_x(s,b)+gamma*P_x(s,b)^T v",
            "T": "T v=max_b B_b(v)", "T_y": "T_y v=sum_b y(s,b)B_b(v)",
            "occupancy": "d_y^T=rho^T(I-gamma P_xy)^(-1), unnormalized sum_s d_y(s)=1/(1-gamma)"},
        "standard_certificate": {
            "true_value_case": "epsilon_BR <= ||T V_y-V_y||_infinity/(1-gamma). Residual is nonnegative at every state.",
            "approximate_critic_basic": "epsilon_BR <= [||T v-v||_infinity+||T_y v-v||_infinity]/(1-gamma).",
            "interval_case": "If L(s,b)<=B_b(v)(s)<=U(s,b) simultaneously, alpha=max_s(max_b U-v_s), beta=min_s(sum_b y L-v_s), then epsilon_BR <= (alpha-beta)/(1-gamma). Cap by reward range rmax-rmin.",
            "proof": "T v<=v+alpha*1 makes v+alpha/(1-gamma)*1 an optimal-Bellman supersolution; T_y v>=v+beta*1 makes v+beta/(1-gamma)*1 a policy-Bellman subsolution. Monotone contraction gives Vstar below the former and Vy above the latter, so rho cancels v.",
            "normalization_warning": "Normalization bounds value/gap by reward range, but the normalized Bellman residual still divides by (1-gamma). If the residual is instead measured using UNnormalized values/rewards, normalized gap is bounded by that unnormalized residual without another division.",
            "observability_requirement": "Backups must cover every relevant state/action, not only actions sampled by the current attacker. Mean TD/policy-evaluation residual does not bound the Bellman optimality residual.",
            "positive_conditional_example": {"R": r2, "P": p2, "gamma": gamma, "rho": positive_rho,
                "y": positive_y, "true_policy_value": true_v, "critic": critic,
                "backup_lower": lower, "backup_upper": upper,
                "assumed_half_width_not_a_sampling_claim": half_width, "true_gap": true_gap,
                "certificate": cert, "exact_value_residual_bound": exact_residual/(1-gamma)}},
        "unobserved_action_impossibility": {
            "examples": unseen,
            "conclusion": "The two deterministic data-generating models have identical on-policy data laws for every sample count (even indefinitely), but gap is 0 versus 2. Any uniformly valid deterministic upper bound based only on those data must allow 2. Randomized high-probability certificates cannot reject the indistinguishable bad world except within their failure budget.",
            "scope": "This is an identifiability obstruction without coverage, not a lower bound ruling out structured extrapolation, external prior knowledge, or generative querying."},
        "gradient_residual_audit": {
            "true_direct_gradient": "g(s,b)=d_y(s)*B_b(V_y)(s)",
            "Frank_Wolfe_residual": "G_FW=max_z <gradient J(y),z-y>=sum_s d_y(s)*(T V_y-V_y)(s)",
            "coverage_bound": "If all d_y(s)>0, gap <= max_s[d_ystar(s)/d_y(s)]*G_FW. In particular if rho_min>0, gap <= G_FW/[(1-gamma)*rho_min].",
            "projected_mapping_conversion": "For G_eta=(Proj(y+eta*g)-y)/eta on a feasible set of Euclidean diameter D, G_FW<=(D+eta*||g||)*||G_eta||. Thus using a projected residual needs step size, norm/parameterization and coverage factors; it is not itself the BR gap.",
            "conversion_proof": "Projection optimality gives <g-G_eta,z-y_plus><=0; expand <g,z-y> and bound ||z-y_plus||<=D.",
            "exact_examples": coverage_examples,
            "softmax_saturation_examples": softmax_examples,
            "stage8_boundary": "Stage8 uses direct row-simplex policies and uniform full-support rho in a known finite MDP. Therefore the zero-coverage counterexample does not refute the applicable coverage-dependent gradient-domination result there. Neural/logit or incomplete-coverage settings require extra analysis."},
        "statistical_conditions": {
            "parent_protocol_review": "The specified Hoeffding factors and union budget are correct for reward observations in [-1,1], S=3 and M=240, separately for each replicate.",
            "reward_radius": "sqrt(2 log(4M/delta)/n), tail <= delta/(2M)",
            "transition_coordinate_radius": "sqrt(log(4MS/delta)/(2n)), tail <= delta/(2MS)",
            "total_failure_budget": delta, "M": M, "S": S, "display_radii": radii,
            "uniformity": "Confidence is over the entire row means and transition coordinates. Intersect coordinate intervals with probability simplex; optimize p^T v over this set. This event is uniform in any finite critic v and feasible policies x,y, including data-dependent choices from the same sample.",
            "joint_row_mixing": "Compute lower/upper reward-plus-transition backup per (s,a,b), then sum over x(s,a). These bound the induced attacker backup, even though independently optimizing rows may be conservative.",
            "reward_transition_correlation": "Separate union bounds do not require reward and next-state observations to be independent, provided the individual bounded-sample concentration assumptions hold. The parent generator in fact samples them independently.",
            "alternative_holdout": "For critic v chosen independently of fresh held-out transitions, directly concentrate Z=(1-gamma)R+gamma v(S'). Its range length is at most (1-gamma)*(rmax-rmin)+gamma*span(v). Applying a fixed-v bound to v fitted on the same data is not automatically valid.",
            "on_policy_data": "A fixed sample-count concentration statement cannot silently be reused at a data-dependent stopping count. Use uniform-over-prespecified-prefix counts or a confidence sequence; missing rows must keep the full admissible model range. Coverage is quantitative through visited state/action counts.",
            "replicates": "The 0.95 simultaneous model event applies to each replicate across its four games and five sample sizes. It is not a 0.95 event simultaneously across all 30 replicates.",
            "no_new_result": "These are standard finite-model confidence and Bellman contraction arguments. Sample-efficiency improvements require comparison against established policy-certificate/model-based planning methods."},
        "two_defender_extension": {
            "valid_target": "On the common event Mtrue in C, Delta_true=R_xnew(Mtrue)-R_xold(Mtrue) <= sup_{M in C}[R_xnew(M)-R_xold(M)], where each R_x(M) independently optimizes its attacker.",
            "independent_interval_bound": "sup_C R_xnew - inf_C R_xold is valid but can be looser because its extrema need not use the same model.",
            "simple_exact_example": {"known_model_family": "One-state reward matrix A_theta=[[theta,theta-1/5],[theta-1/10,theta-3/10]], theta in [3/10,7/10]; old x=e0, new x=e1.",
                "illustrative_points": shared_model, "joint_difference_upper": -F(1, 10),
                "independent_difference_upper": independent_upper},
            "limitations": "The cancellation requires the known shared-parameter model family. Shared random seeds or a shared dataset alone do not justify coupling otherwise independent reward rows. This common-offset example is algebraically elementary and makes no novelty or scalable optimization claim."},
        "primary_references": [
            {"title": "Agarwal, Kakade, Lee, Mahajan (JMLR 2021), On the Theory of Policy Gradient Methods",
             "url": "https://jmlr.org/papers/v22/19-736.html",
             "relevance": "Direct-policy optimization, distribution mismatch, and parameterization-sensitive stationarity; existing gradient-domination theory."},
            {"title": "Dann, Li, Wei, Brunskill (ICML 2019), Policy Certificates: Towards Accountable Reinforcement Learning",
             "url": "https://proceedings.mlr.press/v97/dann19a.html",
             "relevance": "Pre-existing finite-data policy performance and suboptimality certificates."},
            {"title": "Agarwal, Kakade, Yang (COLT 2020), Model-Based Reinforcement Learning with a Generative Model is Minimax Optimal",
             "url": "https://proceedings.mlr.press/v125/agarwal20b.html",
             "relevance": "Known generative-model planning and data-dependent value/model estimation dependence; generic certification is not new."}
        ],
        "checks": CHECKS, "checks_total": len(CHECKS), "checks_passed": sum(c["passed"] for c in CHECKS),
    }
    output = root / "theory_checks_results.json"
    output.write_text(json.dumps(serial(result), ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print(json.dumps({"status": "completed", "checks": len(CHECKS), "output": str(output),
                      "source_sha256": result["source_sha256"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
