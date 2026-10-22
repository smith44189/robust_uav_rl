"""Elementary screening example, not a new theorem or a learning experiment.

One state, actions 0/1, reward a, self-transition, Bernoulli sigmoid(theta).
An action-constant functional-critic perturbation vanishes uniformly in value
while its policy derivative stays wrong. Correct occupancy PG cancels it.
No previous research source or result is imported or modified.
"""
from pathlib import Path
import hashlib
import json
import math


def main():
    gamma = 0.9
    theta = 0.0
    p = 1.0 / (1.0 + math.exp(-theta))
    dp = p * (1.0 - p)
    true_gradient = dp / (1.0 - gamma)
    rows = []
    checks = 0
    for epsilon in (0.1, 0.01, 0.001, 0.0001):
        # h(theta)=-epsilon*sin(4*theta/epsilon), Qhat(a)=Q(a)+h.
        h = -epsilon * math.sin(4.0 * theta / epsilon)
        dh = -4.0 * math.cos(4.0 * theta / epsilon)
        q = [a + gamma * p / (1.0 - gamma) for a in (0.0, 1.0)]
        qhat = [qa + h for qa in q]
        functional_gradient = true_gradient + dh
        correct_occupancy_gradient = dp * (qhat[1] - qhat[0]) / (1.0 - gamma)
        differentiated_residual = (1.0 - gamma) * dh
        for ok in (functional_gradient < 0 < true_gradient,
                   abs(correct_occupancy_gradient - true_gradient) < 1e-12,
                   abs(differentiated_residual) > 0.39,
                   abs(h) <= epsilon,
                   abs(dh) <= 4.0):
            assert ok
            checks += 1
        rows.append({
            "epsilon": epsilon,
            "uniform_value_error_upper_bound": epsilon,
            "uniform_bellman_residual_upper_bound": (1-gamma)*epsilon,
            "true_policy_gradient_at_zero": true_gradient,
            "functional_critic_gradient_at_zero": functional_gradient,
            "correct_occupancy_policy_gradient_at_zero": correct_occupancy_gradient,
            "differentiated_residual_at_zero": differentiated_residual,
            "interpretation": "Derivative error persists; correct classical PG already cancels this action-constant perturbation."
        })
    result = {
        "status": "passed", "checks": checks,
        "model": "one-state discounted two-action MDP, reward a, sigmoid policy",
        "gamma": gamma, "theta_evaluated": theta,
        "construction": "Qhat=Q-epsilon*sin(4*theta/epsilon)",
        "scope": "Analytic mechanism screen only; no learned critic, new theorem, or finite-sample performance claim.",
        "does_not_contradict": "Functional Critic Theorem 3.2 explicitly retains gradient bias b(theta).",
        "novelty_implication": "This example alone cannot support a new algorithm claim; occupancy-corrected PG handles it and gradient Bellman critics already exist.",
        "rows": rows,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }
    output = Path(__file__).with_name("critic_derivative_probe_results.json")
    if output.exists():
        raise FileExistsError("Preserving prior probe results: choose a new output explicitly.")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "checks": checks, "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
