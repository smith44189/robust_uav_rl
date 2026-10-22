"""Post-hoc analytic checks, not an additional learning experiment.

Quantifies residual membership bias after independent gradient evaluation.
Uses the population noisy median, so does not purport to measure finite-N
empirical-quantile bias or estimate a practical optimal replication count.
"""
from pathlib import Path
from math import sqrt, exp, pi, erfc
import hashlib
import json
import numpy as np
from scipy.integrate import quad

HERE = Path(__file__).resolve().parent
Phi = lambda x: .5 * erfc(-x / sqrt(2))
phi = lambda x: exp(-x * x / 2) / sqrt(2 * pi)


def main():
    rows = []
    checks = 0
    max_error = 0.
    # Z uniform[-1,1], mu(Z)=Z, estimated mu=Z+Normal(0,1/m).
    # Symmetry makes the noisy population alpha=.5 quantile exactly zero.
    for m in [1, 3, 7, 15, 31, 63, 255]:
        s, a = 1 / sqrt(m), sqrt(m)
        bias_jump = 2 * (Phi(-a) + s * (phi(0) - phi(a)))
        bias_linear = Phi(-a) - s * phi(a) + s * s * (Phi(a) - .5)
        jump_numeric = 2 * quad(lambda z: Phi(-z / s), 0, 1, epsabs=1e-12)[0]
        linear_numeric = 2 * quad(lambda z: z * Phi(-z / s), 0, 1, epsabs=1e-12)[0]
        for analytic, numeric in [(bias_jump, jump_numeric), (bias_linear, linear_numeric)]:
            assert abs(analytic - numeric) < 1e-12
            max_error = max(max_error, abs(analytic - numeric))
            checks += 1
        rows.append({'selection_replicas_m': m,
                     'jump_g_sign_z_true_gradient': -1., 'jump_bias': bias_jump,
                     'jump_bias_times_sqrt_m': bias_jump * sqrt(m),
                     'linear_g_z_true_gradient': -.5, 'linear_bias': bias_linear,
                     'linear_bias_times_m': bias_linear * m})
    assert abs(rows[-1]['jump_bias_times_sqrt_m'] - sqrt(2 / pi)) < 1e-12
    assert abs(rows[-1]['linear_bias_times_m'] - .5) < 1e-12
    checks += 2

    # Deterministic finite-task perturbation lemma, tested exhaustively on a
    # small lattice; this validates algebra, not an asymptotic statistical law.
    means = np.array([-1., -.35, .2, .8])
    k, epsilon = 2, .3
    q = means[k - 1]
    selected_true = set(range(k))
    errors = np.array(np.meshgrid(*[[-epsilon, 0., epsilon]] * 4)).T.reshape(-1, 4)
    for error in errors:
        selected = set(np.argsort(means + error, kind='stable')[:k])
        changed = selected.symmetric_difference(selected_true)
        assert all(abs(means[i] - q) <= 2 * epsilon + 1e-15 for i in changed)
        checks += 1
        for gradients, center, eta, lip in [(means, q, 0., 1.), (np.sign(means), -1., 2., 0.)]:
            diff = abs(np.mean(gradients[list(selected)]) - np.mean(gradients[:k]))
            mass = np.mean(np.abs(means - q) <= 2 * epsilon + 1e-15)
            bound = (eta + 2 * lip * epsilon) * mass / (k / len(means))
            assert diff <= bound + 1e-15
            checks += 1
    result = {'date': '2026-10-07', 'status': 'passed', 'checks': checks,
              'max_quadrature_discrepancy': max_error, 'rows': rows,
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Analytical residual bias, noisy population median and independent gradient evaluation. No new training, policy fitting, grid selection, or finite-N optimality assertion.',
              'finite_task_lemma': 'On max_i |estimated_mu_i-mu_i|<=epsilon, every membership error lies within 2epsilon of q_N=mu_(k). If ||g_i-c||<=eta+L|mu_i-q_N| there, gradient mismatch is <=(eta+2L epsilon)*empirical_boundary_mass(2epsilon)/alpha. Off this event the mismatch is <=2G when ||g_i||<=G.',
              'subgaussian_instantiation': 'm=M-1 independent selection replicas, uniformly sigma-subGaussian returns: epsilon=sigma sqrt(2 log(2N/delta)/m), with failure probability <=delta conditional on task batch. This yields a conditional bias upper bound with an additional 2G delta.',
              'rate_interpretation': 'Regular boundary mass O(epsilon) and nonzero boundary gradient heterogeneity eta permit an O(m^-1/2) bound. Strong local homogeneity eta=0 gives O(m^-1), ignoring logarithms and finite-N boundary counts. Explicit examples verify both exponents.',
              'budget_warning': 'Balancing an assumed 1/sqrt(N) outer stochastic error with 1/sqrt(M) or 1/M yields familiar T^-1/4 or T^-1/3 laws for T=NM. These are scaling heuristics under stated regularity, not a novel allocation theorem; cube-root nested-simulation allocation is classical.'}
    (HERE / 'margin_bias_results.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps({'status': result['status'], 'checks': checks,
                      'max_error': max_error, 'rows': rows}, indent=2))


if __name__ == '__main__':
    main()
