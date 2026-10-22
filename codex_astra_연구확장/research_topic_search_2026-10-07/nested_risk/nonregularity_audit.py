"""Bounded contextual-bandit nonregularity witness, analytic then quadrature.

No model fitting or learning. Each epsilon defines a regular parametric
submodel; the sequence demonstrates an unbounded functional derivative for
uniformly bounded observation-score norms in a rich nonparametric model.
"""
from pathlib import Path
from fractions import Fraction as F
from math import sqrt
import hashlib
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent


def main():
    # b(u)=(1-u^2)^2 on [-1,1]. E[h_epsilon(Z1)^2]=1.
    integral_b_squared = sum(F(coef * 2, power + 1)
                             for power, coef in [(0, 1), (2, -4), (4, 6), (6, -4), (8, 1)])
    assert integral_b_squared == F(256, 315)
    amplitude = sqrt(315 / 128)
    c = d = .1
    score_lower, score_upper = F(4, 3), F(100, 63)
    checks, rows = 1, []
    nodes, weights = np.polynomial.legendre.leggauss(100)
    # Observation: Z1,Z2 independent uniform[-1,1], A fair coin,
    # R Bernoulli(.5+cZ1+d(2A-1)Z2). Both action means remain in [.3,.7].
    for epsilon in [1., .25, .0625, .015625, .00390625]:
        bump = lambda x: amplitude / sqrt(epsilon) * (1 - (x / epsilon)**2)**2 if abs(x) <= epsilon else 0.
        h0 = bump(0.)
        norm = quad(lambda u: amplitude**2 * (1-u*u)**4 / 2, -1, 1, epsabs=1e-13)[0]
        assert abs(norm - 1) < 2e-13
        derivative = -d * h0 / (6 * c)
        # Integrate observation Fisher information in scaled bump coordinates.
        fisher = 0.
        for u, wu in zip(nodes, weights):
            z1 = epsilon * u
            factor = amplitude**2 * (1-u*u)**4 / 2
            for z2, wz in zip(nodes, weights):
                m0, m1 = .5 + c*z1 - d*z2, .5 + c*z1 + d*z2
                fisher += wu * wz / 2 * factor * z2*z2 * .5 * (1/(m0*(1-m0)) + 1/(m1*(1-m1)))
        assert float(score_lower) <= fisher <= float(score_upper)
        # Small t keeps the threshold crossing inside the smooth bump and
        # guarantees monotonicity in z1; symmetric task law keeps q=.5.
        relative_step = .001
        t = c * epsilon**1.5 * relative_step / amplitude
        root = brentq(lambda x: c*x - t*bump(x), 0., epsilon, xtol=1e-15)
        # Integrate E[Z2 1{Z2 <= -c Z1/(t h)}] exactly in Z2 first.
        value = d * quad(lambda z1: ((c*z1/(t*bump(z1)))**2 - 1)/4,
                         0., root, epsabs=1e-14)[0]
        numerical_derivative = value / t
        relative_error = abs(numerical_derivative/derivative - 1)
        assert relative_error < 3e-6
        checks += 3
        rows.append(dict(epsilon=epsilon, bump_value_at_boundary=h0,
                         mean_square_bump=norm, observation_score_L2_squared=fisher,
                         analytic_gradient_functional_derivative=derivative,
                         derivative_over_score_norm=derivative/sqrt(fisher),
                         finite_difference_t=t, numerical_derivative=numerical_derivative,
                         relative_difference=relative_error))
    assert abs(rows[-1]['analytic_gradient_functional_derivative']/rows[0]['analytic_gradient_functional_derivative'] - 16) < 1e-12
    checks += 1
    result = {'date': '2026-10-07', 'status': 'passed', 'checks': checks,
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'rows': rows, 'exact_bump_squared_integral': str(integral_b_squared),
              'uniform_score_norm_squared_bounds': [str(score_lower), str(score_upper)],
              'functional': 'At policy theta=0, mu=.5+cZ1, v=(d/2)Z2, alpha=.5. Common action-reward perturbation t h_epsilon(Z1)Z2 keeps v fixed; derivative of the hard task-CVaR policy gradient is -d*h_epsilon(0)/(6c).',
              'conclusion': 'For this bounded Bernoulli contextual-bandit model with a rich conditional-reward nuisance, the gradient functional has no finite-L2 influence function: a bounded observation-score norm can yield an arbitrarily large functional derivative. Hence no regular asymptotically linear root-n estimator exists in that model.',
              'contrast': 'Task-CVaR value has the bounded influence function q-V + I{mu<=q}(R-q)/alpha at this on-policy distribution; the hard-gradient functional is different.',
              'limits': ['This is local semiparametric nonregularity, not a universal finite-sample minimax lower bound or a statement that no pointwise/superefficient estimator can exist.',
                         'The result does not cover a restricted finite-dimensional correctly specified reward model; such a model can admit root-n estimators.',
                         'It does not prohibit root-n gradient estimation when exact task means are given, when task gradients agree along the boundary, or under different observation oracles.',
                         'General necessity/sufficiency of zero conditional boundary variance requires additional regularity and is not established by this one witness.',
                         'The common reward perturbation is local within each fixed-epsilon regular submodel; the permitted neighborhood shrinks with epsilon, which is legitimate for the influence-function contradiction.',
                         'Novelty relative to semiparametric policy-gradient and conditional-risk literature remains unverified.']}
    (HERE / 'nonregularity_results.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps({'status': result['status'], 'checks': checks, 'rows': rows}, indent=2))


if __name__ == '__main__':
    main()
