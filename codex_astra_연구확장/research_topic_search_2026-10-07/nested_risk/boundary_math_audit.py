"""Independent Gaussian boundary-orthogonalization math, no training."""
from pathlib import Path
from math import sqrt, exp, pi, erfc, asin
import hashlib
import json
from scipy.integrate import quad

HERE = Path(__file__).resolve().parent
phi = lambda x: exp(-x * x / 2) / sqrt(2 * pi)
Phi = lambda x: .5 * erfc(-x / sqrt(2))


def main():
    pp = HERE / 'boundary_math_protocol.json'
    p = json.loads(pp.read_text(encoding='utf8'))
    protocol_hash = hashlib.sha256(pp.read_bytes()).hexdigest()
    c = sqrt(2 / pi)
    rows, variance_rows = [], []
    errors, checks = [], 0
    for h in p['h_values']:
        for t in p['t_values']:
            variance_w = 1 + t * t
            density = lambda w: phi(w / sqrt(variance_w)) / sqrt(variance_w)
            ez2_given_w = lambda w: 1 / variance_w + t * t * w * w / (variance_w**2)
            kernel = lambda w: phi(w / h) / h
            numeric_hard = 2 * quad(lambda w: t * w / variance_w * density(w), -float('inf'), 0, epsabs=1e-12)[0]
            numeric_smooth = 2 * quad(lambda w: Phi(-w / h) * t * w / variance_w * density(w), -float('inf'), float('inf'), epsabs=1e-12)[0]
            numeric_correction = 2 * t * quad(lambda w: kernel(w) * ez2_given_w(w) * density(w), -float('inf'), float('inf'), epsabs=1e-12)[0]
            hard = -c * t / sqrt(variance_w)
            smooth = -c * t / sqrt(variance_w + h * h)
            correction = c * t * (1 + h * h) / (variance_w + h * h)**1.5
            smooth_corrected = -c * t**3 / (variance_w + h * h)**1.5
            for lhs, rhs in [(numeric_hard, hard), (numeric_smooth, smooth),
                             (numeric_correction, correction),
                             (smooth + correction, smooth_corrected)]:
                error = abs(lhs - rhs)
                assert error < 2e-11, (h, t, lhs, rhs)
                errors.append(error)
                checks += 1
            rows.append(dict(h=h, mean_error_amplitude=t, true_hard_gradient=0., true_smooth_gradient=0.,
                             hard_naive=hard, hard_corrected=hard + correction,
                             smooth_naive=smooth, smooth_corrected=smooth_corrected,
                             correction=correction,
                             hard_corrected_first_derivative_at_zero=-c + c / sqrt(1 + h*h),
                             smooth_corrected_first_derivative_at_zero=0.))
        sigma = p['reward_noise_sigma']
        base_variance = 1 + 2 / pi * asin(1 / (1 + h * h))
        correction_variance = 2 * sigma**2 / (pi * h * sqrt(h*h + 2))
        numeric_base = 4 * quad(lambda z: Phi(-z/h)**2 * phi(z), -float('inf'), float('inf'), epsabs=1e-12)[0]
        numeric_corrector = 4 * sigma**2 * quad(lambda z: (phi(z/h)/h)**2 * phi(z), -float('inf'), float('inf'), epsabs=1e-12)[0]
        for lhs, rhs in [(base_variance, numeric_base), (correction_variance, numeric_corrector)]:
            error = abs(lhs - rhs)
            assert error < 2e-10
            errors.append(error)
            checks += 1
        variance_rows.append(dict(h=h, at_true_nuisance_t=0, reward_noise_sigma=sigma,
                                  naive_variance=base_variance,
                                  extra_corrector_variance=correction_variance,
                                  corrected_variance=base_variance + correction_variance,
                                  ratio=(base_variance + correction_variance)/base_variance))
    assert hashlib.sha256(pp.read_bytes()).hexdigest() == protocol_hash
    checks += 1
    result = {'status': 'passed', 'checks': checks, 'max_quadrature_error': max(errors),
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'protocol_sha256': protocol_hash, 'rows': rows, 'variance_rows': variance_rows,
              'moment': 'kappa + [w_h(muhat,qhat)*(Vobs-kappa) - K_h(muhat-qhat)*(vhat-kappa)*(R-muhat)]/alpha',
              'regularity': 'Fixed target policy; independent task covariates and conditionally unbiased paired R,Vobs; cross-fitted nuisance functions; differentiable positive-density quantile; enough integrability for differentiation. No independence between R and Vobs within the held-out observation is required.',
              'verdict': 'Analytic cancellation verified, but correction increases variance even with perfect nuisances in this controlled example. This is not evidence of an efficient or novel RL algorithm.'}
    (HERE / 'boundary_math_results.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps({'status': result['status'], 'checks': checks, 'max_error': max(errors),
                      'variance_rows': variance_rows}, indent=2))


if __name__ == '__main__':
    main()
