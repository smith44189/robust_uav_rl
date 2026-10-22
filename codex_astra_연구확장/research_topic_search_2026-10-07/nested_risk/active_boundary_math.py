"""Exact finite-pool importance-sampling moment identities, no Monte Carlo.

Known nuisance quantities are mathematical controls. This verifies conditional
variance claims, not the cost of fitting them or a new sampling theorem.
"""
from pathlib import Path
from math import pi
import hashlib
import json
import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent


def proposal(p, coefficient, mixing):
    mass = float(np.sum(p * np.abs(coefficient)))
    if mass == 0:
        return p.copy(), mass
    return mixing * p + (1-mixing) * p * np.abs(coefficient) / mass, mass


def stats(p, q, base, coefficient, residual_mean, residual_variance):
    conditional_mean = base - coefficient * residual_mean
    conditional_second = conditional_mean**2 + coefficient**2 * residual_variance
    mean = float(np.sum(p * conditional_mean))
    second = float(np.sum(p*p / q * conditional_second))
    correction_second = float(np.sum(p*p / q * coefficient**2 * (residual_variance + residual_mean**2)))
    base_second = float(np.sum(p*p / q * base**2))
    return dict(mean=mean, variance=second-mean*mean, second_moment=second,
                correction_second_moment=correction_second, base_second_moment=base_second)


def main():
    n, alpha, mixing, sigma2 = 4096, .5, .5, 1.
    grid = -1 + (np.arange(n)+.5)*2/n
    mu = np.repeat(grid, 2)
    gradient = np.tile([-1., 1.], n)
    p = np.full(len(mu), 1/len(mu))
    rows, checks = [], 0
    for h in [.5, .2, .1, .05, .025]:
        weight = ndtr(-mu/h)
        kernel = np.exp(-.5*(mu/h)**2)/(np.sqrt(2*pi)*h)
        coefficient = kernel * gradient / alpha
        base = weight * gradient / alpha
        q, mass = proposal(p, coefficient, mixing)
        assert abs(q.sum()-1) < 1e-12 and np.min(q/p) >= mixing-1e-12
        passive = stats(p,p,base,coefficient,0.,sigma2)
        active = stats(p,q,base,coefficient,0.,sigma2)
        upper_correction = mass*mass*sigma2/(1-mixing)
        upper_base = float(np.sum(p*base*base))/mixing
        assert active['correction_second_moment'] <= upper_correction + 1e-11
        assert active['base_second_moment'] <= upper_base + 1e-11
        assert active['second_moment'] <= 2*upper_correction+2*upper_base+1e-11
        assert abs(passive['mean']-active['mean']) < 1e-14
        checks += 5
        wrong_q, _ = proposal(p, np.zeros_like(coefficient), mixing)
        wrong_proposal = stats(p,wrong_q,base,coefficient,0.,sigma2)
        assert abs(wrong_proposal['variance']-passive['variance']) < 1e-14
        checks += 1
        rows.append(dict(h=h, kernel_contrast_mass=mass, passive=passive, active=active,
                         wrong_proposal_only=wrong_proposal,
                         correction_second_moment_upper_bound=upper_correction,
                         base_second_moment_upper_bound=upper_base))

    # Mean prediction is wrong in a direction correlated with true gradient.
    # Using the SAME zero gradient nuisance in proposal and correction creates
    # a low-variance but biased result, not a valid robustness certificate.
    h, t = .1, .2
    muhat = mu + t*gradient
    w = ndtr(-muhat/h)
    kernel = np.exp(-.5*(muhat/h)**2)/(np.sqrt(2*pi)*h)
    base = w*gradient/alpha
    c_correct = kernel*gradient/alpha
    q_correct, _ = proposal(p,c_correct,mixing)
    corrected = stats(p,q_correct,base,c_correct,mu-muhat,sigma2)
    c_wrong = np.zeros_like(c_correct)
    q_wrong, _ = proposal(p,c_wrong,mixing)
    wrong_shared_nuisance = stats(p,q_wrong,base,c_wrong,mu-muhat,sigma2)
    assert abs(wrong_shared_nuisance['mean']) > .19
    assert abs(corrected['mean']) < 1e-10
    checks += 2

    # True task means remain continuous on the pool, but a collapsed mean
    # critic predicts a plateau. Proposal mass can now diverge as 1/h.
    plateau = []
    for h in [.2,.1,.05,.025]:
        c_plateau = np.full(len(mu),1/(np.sqrt(2*pi)*h))*gradient/alpha
        q_plateau, mass = proposal(p,c_plateau,mixing)
        s = stats(p,q_plateau,gradient,c_plateau,mu,sigma2)
        assert np.max(np.abs(q_plateau-p)) < 1e-14
        assert abs(mass*h - np.sqrt(2/pi)) < 1e-12
        checks += 2
        plateau.append(dict(h=h, kernel_contrast_mass=mass, stats=s))

    result = {'date':'2026-10-07','status':'passed','checks':checks,
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'finite_pool':{'z1_midpoints':n,'z2_values':[-1,1],'alpha':alpha,
                             'uniform_mixing_weight':mixing,'reward_noise_variance':sigma2},
              'regular_known_nuisance_rows':rows,
              'wrong_shared_nuisance':{'h':h,'mean_error_amplitude':t,
                                       'true_gradient':0.,'corrected_with_true_gradient_nuisance':corrected,
                                       'zero_gradient_nuisance_in_both_proposal_and_correction':wrong_shared_nuisance},
              'collapsed_mean_critic_rows':plateau,
              'identity':'For q_i=lambda*p_i+(1-lambda)*p_i*|c_i|/Z, Z=sum p_i|c_i|, sum p_i^2*c_i^2*E[res_i^2]/q_i <= Z^2*max_i E[res_i^2]/(1-lambda). Base PG second moment is at most E_p[B_i^2]/lambda. q is positive wherever p is.',
              'limits':['This is a standard importance-sampling bound, not a novelty claim.',
                        'O(1) as h shrinks needs uniformly bounded kernel-contrast mass Z and conditional residual moments.',
                        'An incorrect proposal can leave passive variance scaling unchanged.',
                        'Using the same incorrect gradient nuisance can control variance while leaving first-order target bias.',
                        'A collapsed mean critic can make Z scale as 1/h even when true task means are well spread.',
                        'Pilot/nuisance learning, proposal normalization, task generation and task reset costs are not included in these per-query identities.',
                        'Known finite pool normalization targets this pool. Transferring claims to a population requires a separate outer-sampling argument.']}
    # Store the intended negative-case bandwidth (the plateau loop changes h).
    result['wrong_shared_nuisance']['h'] = .1
    (HERE/'active_boundary_math_results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({'status':result['status'],'checks':checks,
                      'regular_variance':[(r['h'],r['passive']['variance'],r['active']['variance']) for r in rows],
                      'wrong_shared_mean':wrong_shared_nuisance['mean']},indent=2))


if __name__=='__main__':
    main()
