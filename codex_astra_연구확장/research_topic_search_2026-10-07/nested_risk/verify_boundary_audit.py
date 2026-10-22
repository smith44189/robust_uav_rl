"""Independent reconstruction and paired uncertainty for the boundary pilot.

Does not import the producer's data, OLS, kernel, quantile, or estimator formulas.
Uses Beta(2,2) CDF/PDF representation, QR least squares, and Brent root finding.
Only the verifier and its JSON output are written; all scientific inputs are read.
"""
import ast
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import special
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
CHECKS = 0
MAX_ERROR = 0.0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(condition, label):
    global CHECKS
    CHECKS += 1
    if not bool(condition):
        raise AssertionError(label)


def close(actual, expected, label, atol=5e-8):
    global MAX_ERROR
    a, b = np.asarray(actual), np.asarray(expected)
    check(a.shape == b.shape, label+' shape')
    error = float(np.max(np.abs(a-b))) if a.size else 0.0
    MAX_ERROR = max(MAX_ERROR, error)
    check(np.isfinite(a).all() and np.isfinite(b).all() and error <= atol, f'{label}: {error}')


def cdf_survival(u):
    """Integrated Epanechnikov via transformed symmetric Beta(2,2)."""
    t = np.clip((np.asarray(u)+1)/2, 0, 1)
    return 1-special.betainc(2., 2., t)


def density(u):
    u = np.asarray(u)
    t = (u+1)/2
    return np.where((u > -1) & (u < 1), 3*t*(1-t), 0.)


def observations(count, cfg, rng):
    context = rng.uniform(-1., 1., size=(count, 2))
    design = np.concatenate((np.ones((count, 1)), context), axis=1)
    exact_grad = design @ np.asarray(cfg['gradient_coefficients'])
    actions = rng.integers(0, 2, size=(count, cfg['replications']))
    noise = rng.integers(0, 2, size=actions.shape)*2-1
    rewards = context[:, 0, None] + np.where(actions == 1, 2*exact_grad[:, None], -2*exact_grad[:, None]) + cfg['reward_noise_sigma']*noise
    score_gradient = rewards * (actions-.5)
    return design, np.mean(rewards, axis=1), np.mean(score_gradient, axis=1), context[:, 0], exact_grad


def ols_qr(design, target):
    q, r = np.linalg.qr(design, mode='reduced')
    return np.linalg.solve(r, q.T @ target)


def empirical_hard(value_prediction, sample_gradient, alpha):
    count = int(round(alpha*len(value_prediction)))
    selected = np.argsort(value_prediction, kind='stable')[:count]
    return np.mean(sample_gradient[selected])


def feasible_nonoracle_estimators(prediction, gradient_prediction, observed_return, observed_gradient, h, alpha):
    # Crucially: no true mean or true gradient argument in this function.
    quantile = brentq(lambda eta: np.mean(cdf_survival((prediction-eta)/h))-alpha,
                     float(prediction.min()-h), float(prediction.max()+h), xtol=1e-13, rtol=1e-14)
    u = (prediction-quantile)/h
    w = cdf_survival(u)
    k = density(u)/h
    check(k.sum() > 0, 'positive boundary density')
    center = np.average(gradient_prediction, weights=k)
    plugin = center + np.mean(w*observed_gradient-w*center)/alpha
    residual = observed_return-prediction
    correction = -np.mean(k*gradient_prediction*residual-k*center*residual)/alpha
    return plugin, plugin+correction, abs(w.mean()-alpha)


def paired_bootstrap(corrected, plugin, target, seed, repetitions=5000):
    c2, p2 = (corrected-target)**2, (plugin-target)**2
    diff = c2-p2
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diff), size=(repetitions, len(diff)))
    cm, pm = c2[indices].mean(1), p2[indices].mean(1)
    dm = cm-pm
    ratio = cm/pm
    return {'corrected_mse': float(c2.mean()), 'plugin_mse': float(p2.mean()),
            'paired_mse_difference_corrected_minus_plugin': float(diff.mean()),
            'paired_mse_difference_standard_error': float(diff.std(ddof=1)/np.sqrt(len(diff))),
            'paired_bootstrap_95_mse_difference': np.quantile(dm, [.025, .975]).tolist(),
            'mse_ratio_corrected_over_plugin': float(c2.mean()/p2.mean()),
            'paired_bootstrap_95_mse_ratio': np.quantile(ratio, [.025, .975]).tolist(),
            'paired_datasets': len(diff), 'bootstrap_replicates': repetitions,
            'interpretation': 'Pointwise descriptive paired bootstrap; not multiplicity adjusted, not a bandwidth-selection rule.'}


def analytic_checks(cfg):
    nodes, quadrature = leggauss(80)
    close(np.sum(quadrature*density(nodes)), 1., 'kernel integral', 1e-12)
    close(np.sum(quadrature*nodes*density(nodes)), 0., 'symmetric kernel first moment', 1e-12)
    close(np.sum(quadrature*nodes**2*density(nodes)), 1/5, 'kernel second moment', 1e-12)
    eps = 1e-5
    interior = np.linspace(-.95, .95, 37)
    derivative = (cdf_survival(interior+eps)-cdf_survival(interior-eps))/(2*eps)
    close(derivative, -density(interior), 'weight derivative sign', 1e-9)
    close(cdf_survival(np.asarray([-2., -1., 0., 1., 2.])), np.asarray([1., 1., .5, 0., 0.]), 'weight boundary')
    a, b, c = cfg['gradient_coefficients']
    # Enumerate action/reward-noise atoms: E[R|x,v]=x and E[H|x,v]=g.
    for x, v in [(-.73, .12), (.1, -.9), (.88, .5), (0., 0.)]:
        g = a+b*x+c*v
        rr = np.asarray([x+4*g*(action-.5)+cfg['reward_noise_sigma']*noise for action in [0, 1] for noise in [-1, 1]])
        ss = np.asarray([action-.5 for action in [0, 1] for _ in [-1, 1]])
        close(rr.mean(), x, 'conditional return mean', 1e-14)
        close((rr*ss).mean(), g, 'conditional LR gradient', 1e-14)
    hard_true = a-b/2
    family = []
    # Independent integration: write W_h(x+e*v)=Pr[x <= -e*v-h*Z]
    # for Z with Epanechnikov density, and integrate linear g over x analytically.
    vv, zz = np.meshgrid(nodes, nodes, indexing='ij')
    joint_weight = quadrature[:, None]/2 * (quadrature*density(nodes))[None, :]
    for e in [0., .05, .1, .2, .4]:
        for h in [0., *cfg['bandwidths']]:
            if e+h >= 1:
                continue
            boundary = -e*vv-h*zz
            mass_x = (boundary+1)/2
            moment_x = (boundary**2-1)/4
            plug = np.sum(joint_weight*((a+c*vv)*mass_x+b*moment_x))/.5
            expected_plug = hard_true-c*e/3+b*e*e/6+b*h*h/10
            close(plug, expected_plug, 'analytic perturbation plugin', 1e-12)
            # K_h mass in x is 1/2, residual E[R]-muhat=-e*v.
            g_boundary = a+b*(h*zz-e*vv)+c*vv
            kappa = np.sum(joint_weight*g_boundary)
            close(kappa, a, 'analytic kappa', 1e-12)
            correction = -np.sum(joint_weight*(g_boundary-kappa)*(-e*vv))
            corrected = plug+correction
            expected_corrected = hard_true-b*e*e/6+b*h*h/10
            close(corrected, expected_corrected, 'analytic perturbation correction', 1e-12)
            family.append({'epsilon': e, 'h': h, 'hard_target': hard_true,
                           'soft_target': hard_true+b*h*h/10, 'plugin_population_mean': float(plug),
                           'corrected_population_mean': float(corrected)})
    return {'kernel_integral': 1., 'kernel_second_moment': 1/5,
            'weight_derivative': '-K', 'hard_target': hard_true,
            'soft_target_formula': 'hard_target + gradient_x_coefficient*h^2/10',
            'oracle_nuisance_perturbation_family': family,
            'scope': 'This family assumes ghat equals true g and muhat=x+epsilon*v. It is an algebra check, not the learned-OLS experiment.'}


def main():
    started = time.perf_counter()
    output = HERE/'boundary_empirical_verification.json'
    check(not output.exists(), 'new verification output only')
    input_paths = [HERE/'boundary_protocol_01.json', HERE/'run_boundary_audit.py', HERE/'run_gradient_audit.py',
                   HERE/'boundary_run_01/results.json', HERE/'boundary_run_01/samples.npz']
    hashes = {str(p.relative_to(HERE)): sha(p) for p in input_paths}
    cfg = json.loads(input_paths[0].read_text(encoding='utf-8'))
    raw = json.loads((HERE/'boundary_run_01/results.json').read_text(encoding='utf-8'))
    saved = np.load(HERE/'boundary_run_01/samples.npz')
    check(cfg == raw['protocol'], 'exact protocol snapshot')
    check(cfg['independent_datasets'] == 512, 'all predeclared datasets')
    check(cfg['bandwidths'] == [.05, .1, .2, .4], 'all widths retained')
    theory = analytic_checks(cfg)
    reconstructed = {}
    maximum_mass_error = 0.
    maximum_reconstruction_error = 0.
    maximum_fit_mse_error = 0.
    for ni, count in enumerate(cfg['training_tasks']):
        fit_errors = []
        for ds in range(cfg['independent_datasets']):
            rng = np.random.default_rng(cfg['seed_base']+10000*ni+ds)
            f, r, hobs, true_mu, true_g = observations(count, cfg, rng)
            beta_mu = ols_qr(f, r)
            beta_g = ols_qr(f, hobs)
            fe, re, he, mue, ge = observations(cfg['evaluation_tasks'], cfg, rng)
            pred, gp = fe@beta_mu, fe@beta_g
            fit_errors.append([np.mean((pred-mue)**2), np.mean((gp-ge)**2)])
            vals = {f'n{count}_h0_hard_model_selection': empirical_hard(pred, he, cfg['tail_fraction']),
                    f'n{count}_h0_true_mean_selection_oracle': empirical_hard(mue, he, cfg['tail_fraction'])}
            for width in cfg['bandwidths']:
                plug, corrected, err = feasible_nonoracle_estimators(pred, gp, re, he, width, cfg['tail_fraction'])
                maximum_mass_error = max(maximum_mass_error, err)
                vals[f'n{count}_h{width:g}_soft_model_selection'] = plug
                vals[f'n{count}_h{width:g}_soft_boundary_corrected'] = corrected
            for key, value in vals.items():
                reconstructed.setdefault(key, []).append(value)
        fit_error = float(np.max(np.abs(np.asarray(fit_errors)-saved[f'n{count}_fit_mse'])))
        maximum_fit_mse_error = max(maximum_fit_mse_error, fit_error)
        close(fit_errors, saved[f'n{count}_fit_mse'], f'n{count} independent QR fit errors', 1e-11)
    check(len(raw['rows']) == 30, 'all 30 method/width rows')
    summary_recomputed = []
    for row in raw['rows']:
        value = saved[row['id']]
        check(value.shape == (512,), 'all dataset values retained')
        alternative = np.asarray(reconstructed[row['id']])
        error = float(np.max(np.abs(alternative-value)))
        maximum_reconstruction_error = max(maximum_reconstruction_error, error)
        close(alternative, value, row['id']+' independent data/fit/quantile reconstruction')
        true = theory['hard_target']
        soft_true = true+cfg['gradient_coefficients'][1]*row['h']**2/10
        metrics = {'true_hard_gradient': true, 'true_soft_gradient': soft_true,
                   'mean': float(value.mean()), 'se': float(value.std(ddof=1)/np.sqrt(512)),
                   'bias': float(value.mean()-true), 'variance': float(value.var(ddof=1)),
                   'mse': float(np.mean((value-true)**2)),
                   'mse_to_soft_target': float(np.mean((value-soft_true)**2))}
        for key, expected in metrics.items():
            close(row[key], expected, row['id']+' '+key, 1e-14)
        summary_recomputed.append({'id': row['id'], **metrics})
    comparisons = []
    comparison_id = 0
    for count in cfg['training_tasks']:
        for width in cfg['bandwidths']:
            corrected = saved[f'n{count}_h{width:g}_soft_boundary_corrected']
            soft_plugin = saved[f'n{count}_h{width:g}_soft_model_selection']
            hard_plugin = saved[f'n{count}_h0_hard_model_selection']
            for target_name, target in [('hard_task_cvar_gradient', theory['hard_target']),
                                        ('smoothed_gradient', theory['hard_target']+cfg['gradient_coefficients'][1]*width**2/10)]:
                comparison = {'training_tasks': count, 'h': width, 'target': target_name,
                              'target_value': target, 'same_bandwidth_soft_plugin': paired_bootstrap(corrected, soft_plugin, target, 26107800+comparison_id),
                              'hard_plugin': paired_bootstrap(corrected, hard_plugin, target, 26117800+comparison_id)}
                comparisons.append(comparison)
                comparison_id += 1
    source = (HERE/'run_boundary_audit.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    assignments = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ['beta_mu', 'beta_g', 'pred', 'gp', 'q', 'kappa', 'plug', 'corrected']:
                    assignments[target.id] = {'line': node.lineno, 'expression': ast.unparse(node.value)}
    check(len(assignments) == 8, 'dataflow source assignments present')
    check(all('mue' not in item['expression'] and 'ge' not in item['expression'] for item in assignments.values()),
          'no direct evaluation truth in fitted estimator assignments')
    check(maximum_mass_error < 1e-11, 'independent soft quantile mass')
    check(raw['max_soft_mass_error'] < 1e-8, 'producer soft quantile mass')
    for path in input_paths:
        check(sha(path) == hashes[str(path.relative_to(HERE))], 'input hash unchanged '+path.name)
    result = {'status': 'passed', 'checks': CHECKS, 'maximum_numeric_check_error': MAX_ERROR,
              'maximum_independent_sample_reconstruction_error': maximum_reconstruction_error,
              'maximum_QR_fit_mse_reconstruction_error': maximum_fit_mse_error,
              'maximum_independent_soft_mass_error': maximum_mass_error,
              'dataset_count': 1536, 'independent_datasets_per_n': 512, 'saved_estimator_values_reconstructed': 15360,
              'analytic_checks': theory, 'summaries_recomputed': summary_recomputed,
              'paired_mse_uncertainty_all_widths': comparisons,
              'dataflow_review': {'source_assignments': assignments,
                  'finding': 'Learned means and gradients are fitted on independent nuisance-training tasks. Evaluation rewards/gradient labels enter only final correction/gradient averages. Evaluation contexts enter quantile and kappa; true means/gradients enter fit-MSE diagnostics and explicitly labeled oracle only.',
                  'privilege_limit': 'Correctly specified linear feature basis and observed context includes x; this is a controlled contextual-bandit mechanism study, not a realistic unknown-dynamics RL benchmark.'},
              'budget': {str(n): {'nuisance_training_rollouts': n*cfg['replications'],
                                 'evaluation_rollouts': cfg['evaluation_tasks']*cfg['replications'],
                                 'total_rollouts_per_dataset': (n+cfg['evaluation_tasks'])*cfg['replications']} for n in cfg['training_tasks']},
              'interpretation_limits': ['All four bandwidths reported; no favorable width selected.',
                  'Cross-fitted linear nuisance dataflow does not make the estimator exactly unbiased.',
                  'Corrected MSE improves for some low-n widths but can worsen from boundary variance.',
                  'Pointwise bootstrap intervals do not correct for multiple n/width comparisons.',
                  'No neural-policy training or novelty claim follows from this experiment.'],
              'input_hashes_before_and_after': hashes, 'elapsed_seconds': time.perf_counter()-started}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': result['status'], 'checks': CHECKS, 'max_reconstruction_error': maximum_reconstruction_error,
                      'elapsed_seconds': result['elapsed_seconds'],
                      'hard_target_ratios': [{'n': d['training_tasks'], 'h': d['h'],
                                             'ratio': d['same_bandwidth_soft_plugin']['mse_ratio_corrected_over_plugin'],
                                             'ratio_ci': d['same_bandwidth_soft_plugin']['paired_bootstrap_95_mse_ratio']}
                                            for d in comparisons if d['target']=='hard_task_cvar_gradient']}, indent=2))


if __name__ == '__main__':
    main()
