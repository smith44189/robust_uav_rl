"""Independent active-boundary variance reconstruction and selected Monte Carlo.

Read-only producer audit. Kernels/quantiles use Beta CDF and Brent; least squares
uses QR. Two-rollout score moments are obtained by enumerating all 16 atom pairs.
No producer data/estimator function is imported.
"""
import ast
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import special
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
CHECKS = 0
MAX_ERROR = 0.


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(condition, message):
    global CHECKS
    CHECKS += 1
    if not bool(condition):
        raise AssertionError(message)


def close(x, y, message, tolerance=2e-7):
    global MAX_ERROR
    x, y = np.asarray(x), np.asarray(y)
    check(x.shape == y.shape, message+' shape')
    error = float(np.max(np.abs(x-y)))
    MAX_ERROR = max(MAX_ERROR, error)
    check(np.isfinite(x).all() and np.isfinite(y).all() and error <= tolerance, f'{message}: {error}')


def training_data(n, base, rng):
    context = rng.uniform(-1., 1., (n, 2))
    f = np.column_stack((np.ones(n), context))
    g = f @ np.asarray(base['gradient_coefficients'])
    action = rng.integers(0, 2, size=(n, base['replications']))
    noise = 2*rng.integers(0, 2, size=action.shape)-1
    reward = context[:, 0, None]+np.where(action == 1, 2*g[:, None], -2*g[:, None])+base['reward_noise_sigma']*noise
    return f, reward.mean(1), (reward*(action-.5)).mean(1)


def least_squares(f, y):
    q, r = np.linalg.qr(f, mode='reduced')
    return np.linalg.solve(r, q.T@y)


def soft_weight(u):
    return 1-special.betainc(2., 2., np.clip((np.asarray(u)+1)/2, 0, 1))


def epanechnikov(u):
    u = np.asarray(u)
    x = (u+1)/2
    return np.where(np.abs(u) < 1, 3*x*(1-x), 0.)


def hard_mask(value, alpha):
    n = len(value)
    mask = np.zeros(n)
    mask[np.argsort(value, kind='stable')[:round(n*alpha)]] = 1
    return mask


def atoms(mu, gradient, predicted, gradient_predicted, w, k, center, sigma):
    # Columns enumerate action/noise atoms explicitly. Every atom has mass1/4.
    score = np.asarray([-.5, -.5, .5, .5])
    r = mu[:, None]+4*gradient[:, None]*score[None, :]+sigma*np.asarray([-1, 1, -1, 1])[None, :]
    one = w[:, None]*(r*score-center)-k[:, None]*(gradient_predicted-center)[:, None]*(r-predicted[:, None])
    pair = ((one[:, :, None]+one[:, None, :])/2).reshape(len(mu), 16)
    return one, pair, pair.mean(1), np.mean(pair**2, axis=1)


def proposal(scores, fraction):
    q = fraction/len(scores)+(1-fraction)*scores/scores.sum()
    check(np.min(q) >= fraction/len(scores)-1e-15, 'proposal coverage floor')
    close(q.sum(), 1., 'normalized proposal', 1e-12)
    close(np.sum(q/(len(q)*q)), 1., 'importance weights expectation', 1e-12)
    return q


def conditional_variance(mean, second, q, alpha, budget):
    n = len(q)
    # Direct expectation over proposal atoms; not producer's summation notation.
    importance = 1/(n*q)
    zmean = np.sum(q*importance*mean)/alpha
    zsecond = np.sum(q*importance**2*second)/alpha**2
    return float((zsecond-zmean*zmean)/budget)


def mc_check(cell, cfg, index):
    rng = np.random.default_rng(26108800+index)
    repetitions = 4096
    batch_size = 128
    budget = cfg['evaluation_queries']
    q, one, pair, center, alpha = [cell[k] for k in ['q', 'one', 'pair', 'center', 'alpha']]
    n = len(q)
    samples = []
    for _ in range(repetitions//batch_size):
        j = rng.choice(n, size=(batch_size, budget), replace=True, p=q)
        a0 = rng.integers(0, 4, size=j.shape)
        a1 = rng.integers(0, 4, size=j.shape)
        avg = (one[j, a0]+one[j, a1])/2
        estimate = center+np.mean(avg/(n*q[j]), axis=1)/alpha
        samples.extend(estimate)
    samples = np.asarray(samples)
    mean = float(samples.mean())
    variance = float(samples.var(ddof=1))
    truth_mean = cell['mean']
    truth_var = cell['variance']
    # Exact fourth central moment supplies variance-estimator SE, avoiding a
    # Gaussian assumption about a single importance-weighted query.
    z = pair/(n*q[:, None]*alpha)
    zmean = truth_mean-center
    centered_fourth = float(np.sum(q*np.mean((z-zmean)**4, axis=1)))
    query_variance = truth_var*budget
    mean_fourth = (centered_fourth+3*(budget-1)*query_variance**2)/budget**3
    variance_se = np.sqrt(max(0., (mean_fourth-(repetitions-3)/(repetitions-1)*truth_var**2)/repetitions))
    mean_se = np.sqrt(truth_var/repetitions)
    z_mean = (mean-truth_mean)/mean_se
    z_variance = (variance-truth_var)/variance_se
    check(abs(z_mean) < 6, 'MC mean within six exact SE '+cell['id'])
    check(abs(z_variance) < 6, 'MC variance within six exact SE '+cell['id'])
    return {'id': cell['id'], 'independent_mc_repetitions': repetitions, 'context_queries_per_repetition': budget,
            'rollouts_per_query': 2, 'exact_mean': truth_mean, 'mc_mean': mean,
            'exact_variance': truth_var, 'mc_variance': variance,
            'variance_ratio_mc_over_exact': variance/truth_var,
            'mean_standardized_error': float(z_mean), 'variance_standardized_error': float(z_variance),
            'check_scope': 'Selected fixed diagnostic cells, six-SE engineering tolerance; not a population coverage assertion.'}


def paired_ratios(a, b, seed):
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(a), size=(2000, len(a)))
    ratios = a[ix].mean(1)/b[ix].mean(1)
    differences = (a[ix]-b[ix]).mean(1)
    return {'ratio_of_means': float(a.mean()/b.mean()),
            'paired_bootstrap_95_ratio': np.quantile(ratios, [.025, .975]).tolist(),
            'mean_difference': float(np.mean(a-b)),
            'paired_bootstrap_95_difference': np.quantile(differences, [.025, .975]).tolist(),
            'scope': 'Pointwise descriptive, no multiple-comparison correction or bandwidth selection.'}


def main():
    started = time.perf_counter()
    dest = HERE/'active_boundary_verification_results.json'
    check(not dest.exists(), 'new output only')
    paths = [HERE/name for name in ['active_boundary_protocol_01.json', 'boundary_protocol_01.json',
             'run_active_boundary_audit.py', 'run_boundary_audit.py', 'run_gradient_audit.py',
             'active_boundary_run_01/results.json', 'active_boundary_run_01/conditional_moments.npz']]
    hashes = {str(path.relative_to(HERE)): sha(path) for path in paths}
    cfg = json.loads(paths[0].read_text())
    base = json.loads(paths[1].read_text())
    raw = json.loads((HERE/'active_boundary_run_01/results.json').read_text())
    stored = np.load(HERE/'active_boundary_run_01/conditional_moments.npz')
    check(cfg == raw['protocol'], 'protocol snapshot')
    check(cfg['replications_per_query'] == 2, '16-outcome paired moment enumeration applicable')
    reconstructed = {}
    selected_mc = []
    max_mass_error = 0.
    for ni, ntrain in enumerate(cfg['training_tasks']):
        for ds in range(cfg['datasets']):
            rng = np.random.default_rng(cfg['seed_base']+10000*ni+ds)
            f, r, h = training_data(ntrain, base, rng)
            beta, beta_g = least_squares(f, r), least_squares(f, h)
            contexts = rng.uniform(-1., 1., size=(cfg['candidate_pool_size'], 2))
            fe = np.column_stack((np.ones(len(contexts)), contexts))
            predicted, gp = fe@beta, fe@beta_g
            mu, g = contexts[:, 0], fe@np.asarray(base['gradient_coefficients'])
            n = len(mu)
            uniform = np.full(n, 1/n)
            for alpha in cfg['tail_fractions']:
                target = np.mean(g[np.argsort(mu, kind='stable')[:round(n*alpha)]])
                hard = hard_mask(predicted, alpha)
                _, _, mm, ss = atoms(mu, g, predicted, gp, hard, np.zeros(n), 0., base['reward_noise_sigma'])
                expectation = mm.mean()/alpha
                var = conditional_variance(mm, ss, uniform, alpha, cfg['evaluation_queries'])
                ident = f'n{ntrain}_a{alpha:g}_h0_hard_plugin_uniform'
                reconstructed.setdefault(ident, []).append([expectation-target, var, (expectation-target)**2+var])
                for width in cfg['bandwidths']:
                    quantile = brentq(lambda eta: soft_weight((predicted-eta)/width).mean()-alpha,
                                     float(predicted.min()-width), float(predicted.max()+width), xtol=1e-13, rtol=1e-14)
                    u = (predicted-quantile)/width
                    w, k = soft_weight(u), epanechnikov(u)/width
                    max_mass_error = max(max_mass_error, abs(w.mean()-alpha))
                    center = np.average(gp, weights=k)
                    _, _, mm, ss = atoms(mu, g, predicted, gp, w, np.zeros(n), center, base['reward_noise_sigma'])
                    expectation = center+mm.mean()/alpha
                    var = conditional_variance(mm, ss, uniform, alpha, cfg['evaluation_queries'])
                    ident = f'n{ntrain}_a{alpha:g}_h{width:g}_soft_plugin_uniform'
                    reconstructed.setdefault(ident, []).append([expectation-target, var, (expectation-target)**2+var])
                    one, pair, mm, ss = atoms(mu, g, predicted, gp, w, k, center, base['reward_noise_sigma'])
                    expectation = center+mm.mean()/alpha
                    scores = {'uniform': np.ones(n), 'low_value_tail': hard,
                              'boundary_only': k, 'boundary_gradient_contrast': k*np.abs(gp-center)}
                    for sampler, score in scores.items():
                        q = proposal(score, cfg['uniform_proposal_fraction'])
                        var = conditional_variance(mm, ss, q, alpha, cfg['evaluation_queries'])
                        check(var >= -1e-12, 'nonnegative query variance')
                        ident = f'n{ntrain}_a{alpha:g}_h{width:g}_corrected_{sampler}'
                        reconstructed.setdefault(ident, []).append([expectation-target, var, (expectation-target)**2+var])
                        mean_direct = center+np.sum(q*np.mean(pair/(n*q[:, None]), axis=1))/alpha
                        close(mean_direct, expectation, 'proposal-independent conditional mean', 1e-12)
                        selected = ds == 0 and ((ntrain == 128 and alpha == .25 and width == .05) or
                                               (ntrain == 2048 and alpha == .5 and width == .4))
                        if selected:
                            selected_mc.append({'id': ident+'_dataset0', 'q': q.copy(), 'one': one.copy(),
                                                'pair': pair.copy(), 'center': float(center), 'alpha': alpha,
                                                'mean': float(expectation), 'variance': var})
    check(len(reconstructed) == 126, 'all grid rows')
    check(set(reconstructed) == set(stored.files), 'all stored keys reconstructed')
    max_reconstruction_error = 0.
    recomputed_summaries = []
    for row in raw['rows']:
        a = np.asarray(reconstructed[row['id']])
        b = stored[row['id']]
        check(a.shape == (256, 3), 'all256 conditional datasets')
        max_reconstruction_error = max(max_reconstruction_error, float(np.max(np.abs(a-b))))
        close(a, b, row['id']+' independent reconstruction')
        metrics = {'mean_bias': float(b[:, 0].mean()), 'mean_squared_bias': float(np.mean(b[:, 0]**2)),
                   'mean_query_variance': float(b[:, 1].mean()), 'mean_mse': float(b[:, 2].mean()),
                   'se_mse': float(b[:, 2].std(ddof=1)/np.sqrt(len(b)))}
        close(b[:, 2], b[:, 0]**2+b[:, 1], 'MSE decomposition', 1e-14)
        for key, value in metrics.items():
            close(row[key], value, row['id']+' '+key, 1e-14)
        recomputed_summaries.append({'id': row['id'], **metrics})
    comparisons = []
    idx = 0
    for ntrain in cfg['training_tasks']:
        for alpha in cfg['tail_fractions']:
            for width in cfg['bandwidths']:
                stem = f'n{ntrain}_a{alpha:g}_h{width:g}_corrected_'
                contrast = stored[stem+'boundary_gradient_contrast']
                boundary = stored[stem+'boundary_only']
                uniform = stored[stem+'uniform']
                for other in [boundary, uniform, stored[stem+'low_value_tail']]:
                    close(contrast[:, 0], other[:, 0], 'same corrected conditional bias across samplers', 1e-14)
                comparisons.append({'n_train': ntrain, 'alpha': alpha, 'h': width,
                    'contrast_over_boundary_variance': paired_ratios(contrast[:, 1], boundary[:, 1], 2810100+idx),
                    'contrast_over_uniform_variance': paired_ratios(contrast[:, 1], uniform[:, 1], 2811100+idx),
                    'contrast_over_boundary_MSE': paired_ratios(contrast[:, 2], boundary[:, 2], 2812100+idx),
                    'contrast_over_uniform_MSE': paired_ratios(contrast[:, 2], uniform[:, 2], 2813100+idx)})
                idx += 1
    check(len(selected_mc) == 8, 'eight fixed selected MC cells')
    mc_results = [mc_check(cell, cfg, i) for i, cell in enumerate(selected_mc)]
    source = (HERE/'run_active_boundary_audit.py').read_text()
    tree = ast.parse(source)
    dataflow = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ['beta_mu', 'beta_g', 'pred', 'gp', 'hard', 'quant', 'ww', 'kh', 'kp', 'scores', 'qq']:
                    dataflow[target.id] = {'line': node.lineno, 'expression': ast.unparse(node.value)}
    check(len(dataflow) == 11, 'proposal dataflow assignments present')
    for key in ['scores', 'qq']:
        names = {node.id for node in ast.walk(ast.parse(dataflow[key]['expression'], mode='eval')) if isinstance(node, ast.Name)}
        check(not (names & {'mu', 'g', 'mm', 'ss', 'truth'}), 'proposal avoids true outcome oracle '+key)
    for path in paths:
        check(sha(path) == hashes[str(path.relative_to(HERE))], 'input unchanged '+path.name)
    output = {'status': 'passed', 'checks': CHECKS, 'maximum_numeric_check_error': MAX_ERROR,
              'maximum_independent_conditional_moment_reconstruction_error': max_reconstruction_error,
              'maximum_independent_quantile_mass_error': max_mass_error,
              'learned_models_and_candidate_pools_reconstructed': 768, 'grid_rows': 126,
              'dataset_estimator_rows': 32256, 'outcome_atoms_per_two_rollout_query': 16,
              'recomputed_summaries': recomputed_summaries, 'all_width_paired_comparisons': comparisons,
              'selected_Monte_Carlo': mc_results,
              'variance_derivation': 'For pool size N, Z=Fbar/(N q_j alpha). One query draws j~q, then two independent action/noise atoms. E Z=mean_pool E Fbar/alpha; Var(kappa+mean_B Z)=Var(Z)/B. Enumerating16 atom pairs matches mean^2+one-rollout variance/2.',
              'dataflow_review': {'proposal_assignments': dataflow,
                  'finding': 'Sampling probabilities use learned mean/gradient predictions and pool contexts. True means/gradients are used only to evaluate the pool target and exact moments. Query outcomes do not enter proposals.',
                  'coverage': '25% uniform mixing ensures q>=.25/N and all importance weights<=4.',
                  'candidate_pool_cost': '4096 nuisance predictions consume computation but zero environment transitions in the stated resettable-context model.'},
              'budget': {str(n): {'nuisance_rollouts': 2*n, 'evaluation_rollouts_per_arm': 2048,
                                  'total_rollouts_per_arm': 2*n+2048} for n in cfg['training_tasks']},
              'limits': ['Exact conditional query variance and conditional MSE on a finite4096-context pool; outer population task-sampling error is excluded.',
                         'All bandwidths are retained; small-h improvement cannot substitute for comparison with wider-bandwidth uniform baselines.',
                         'Boundary-gradient contrast must be compared against boundary-only sampling; generic importance sampling is established.',
                         'Four-outcome oracle is used to evaluate variance, not available to the sampling algorithm.',
                         'Selected MC validates numerical moments, not learning benefits or statistical novelty.'],
              'input_hashes_before_and_after': hashes, 'elapsed_seconds': time.perf_counter()-started}
    dest.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': output['status'], 'checks': CHECKS, 'max_reconstruction_error': max_reconstruction_error,
                      'elapsed_seconds': output['elapsed_seconds'],
                      'selected_MC_variance_ratios': [r['variance_ratio_mc_over_exact'] for r in mc_results]}, indent=2))


if __name__ == '__main__':
    main()
