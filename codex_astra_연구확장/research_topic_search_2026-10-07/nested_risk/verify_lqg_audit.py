"""Independent exact quadratic-Gaussian audit; no audited-source imports."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def exact_quadratic(p, a, b, sw, gain):
    h = p['horizon']
    dim = 1 + 2 * h
    x = np.zeros(dim)
    x[0] = np.sqrt(p['initial_state_variance'])
    dx = np.zeros(dim)
    cost, dcost, score = [np.zeros((dim, dim)) for _ in range(3)]
    for t in range(h):
        eu, ew = np.eye(dim)[1 + 2 * t:3 + 2 * t]
        u = -gain * x + p['action_sigma'] * eu
        du = -x - gain * dx
        cost += p['state_cost'] * np.outer(x, x) + p['action_cost'] * np.outer(u, u)
        dcost += p['state_cost'] * (np.outer(dx, x) + np.outer(x, dx))
        dcost += p['action_cost'] * (np.outer(du, u) + np.outer(u, du))
        score += -(np.outer(x, eu) + np.outer(eu, x)) / (2 * p['action_sigma'])
        x, dx = a * x + b * u + sw * ew, a * dx + b * du
    # For xi~N(0,I), E[(xi'Cxi)(xi'Sxi)]=2tr(CS)+trC trS.
    direct = -np.trace(dcost) / h
    score_expectation = -(2 * np.trace(cost @ score) + np.trace(cost) * np.trace(score)) / h
    return -np.trace(cost) / h, direct, score_expectation


def main():
    paths = [HERE / 'run_lqg_audit.py', HERE / 'run_gradient_audit.py',
             HERE / 'lqg_protocol_01.json', HERE / 'lqg_audit_run_01/results.json',
             HERE / 'lqg_audit_run_01/samples.npz']
    hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    p = json.loads(paths[2].read_text(encoding='utf8'))
    results = json.loads(paths[3].read_text(encoding='utf8'))
    assert results['protocol'] == p
    rng = np.random.default_rng(p['task_seed'])
    task = [rng.uniform(*p[key], p['task_count']) for key in ['a_range', 'b_range', 'process_sigma_range']]
    checks = 1
    for key, values in zip(['a', 'b', 'process_sigma'], task):
        assert np.array_equal(values, results['tasks'][key])
        checks += 1
    truths, wick_errors = {}, []
    for gain in p['gains']:
        exact = np.array([exact_quadratic(p, a, b, sw, gain) for a, b, sw in zip(*task)])
        error = np.max(np.abs(exact[:, 1] - exact[:, 2]))
        assert error < 2e-12
        wick_errors.append(float(error))
        checks += p['task_count']
        k = int(p['task_count'] * p['tail_fraction'])
        truths[gain] = float(exact[np.argsort(exact[:, 0])[:k], 1].mean())
    largest = 0.
    diagnostic = []
    with np.load(paths[-1]) as data:
        for row in results['rows']:
            g, selected = data[row['id']], data[row['id'] + '_selected_true']
            assert len(g) == len(selected) == p['independent_batches']
            true = truths[row['gain']]
            stats = dict(true_gradient=true, mean=g.mean(), se=g.std(ddof=1) / np.sqrt(len(g)),
                         bias=g.mean() - true, ranking_bias=selected.mean() - true,
                         selection_covariance=(g - selected).mean(),
                         covariance_se=(g - selected).std(ddof=1) / np.sqrt(len(g)),
                         mse=np.mean((g - true)**2), variance=g.var(ddof=1))
            for name, value in stats.items():
                error = abs(float(value) - row[name])
                assert error < 2e-11, (row['id'], name, error)
                largest = max(largest, error)
                checks += 1
            checks += 1
            if row['baseline'] == 'oracle_reward_to_go':
                diagnostic.append({k: row[k] for k in ['id', 'true_gradient', 'bias', 'ranking_bias',
                                                       'selection_covariance', 'mse', 'covariance_se']})
    assert hashes == {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    checks += 1
    verdict = {
        'status': 'passed', 'checks': checks, 'max_summary_error': largest,
        'max_exact_derivative_vs_Wick_score_error': max(wick_errors),
        'source_sha256': hashes, 'verifier_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'reward_to_go_diagnostics': diagnostic,
        'review': ['Dynamics, score, return normalization and exact value baselines are consistent.',
                   'Independent Gaussian quadratic-form/Wick calculation verifies the unselected full-return score estimator expectation equals the exact task derivative.',
                   'Oracle initial-value baseline is action-independent conditional on initial state; oracle reward-to-go baseline is measurable before each action. Both are valid before task selection.',
                   'A fixed task pool makes the target its finite empirical task-tail mean, not a continuous task-population CVaR.',
                   'The selected_true quantity isolates membership weighting without score noise. Its difference from the sampled estimate is a covariance diagnostic in expectation; finite observed residuals also include Monte Carlo noise.',
                   'Covariance removal need not improve total error because membership and covariance biases can cancel. This audit does not support a universal LOO improvement.',
                   'MSE includes gradient variance and should accompany signed bias; oracle baselines and task derivatives are privileged diagnostics, not deployable methods.']}
    (HERE / 'lqg_verification_results.json').write_text(json.dumps(verdict, indent=2), encoding='utf8')
    print(json.dumps({k: verdict[k] for k in ['status', 'checks', 'max_summary_error', 'max_exact_derivative_vs_Wick_score_error']}, indent=2))


if __name__ == '__main__':
    main()
