"""Independent finite-replication audit. No imports from the audited runner.

Uses saved primary protocol/seeds to reconstruct every per-batch statistic,
plus exact Fraction enumeration of two-task/two-replica examples. The latter
are diagnostic proofs, not new methods or a general unbiased-CVaR claim.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mask(values, k):
    # Independent order statistic implementation; Gaussian primary data have
    # no ties. Exact enumeration below explicitly uses stable task-index ties.
    threshold = np.partition(values, k - 1, axis=1)[:, k - 1]
    result = values <= threshold[:, None]
    assert np.all(result.sum(axis=1) == k), "Unexpected primary rank tie"
    return result


def reconstruct(p):
    rows = {}
    probability = 1.0 / (1.0 + np.exp(-p['theta']))
    case = 0
    for delta in p['deltas']:
        for sigmas in p['noise_pairs']:
            for m in p['replications_per_task']:
                rng = np.random.default_rng(p['seed_base'] + case)
                batches, n = p['independent_batches'], p['trajectories_per_batch'] // m
                k = int(n * p['tail_fraction'])
                z = rng.uniform(-1, 1, (batches, n))
                a = rng.binomial(1, probability, (batches, n, m))
                eps = rng.standard_normal((batches, n, m))
                returns = z[:, :, None] + delta * a + np.where(a == 0, sigmas[0], sigmas[1]) * eps
                mu = z + delta * probability
                all_mask = mask(np.sum(returns, axis=2) / m, k)
                true_mask = mask(mu, k)
                for baseline in p['baselines']:
                    base = np.zeros((batches, n, 1)) if baseline == 'zero' else mu[:, :, None]
                    g = (a - probability) * (returns - base)
                    same = np.sum(all_mask[:, :, None] * g, axis=(1, 2)) / (k * m)
                    oracle = np.sum(true_mask[:, :, None] * g, axis=(1, 2)) / (k * m)
                    left = mask(np.mean(returns[:, :, :m // 2], axis=2), k)
                    right = mask(np.mean(returns[:, :, m // 2:], axis=2), k)
                    split = (np.sum(left[:, :, None] * g[:, :, m // 2:], axis=(1, 2)) +
                             np.sum(right[:, :, None] * g[:, :, :m // 2], axis=(1, 2))) / (k * m)
                    loo = np.zeros(batches)
                    for j in range(m):
                        selection_returns = np.delete(returns, j, axis=2)
                        selected = mask(np.mean(selection_returns, axis=2), k)
                        loo += np.sum(selected * g[:, :, j], axis=1) / (k * m)
                    for method, values in [('same_batch', same), ('population_tail_oracle', oracle),
                                           ('crossfit_twofold', split), ('crossfit_loo', loo)]:
                        ident = f'd{delta:g}_s{sigmas[1]:g}_m{m}_{baseline}_{method}'
                        rows[ident] = values
                case += 1
    return rows


def exact_case(deltas, baseline):
    """Fixed equal-weight tasks z=(-1/2,1/2), alpha=1/2, M=2.

    a=0: R=z; a=1: R=z+delta+2*eps, eps uniform {-1,+1}.
    All randomness including actions enumerated, no stochastic approximation.
    """
    z = (F(-1, 2), F(1, 2))
    p = F(1, 2)
    options = []
    for i in range(2):
        options.append([(F(1, 2), z[i], -p),
                        (F(1, 4), z[i] + deltas[i] - 2, 1 - p),
                        (F(1, 4), z[i] + deltas[i] + 2, 1 - p)])
    mu = tuple(z[i] + deltas[i] / 2 for i in range(2))
    baselines = {'zero': (F(0), F(0)), 'task_mean': mu,
                 'constant_five': (F(5), F(5))}[baseline]
    expected = dict(same_batch=F(0), crossfit=F(0), population_tail=F(0),
                    selected_score=F(0), crossfit_high_task_probability=F(0))
    total = F(0)
    for ids in product(range(3), repeat=4):
        draws = [[options[i][ids[2 * i + j]] for j in range(2)] for i in range(2)]
        probability = F(1)
        for row in draws:
            for prob, _, _ in row:
                probability *= prob
        total += probability
        reward = [[draws[i][j][1] for j in range(2)] for i in range(2)]
        score = [[draws[i][j][2] for j in range(2)] for i in range(2)]
        g = [[(reward[i][j] - baselines[i]) * score[i][j] for j in range(2)] for i in range(2)]
        selected = min(range(2), key=lambda i: (sum(reward[i]), i))
        expected['same_batch'] += probability * sum(g[selected]) / 2
        expected['selected_score'] += probability * sum(score[selected]) / 2
        low = min(range(2), key=lambda i: mu[i])
        expected['population_tail'] += probability * sum(g[low]) / 2
        for held in range(2):
            chosen = min(range(2), key=lambda i: (reward[i][1 - held], i))
            expected['crossfit'] += probability * g[chosen][held] / 2
            expected['crossfit_high_task_probability'] += probability * F(chosen, 2)
    assert total == 1
    expected['true_gradient'] = deltas[min(range(2), key=lambda i: mu[i])] / 4
    return expected


def frac_json(d):
    return {k: {'fraction': str(v), 'float': float(v)} for k, v in d.items()}


def main():
    protocol = HERE / 'protocol_01.json'
    results = HERE / 'gradient_run_01/results.json'
    samples = HERE / 'gradient_run_01/gradient_samples.npz'
    sources = [protocol, results, samples, HERE / 'run_gradient_audit.py']
    before = {str(f): sha(f) for f in sources}
    p = json.loads(protocol.read_text(encoding='utf8'))
    original = json.loads(results.read_text(encoding='utf8'))
    assert original['protocol'] == p
    rebuilt = reconstruct(p)
    discrepancies = []
    checks = 1
    with np.load(samples) as data:
        assert set(data.files) == set(rebuilt)
        checks += 1
        for row in original['rows']:
            key = row['id']
            v = rebuilt[key]
            error = float(np.max(np.abs(v - data[key])))
            assert error <= 2e-13, (key, error)
            checks += 1
            measured = {'mean': np.mean(v), 'se': np.std(v, ddof=1) / np.sqrt(len(v)),
                        'variance': np.var(v, ddof=1), 'bias': np.mean(v) - row['true_gradient']}
            for name, value in measured.items():
                assert abs(float(value) - row[name]) <= 2e-13, (key, name)
                checks += 1
            discrepancies.append(error)
    exact = {}
    for label, deltas in [('common_improvement', (F(1, 5), F(1, 5))),
                          ('heterogeneous_gradient', (F(1, 5), F(4, 5))),
                          ('conflicting_gradient_remaining_reversal', (F(1, 5), F(-4, 5))),
                          ('null_gradient', (F(0), F(0)))]:
        cases = {b: exact_case(deltas, b) for b in ['zero', 'task_mean', 'constant_five']}
        for b, values in cases.items():
            assert values['population_tail'] == values['true_gradient']
            checks += 1
        assert cases['zero']['crossfit'] == cases['task_mean']['crossfit'] == cases['constant_five']['crossfit']
        checks += 1
        if label in ['common_improvement', 'null_gradient']:
            assert cases['zero']['crossfit'] == deltas[0] / 4
            checks += 1
        else:
            assert cases['zero']['crossfit'] != cases['zero']['true_gradient']
            expected = deltas[0] / 4 + (deltas[1] - deltas[0]) / 4 * cases['zero']['crossfit_high_task_probability']
            assert cases['zero']['crossfit'] == expected
            checks += 2
            if label == 'conflicting_gradient_remaining_reversal':
                assert cases['zero']['crossfit'] < 0 < cases['zero']['true_gradient']
                checks += 1
        if label == 'common_improvement':
            assert cases['zero']['same_batch'] < 0 < cases['zero']['true_gradient']
            assert cases['task_mean']['same_batch'] < 0
            checks += 2
        assert cases['constant_five']['same_batch'] == cases['zero']['same_batch'] - 5 * cases['zero']['selected_score']
        checks += 1
        exact[label] = {b: frac_json(values) for b, values in cases.items()}
    after = {str(f): sha(f) for f in sources}
    assert before == after
    checks += 1
    result = {'status': 'passed', 'checks': checks,
              'sample_array_count': len(rebuilt), 'samples_per_array': p['independent_batches'],
              'max_reconstruction_error': max(discrepancies), 'tolerance': 2e-13,
              'source_sha256': before, 'verifier_sha256': sha(Path(__file__)),
              'exact_examples': exact,
              'conditional_identity': 'Given all tasks and all selection replicas, held-out PG expectation is g(z_i), and action-independent baselines measurable before the held-out action have zero expected score term. Thus E[LOO | selection] = sum_i I_i g(z_i)/(alpha*N). This equals g0 if every g(z_i)=g0; otherwise noisy task weights remain.',
              'common_direction_corollary': 'If d^T g(z_i) >= gamma for every task, fixed-cardinality selection implies d^T E[LOO] >= gamma. This is a direct consequence of independent held-out gradients and nonnegative weights, not a new optimization theorem.',
              'caveats': ['Exact examples use two fixed equally weighted tasks, M=2, alpha=1/2 and bounded three-outcome trajectories; stable task-index tie handling is explicit.',
                          'The same-batch toy is an estimator mechanism audit, not a reproduction of a complete meta-RL training pipeline.',
                          'LOO folds are dependent; uncertainty across independent complete batches is used, never folds as independent replicates.',
                          'Population theorem remains valid. Finite-M selection covariance and task misclassification are different errors.',
                          'With conflicting task gradients, the exact additional example shows even cross-fitting can reverse the target CVaR gradient through residual task misclassification alone.',
                          'Baseline invariance is in expectation, not equality of individual sampled gradients.',
                          'Generic sample splitting/cross-fitting and nested stochastic-gradient bias are prior knowledge.']}
    (HERE / 'verification_results.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps({'status': result['status'], 'checks': checks, 'max_error': max(discrepancies),
                      'exact_common_improvement': exact['common_improvement'],
                      'exact_heterogeneous': exact['heterogeneous_gradient']['zero']}, indent=2))


if __name__ == '__main__':
    main()
