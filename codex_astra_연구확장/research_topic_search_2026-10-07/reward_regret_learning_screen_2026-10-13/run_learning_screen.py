"""Unknown-MDP shared-statistic finite-menu regret selection screen.

All allocations are fixed-budget heuristics. True models are used only by the
generative sampler and evaluation. This is not a new pure-exploration theorem.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def occupancies(transition, policies, initial, gamma):
    policy = np.stack([1-policies, policies], axis=-1)
    matrix = np.einsum('psa,san->psn', policy, transition)
    lhs = np.eye(len(initial))[None, :, :] - gamma*matrix.transpose(0, 2, 1)
    rhs = np.broadcast_to((1-gamma)*initial, (len(policy), len(initial)))
    states = np.linalg.solve(lhs, rhs[..., None])[..., 0]
    return (states[..., None]*policy).reshape(len(policy), -1)


def coordinates(transition, public):
    ref = occupancies(transition, public['ref_policy'], public['initial'], public['gamma'])[0]
    mus = occupancies(transition, public['menu'], public['initial'], public['gamma'])
    raw = public['raw']
    mean = ref@raw
    variance = ref@((raw-mean)**2)
    if min(ref) <= 0 or variance <= 0:
        raise ValueError('Full reference support and positive proxy variance are required')
    reward = (raw-mean)/np.sqrt(variance)
    x = mus@reward
    v = np.sqrt(ref)*reward
    z = (mus-ref)/np.sqrt(ref)
    y = np.linalg.norm(z-(z@v)[:, None]*v, axis=1)
    return x, y, ref, variance, mus


def endpoint_model(transition, public):
    x, y, ref, variance, mus = coordinates(transition, public)
    rs = public['ends']
    utilities = x[:, None]*rs - y[:, None]*np.sqrt(1-rs**2)
    benchmarks = utilities.max(axis=0)
    objective = (benchmarks[None, :]-utilities).max(axis=1)
    return {'x': x, 'y': y, 'ref': ref, 'variance': variance, 'mus': mus,
            'F': utilities, 'B': benchmarks, 'h': objective, 'best': int(np.argmin(objective))}


def continuum_regrets(x, y, interval):
    """Exact max over all policy-pair stationary points and the two endpoints."""
    low, high = interval
    a = x[None, :]-x[:, None]
    b = y[:, None]-y[None, :]
    pair = np.maximum(low*a+np.sqrt(1-low**2)*b, high*a+np.sqrt(1-high**2)*b)
    norm = np.hypot(a, b)
    critical = np.divide(a, norm, out=np.zeros_like(a), where=norm > 0)
    inside = (a > 0) & (b > 0) & (critical >= low) & (critical <= high)
    pair = np.maximum(pair, np.where(inside, norm, -np.inf))
    return pair.max(axis=1)


def select_dense(model, public, points):
    rs = np.linspace(public['ends'][0], public['ends'][1], points)
    values = model['x'][:, None]*rs-model['y'][:, None]*np.sqrt(1-rs**2)
    regret = values.max(axis=0)[None, :]-values
    return int(np.argmin(regret.max(axis=1))), float(regret.max(axis=1).min())


def gradient_variance(grad, probabilities):
    # grad rows have arbitrary additive constants. The categorical variance
    # is invariant to those constants, including the anchor derivative0.
    shape = (len(probabilities),)+(1,)*(grad.ndim-2)+(probabilities.shape[-1],)
    p = probabilities.reshape(shape)
    return np.maximum(0., (p*grad*grad).sum(axis=-1)-(p*grad).sum(axis=-1)**2)


def sampling_scores(transition, count, batch, model, public, method, cfg):
    rows = transition.reshape(-1, transition.shape[-1])
    if method == 'model_variance_plugin':
        return (1-(rows*rows).sum(axis=1))/(count*(count+batch)), 0
    # Central differences use only the estimated model. Directions preserve
    # each categorical row sum. Kinks are not assumed differentiable, and
    # these scores are not confidence radii or certified stopping rules.
    nrows, nstates = rows.shape
    nf = len(public['menu'])
    fgrad = np.zeros((nrows, nf, 2, nstates))
    hgrad = np.zeros((nrows, nf, nstates))
    for row in range(nrows):
        for nxt in range(nstates-1):
            step = min(cfg['finite_difference_step_cap'], rows[row, nxt]/4, rows[row, -1]/4)
            plus, minus = transition.copy(), transition.copy()
            plus.reshape(nrows, nstates)[row, nxt] += step
            plus.reshape(nrows, nstates)[row, -1] -= step
            minus.reshape(nrows, nstates)[row, nxt] -= step
            minus.reshape(nrows, nstates)[row, -1] += step
            a, b = endpoint_model(plus, public), endpoint_model(minus, public)
            fgrad[row, :, :, nxt] = (a['F']-b['F'])/(2*step)
            hgrad[row, :, nxt] = (a['h']-b['h'])/(2*step)
    if method == 'value_sensitive_plugin':
        variances = gradient_variance(fgrad, rows).max(axis=(1, 2))
    elif method == 'decision_sensitive_plugin':
        contrast = hgrad-hgrad[:, [model['best']], :]
        gaps = model['h']-model['h'][model['best']]
        variances = (gradient_variance(contrast, rows)/(gaps[None, :]+cfg['contrast_gap_regularizer'])**2).max(axis=1)
    else:
        raise ValueError(method)
    return variances/(count*(count+batch)), 2*nrows*(nstates-1)


class Streams:
    def __init__(self, transition, seed, cap):
        self.__truth = transition.reshape(-1, transition.shape[-1])
        self.rng = [np.random.default_rng(np.random.SeedSequence([seed, row])) for row in range(len(self.__truth))]
        self.generated = np.zeros(len(self.__truth), dtype=int)
        self.cumulative = np.zeros((len(self.__truth), cap+1, transition.shape[-1]), dtype=np.int32)

    def counts(self, wanted):
        for row, n in enumerate(wanted):
            old = int(self.generated[row])
            if n > old:
                u = self.rng[row].random(int(n-old))
                outcome = np.searchsorted(np.cumsum(self.__truth[row]), u, side='right')
                onehot = outcome[:, None] == np.arange(self.__truth.shape[-1])[None, :]
                self.cumulative[row, old+1:n+1] = self.cumulative[row, old]+np.cumsum(onehot, axis=0)
                self.generated[row] = n
        return self.cumulative[np.arange(len(wanted)), wanted].astype(float)


def estimate(streams, count, cfg):
    observations = streams.counts(count)
    alpha = cfg['dirichlet_pseudocount_per_successor']
    estimated = (observations+alpha)/(count[:, None]+observations.shape[-1]*alpha)
    return estimated.reshape(-1, 2, observations.shape[-1])


def run_arm(streams, public, truth, method, seed, cfg):
    count = np.full(public['nrows'], cfg['initial_samples_per_row'], dtype=int)
    records = []
    start = time.perf_counter()
    model_evals, allocation_steps = 0, 0
    for checkpoint, budget in enumerate(cfg['budgets']):
        if checkpoint:
            amount = (budget-cfg['budgets'][checkpoint-1])//cfg['allocations_per_budget_extension']
            assert amount*cfg['allocations_per_budget_extension'] == budget-int(count.sum())
            while count.sum() < budget:
                if method in ['uniform_plugin', 'dense_uniform_plugin']:
                    row = int(np.argmin(count))
                elif allocation_steps % cfg['every_nth_batch_is_least_sampled_row'] == 0:
                    row = int(np.argmin(count))
                else:
                    phat = estimate(streams, count, cfg)
                    if method == 'model_variance_plugin':
                        model = None
                    else:
                        model = endpoint_model(phat, public)
                        model_evals += 1
                    scores, calls = sampling_scores(phat, count, amount, model, public, method, cfg)
                    model_evals += calls
                    row = int(np.argmax(scores)) if max(scores) > 0 else int(np.argmin(count))
                count[row] += amount
                allocation_steps += 1
        phat = estimate(streams, count, cfg)
        model = endpoint_model(phat, public)
        model_evals += 1
        selected = model['best']
        if method == 'dense_uniform_plugin':
            selected, dense_optimum = select_dense(model, public, cfg['dense_grid_points'])
            assert abs(dense_optimum-model['h'].min()) < 1e-10
            assert abs(continuum_regrets(model['x'], model['y'], public['ends'])[selected]-model['h'].min()) < 1e-10
        true_regret = truth['regrets'][selected]
        gap = true_regret-truth['optimum']
        true_contrast = truth['regrets']-truth['regrets'][selected]
        estimated_continuum = continuum_regrets(model['x'], model['y'], public['ends'])
        estimated_contrast = estimated_continuum-estimated_continuum[selected]
        records.append({'case': public['name'], 'method': method, 'seed': seed, 'budget': budget,
                        'selected_policy_index': selected, 'selected_action1_probabilities': public['menu'][selected].tolist(),
                        'true_continuum_regret': float(true_regret), 'true_menu_optimum': float(truth['optimum']),
                        'excess_regret': float(max(0., gap)), 'selected_menu_optimal': bool(gap < 1e-10),
                        'estimated_endpoint_regret': float(model['h'][selected]),
                        'counts': count.tolist(), 'ref_estimate': model['ref'].tolist(),
                        'q_l1_error': float(np.abs(model['ref']-truth['model']['ref']).sum()),
                        'maximum_endpoint_utility_error': float(np.abs(model['F']-truth['model']['F']).max()),
                        'maximum_continuum_contrast_error': float(np.abs(estimated_contrast-true_contrast).max()),
                        'model_evaluations_so_far': model_evals, 'allocation_steps': allocation_steps,
                        'wall_seconds_so_far_shared_sampler': time.perf_counter()-start})
    return records


def create_cases(cfg):
    base = np.asarray(cfg['base_transitions'])
    menu = np.asarray(list(itertools.product(cfg['policy_action1_probabilities'], repeat=3)))
    cases = []
    for item in cfg['cases']:
        kind = item['transitions']
        if isinstance(kind, str):
            if kind == 'base':
                transition = base.copy()
            elif kind == 'within_state_action_contrast_quarter':
                mid = base.mean(axis=1, keepdims=True)
                transition = mid+0.25*(base-mid)
            else:
                raise ValueError(kind)
        else:
            transition = np.asarray(kind)
        public = {'name': item['name'], 'gamma': item['discount'], 'initial': np.asarray(cfg['initial_state_probability']),
                  'raw': np.asarray(cfg['raw_proxy_reward']).ravel(), 'menu': menu,
                  'ref_policy': np.full((1, 3), cfg['reference_action1_probability']),
                  'ends': np.asarray(cfg['correlation_interval']), 'nrows': transition.shape[0]*transition.shape[1]}
        model = endpoint_model(transition, public)
        regret = continuum_regrets(model['x'], model['y'], public['ends'])
        assert abs(regret.min()-model['h'].min()) < 1e-11
        assert abs(regret[model['best']]-regret.min()) < 1e-11
        truth = {'model': model, 'regrets': regret, 'optimum': float(regret.min())}
        cases.append((public, transition, truth))
    return cases


def job(payload):
    cfg, public, transition, truth, seed, out = payload
    streams = Streams(transition, seed, max(cfg['budgets']))
    results = []
    for method in cfg['methods']:
        results.extend(run_arm(streams, public, truth, method, seed, cfg))
    physical = int(streams.generated.sum())
    logical = len(cfg['methods'])*max(cfg['budgets'])
    folder = Path(out)/'cases'/public['name']
    folder.mkdir(parents=True, exist_ok=True)
    result = {'rows': results, 'unique_generated_transitions': physical,
              'logical_transition_charges_final_arms': logical, 'generated_per_row': streams.generated.tolist()}
    write(folder/f'seed_{seed}.json', result)
    return result


def main():
    cfg = json.loads((HERE/'protocol_learning.json').read_text(encoding='utf-8'))
    out = HERE/'run_01'
    out.mkdir(exist_ok=False)
    hashes = {name: sha(HERE/name) for name in ['protocol_learning.json', 'run_learning_screen.py']}
    cases = create_cases(cfg)
    references = [{'case': public['name'], 'transition': transition.tolist(), 'gamma': public['gamma'],
                   'true_ref_occupancy': truth['model']['ref'].tolist(), 'true_menu_optimum': truth['optimum'],
                   'true_regrets': truth['regrets'].tolist(), 'true_menu_optimal_indices': np.flatnonzero(np.abs(truth['regrets']-truth['optimum']) < 1e-10).tolist()}
                  for public, transition, truth in cases]
    write(out/'references.json', references)
    write(out/'provenance.json', {'source_hashes': hashes, 'protocol_frozen_before_sampling': True,
                                 'no_oracle_reference_geometry_supplied_to_learner': True,
                                 'training': False, 'GPU': False, 'sampling_unit': 'one next-state transition requested at a selected observed state-action row'})
    payloads = [(cfg, public, transition, truth, cfg['seed_base']+seed, str(out))
                for public, transition, truth in cases for seed in range(cfg['seeds'])]
    started = time.perf_counter()
    all_results = []
    write(out/'status.json', {'status': 'running', 'completed': 0, 'total': len(payloads)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
        futures = [pool.submit(job, item) for item in payloads]
        for future in concurrent.futures.as_completed(futures):
            all_results.append(future.result())
            if len(all_results) % 16 == 0:
                status = {'status': 'running', 'completed': len(all_results), 'total': len(payloads),
                          'elapsed_seconds': time.perf_counter()-started}
                write(out/'status.json', status)
                print(json.dumps(status), flush=True)
    assert all(sha(HERE/name) == digest for name, digest in hashes.items())
    result = {'status': 'completed', 'rows': sorted([row for result in all_results for row in result['rows']],
                                                   key=lambda row: (row['case'], row['method'], row['seed'], row['budget'])),
              'unique_generated_transitions': sum(r['unique_generated_transitions'] for r in all_results),
              'logical_transition_charges_final_arms': sum(r['logical_transition_charges_final_arms'] for r in all_results),
              'logical_checkpoint_charges_are_not_additional_samples': True,
              'runtime_seconds': time.perf_counter()-started, 'source_hashes_unchanged': True}
    write(out/'results.json', result)
    write(out/'status.json', {'status': 'completed', 'completed': len(payloads), 'total': len(payloads),
                             'elapsed_seconds': result['runtime_seconds']})
    print(json.dumps({key: result[key] for key in ['status', 'unique_generated_transitions', 'logical_transition_charges_final_arms', 'runtime_seconds']}), flush=True)


if __name__ == '__main__':
    main()
