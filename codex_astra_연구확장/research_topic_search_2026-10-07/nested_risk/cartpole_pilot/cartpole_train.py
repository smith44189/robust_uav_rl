"""Frozen small real-control screen; trajectory counts, not live steps, matched.

All policies are stochastic. Full undiscounted episode returns multiply each
trajectory's complete policy score. The scalar baseline is fixed BEFORE a batch.
No rewards, task parameters, or baseline fit from the current batch enter a
held-out trajectory's selection mask. This is a diagnostic, not a new algorithm.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import time

import gymnasium
from gymnasium.envs.classic_control.cartpole import CartPoleEnv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def dynamics(state, action, tasks):
    """Gymnasium 1.3 CartPole Euler transition, float64 internal state.

    tasks columns are pole half-length, pole mass, force magnitude. Terminal
    transitions still receive +1. An absorbing extension after death is handled
    by rollout(), and its padding is NOT counted as a real environment step.
    """
    x, xd, th, td = state.T
    length, mass, magnitude = tasks.T
    total = 1.0 + mass
    pm = mass * length
    force = np.where(action == 1, magnitude, -magnitude)
    c, s = np.cos(th), np.sin(th)
    temp = (force + pm * np.square(td) * s) / total
    ta = (9.8 * s - c * temp) / (length * (4.0 / 3.0 - mass * np.square(c) / total))
    xa = temp - pm * ta * c / total
    nxt = np.column_stack((x + .02*xd, xd + .02*xa, th + .02*td, td + .02*ta))
    terminal = (np.abs(nxt[:, 0]) > 2.4) | (np.abs(nxt[:, 2]) > 12*2*math.pi/360)
    return nxt, terminal


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=.01)

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


def sample_tasks(rng, n, cfg):
    lo = np.asarray([cfg['task_ranges'][k][0] for k in ['length', 'masspole', 'force_mag']])
    hi = np.asarray([cfg['task_ranges'][k][1] for k in ['length', 'masspole', 'force_mag']])
    return rng.uniform(lo, hi, size=(n, 3))


def rollout(policy, task_rows, reps, rng, horizon, with_score):
    n = len(task_rows)
    tasks = np.repeat(task_rows, reps, axis=0)
    batch = n * reps
    state = rng.uniform(-.05, .05, size=(batch, 4))
    # Pre-draw all actions' uniforms: common streams do not depend on survival.
    uniforms = rng.random((horizon, batch))
    alive = np.ones(batch, dtype=bool)
    returns = np.zeros(batch, dtype=np.float64)
    scores = []
    for t in range(horizon):
        obs = torch.from_numpy(state.astype(np.float32))
        with torch.set_grad_enabled(with_score):
            logits = policy(obs)
            prob = torch.sigmoid(logits).detach().numpy()
            actions = (uniforms[t] < prob).astype(np.int64)
            if with_score:
                a = torch.from_numpy(actions.astype(np.float32))
                logp = a * F.logsigmoid(logits) + (1-a) * F.logsigmoid(-logits)
                scores.append(logp * torch.from_numpy(alive.astype(np.float32)))
        returns += alive
        nxt, terminal = dynamics(state, actions, tasks)
        alive &= ~terminal
        state = np.where(alive[:, None], nxt, 0.0)
        if not alive.any():
            break
    score = torch.stack(scores).sum(0).reshape(n, reps) if with_score else None
    return returns.reshape(n, reps), score


def tail_mask(means, k):
    mask = np.zeros_like(means, dtype=np.float64)
    order = np.argsort(means, kind='stable')
    mask[order[:k]] = 1.0
    return mask


def weights(returns, method, alpha):
    n, m = returns.shape
    k = int(round(alpha*n))
    assert k >= 1 and abs(k-alpha*n) < 1e-12 and m % 2 == 0
    if method == 'erm':
        result = np.full((n, m), 1.0/(n*m))
    elif method == 'same_batch':
        result = np.repeat(tail_mask(returns.mean(1), k)[:, None], m, axis=1)/(k*m)
    elif method == 'crossfit_twofold':
        h = m//2
        left = tail_mask(returns[:, :h].mean(1), k)
        right = tail_mask(returns[:, h:].mean(1), k)
        result = np.column_stack((np.repeat(right[:, None], h, axis=1), np.repeat(left[:, None], h, axis=1)))/(k*m)
    elif method == 'crossfit_loo':
        total = returns.sum(1)
        result = np.column_stack([tail_mask((total-returns[:, j])/(m-1), k) for j in range(m)])/(k*m)
    else:
        raise ValueError(method)
    assert abs(result.sum()-1) < 1e-12
    return result


def risk_summary(returns, alpha):
    means = returns.mean(1)
    k = int(round(len(means)*alpha))
    order = np.sort(means)
    return {'mean_return': float(means.mean()), 'task_lower_cvar': float(order[:k].mean()),
            'task_q25': float(np.quantile(means, alpha)),
            'episode_survival_at_horizon_fraction': None,
            'task_count': len(means), 'repetitions_per_task': returns.shape[1]}


def evaluate(policy, task_rows, cfg, seed, reps):
    returns, _ = rollout(policy, task_rows, reps, np.random.default_rng(seed), cfg['horizon'], False)
    result = risk_summary(returns, cfg['tail_fraction'])
    result['episode_survival_at_horizon_fraction'] = float(np.mean(returns == cfg['horizon']))
    result['live_steps'] = int(returns.sum())
    return returns, result


def bootstrap_cvar(returns, alpha, rng, count):
    n, m = returns.shape
    k = int(round(n*alpha))
    # Descriptive two-level bootstrap, not a finite-sample valid CVaR certificate.
    tasks = rng.integers(0, n, size=(count, n))
    rep = rng.integers(0, m, size=(count, n, m))
    selected = returns[tasks[:, :, None], rep].mean(2)
    return np.partition(selected, k-1, axis=1)[:, :k].mean(1)


def train_one(payload):
    seed, method, cfg, out_string = payload
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    out = Path(out_string) / f'seed_{seed}__{method}'
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg['learning_rate'])
    torch.save(policy.state_dict(), out/'initial_policy.pt')
    initial_hash = sha(out/'initial_policy.pt')
    rng = np.random.default_rng(seed + cfg['training_rng_offset'])
    curve_tasks = sample_tasks(np.random.default_rng(cfg['curve_task_seed']), cfg['curve_task_count'], cfg)
    eval_tasks = sample_tasks(np.random.default_rng(cfg['final_task_seed']), cfg['final_task_count'], cfg)
    eval_seed = cfg['final_rollout_seed'] + seed
    init_returns, initial = evaluate(policy, eval_tasks, cfg, eval_seed, cfg['final_repetitions'])
    curve = []
    _, metric = evaluate(policy, curve_tasks, cfg, cfg['curve_rollout_seed']+seed, cfg['curve_repetitions'])
    curve.append({'update': 0, 'training_episodes': 0, 'training_live_steps': 0, **metric})
    batch_return = []
    batch_task = []
    batch_weight = []
    base_history = []
    gradient_norm = []
    cumulative_live = []
    baseline = float(cfg['initial_baseline'])
    live = 0
    for iteration in range(cfg['updates']):
        tasks = sample_tasks(rng, cfg['tasks_per_batch'], cfg)
        returns, score = rollout(policy, tasks, cfg['repetitions'], rng, cfg['horizon'], True)
        mask = weights(returns, method, cfg['tail_fraction'])
        advantages = (returns-baseline)/cfg['horizon']
        loss = -(score * torch.from_numpy((mask*advantages).astype(np.float32))).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg['gradient_clip_norm'])
        optimizer.step()
        base_history.append(baseline)
        baseline = cfg['baseline_decay']*baseline + (1-cfg['baseline_decay'])*float(returns.mean())
        live += int(returns.sum())
        batch_return.append(returns)
        batch_task.append(tasks)
        batch_weight.append(mask)
        gradient_norm.append(float(gnorm))
        cumulative_live.append(live)
        current = iteration+1
        if current % cfg['curve_every_updates'] == 0 or current == cfg['updates']:
            _, metric = evaluate(policy, curve_tasks, cfg, cfg['curve_rollout_seed']+seed, cfg['curve_repetitions'])
            curve.append({'update': current, 'training_episodes': current*cfg['tasks_per_batch']*cfg['repetitions'],
                          'training_live_steps': live, **metric})
    torch.save(policy.state_dict(), out/'final_policy.pt')
    final_returns, final = evaluate(policy, eval_tasks, cfg, eval_seed, cfg['final_repetitions'])
    boot = bootstrap_cvar(final_returns, cfg['tail_fraction'], np.random.default_rng(seed+77000), cfg['bootstrap_replicates'])
    final['descriptive_hierarchical_bootstrap_95_interval'] = np.quantile(boot, [.025, .975]).tolist()
    np.savez_compressed(out/'training_batches.npz', returns=np.asarray(batch_return), tasks=np.asarray(batch_task),
                        weights=np.asarray(batch_weight), baseline_before=np.asarray(base_history),
                        gradient_norm_before_clip=np.asarray(gradient_norm), cumulative_live_steps=np.asarray(cumulative_live))
    np.savez_compressed(out/'evaluation.npz', initial_returns=init_returns, final_returns=final_returns,
                        task_parameters=eval_tasks, bootstrap_cvar=boot)
    result = {'seed': seed, 'method': method, 'status': 'completed', 'initial_policy_hash': initial_hash,
              'final_policy_hash': sha(out/'final_policy.pt'), 'initial': initial, 'final': final,
              'curve': curve, 'training_updates': cfg['updates'],
              'training_episodes': cfg['updates']*cfg['tasks_per_batch']*cfg['repetitions'],
              'training_live_steps': live, 'training_horizon_slots': cfg['updates']*cfg['tasks_per_batch']*cfg['repetitions']*cfg['horizon'],
              'final_baseline': baseline, 'elapsed_seconds': time.perf_counter()-started}
    write_json(out/'result.json', result)
    return result


def engineering(cfg):
    torch.set_num_threads(1)
    rng = np.random.default_rng(26107901)
    maximum = 0.0
    checks = 0
    for k in range(20):
        task = sample_tasks(rng, 1, cfg)[0]
        env = CartPoleEnv()
        env.reset(seed=26107902+k)
        env.length, env.masspole, env.force_mag = map(float, task)
        env.total_mass = env.masscart + env.masspole
        env.polemass_length = env.masspole*env.length
        s = np.asarray(env.state)[None].copy()
        for _ in range(100):
            a = int(rng.integers(0, 2))
            predicted, done = dynamics(s, np.asarray([a]), task[None])
            obs, reward, terminal, truncated, _ = env.step(a)
            err = np.max(np.abs(predicted[0]-env.state))
            maximum = max(maximum, float(err))
            assert err < 1e-12 and bool(done[0]) == terminal
            assert reward == 1.0 and not truncated
            assert np.array_equal(obs, predicted[0].astype(np.float32))
            checks += 4
            s = predicted
            if terminal:
                break
        env.close()
    test_r = rng.normal(size=(32, 8))
    for method in cfg['methods']:
        w = weights(test_r, method, cfg['tail_fraction'])
        assert abs(w.sum()-1) < 1e-12 and np.all(w >= 0)
        checks += 2
        if method.startswith('crossfit'):
            # Each sample's OWN return cannot change its own selection mask.
            for i in range(32):
                for j in range(8):
                    r2 = test_r.copy()
                    r2[i, j] += 1000
                    assert weights(r2, method, cfg['tail_fraction'])[i, j] == w[i, j]
                    checks += 1
    torch.manual_seed(26107903)
    policy = Policy()
    sample = sample_tasks(rng, cfg['tasks_per_batch'], cfg)
    start = time.perf_counter()
    ret, score = rollout(policy, sample, cfg['repetitions'], rng, cfg['horizon'], True)
    score.sum().backward()
    elapsed = time.perf_counter()-start
    assert np.isfinite(ret).all() and (ret >= 1).all() and (ret <= cfg['horizon']).all()
    return {'status': 'passed', 'checks': checks+3, 'maximum_gymnasium_state_error': maximum,
            'initial_policy_batch_forward_backward_seconds': elapsed,
            'initial_batch_mean_return': float(ret.mean()),
            'note': 'One initial-policy batch smoke only; no method selection or hyperparameter tuning.'}


def run(cfg, workers):
    out = HERE/'run_02'
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    sources = {str(HERE/'protocol.json'): sha(HERE/'protocol.json'), str(Path(__file__).resolve()): sha(__file__)}
    write_json(out/'provenance.json', {'source_hashes': sources, 'python': os.sys.executable,
        'torch_version': torch.__version__, 'gymnasium_version': gymnasium.__version__,
        'device': 'cpu', 'torch_threads_per_worker': 1, 'workers': workers,
        'gymnasium_step_source_sha256': hashlib.sha256(inspect.getsource(CartPoleEnv.step).encode()).hexdigest()})
    jobs = [(s, m, cfg, str(out)) for s in cfg['training_seeds'] for m in cfg['methods']]
    results = []
    write_json(out/'status.json', {'status': 'running', 'completed': 0, 'total': len(jobs)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(train_one, payload) for payload in jobs]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            write_json(out/'status.json', {'status': 'running', 'completed': len(results), 'total': len(jobs),
                                         'elapsed_seconds': time.perf_counter()-started})
            print(json.dumps({'completed': len(results), 'seed': result['seed'], 'method': result['method'],
                             'final_cvar': result['final']['task_lower_cvar'], 'live_steps': result['training_live_steps']}), flush=True)
    results.sort(key=lambda r: (r['seed'], r['method']))
    for path, digest in sources.items():
        assert sha(path) == digest
    summaries = {}
    for m in cfg['methods']:
        rows = [r for r in results if r['method'] == m]
        vals = np.asarray([r['final']['task_lower_cvar'] for r in rows])
        summaries[m] = {'seed_count': len(rows), 'final_task_cvar_mean': float(vals.mean()),
                        'final_task_cvar_std_across_training_seeds': float(vals.std(ddof=1)),
                        'initial_task_cvar_mean': float(np.mean([r['initial']['task_lower_cvar'] for r in rows])),
                        'final_mean_return': float(np.mean([r['final']['mean_return'] for r in rows])),
                        'training_episodes_per_seed': rows[0]['training_episodes'],
                        'training_live_steps_mean': float(np.mean([r['training_live_steps'] for r in rows]))}
    contrasts = {}
    from scipy.stats import t as student_t
    for m in ['erm', 'crossfit_twofold', 'crossfit_loo']:
        diffs = []
        for s in cfg['training_seeds']:
            sel = {r['method']: r for r in results if r['seed'] == s}
            diffs.append(sel[m]['final']['task_lower_cvar']-sel['same_batch']['final']['task_lower_cvar'])
        delta = np.asarray(diffs)
        half = float(student_t.ppf(.975, len(delta)-1)*delta.std(ddof=1)/math.sqrt(len(delta)))
        contrasts[m+'_minus_same_batch'] = {'paired_seed_differences': diffs, 'mean': float(delta.mean()),
                                           'descriptive_student_t_95_interval': [float(delta.mean()-half), float(delta.mean()+half)]}
    elapsed = time.perf_counter()-started
    write_json(out/'results.json', {'status': 'completed', 'runs': results, 'summary': summaries,
                                  'paired_contrasts': contrasts, 'elapsed_seconds': elapsed,
                                  'source_hashes_unchanged': True})
    write_json(out/'status.json', {'status': 'completed', 'completed': len(results), 'total': len(jobs), 'elapsed_seconds': elapsed})
    files = {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()}
    write_json(out/'artifact_manifest.json', {'sha256': files})
    print(json.dumps({'elapsed_seconds': elapsed, 'summary': summaries, 'paired_contrasts': contrasts}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cfg = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    if args.smoke:
        dest = HERE/'engineering_checks.json'
        assert not dest.exists()
        result = engineering(cfg)
        write_json(dest, result)
        print(json.dumps(result, indent=2), flush=True)
    if args.run:
        assert json.loads((HERE/'engineering_checks.json').read_text())['status'] == 'passed'
        run(cfg, args.workers)


if __name__ == '__main__':
    main()
