"""Independent learning preflight: finite subsets and Torch log-density replay.

Producer routines are objects under test. References use labeled subsets,
conditional combination counts, Torch distributions and Torch optimizers.
The engineering rollouts live in a separate new directory and are charged.
"""
from __future__ import annotations
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import torch
torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'stage2_structure'


class Checks:
    def __init__(self):
        self.count = 0
        self.maximum_error = 0.
    def close(self, actual, expected, label='', tolerance=3e-11):
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        error = float(np.max(np.abs(a-b))) if a.size else 0.
        self.count += 1
        self.maximum_error = max(self.maximum_error, error)
        if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)) or error > tolerance:
            raise AssertionError((label, a.shape, b.shape, error, tolerance))
    def yes(self, value, label):
        self.count += 1
        if not value:
            raise AssertionError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_producer():
    spec = importlib.util.spec_from_file_location('learning_under_preflight', HERE/'learning_screen.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def standard_advantage(rewards, cfg):
    r = np.asarray(rewards, dtype=float)
    z = r-r.flat[0]
    z = z-z.mean()
    scale = np.sqrt(np.sum(z*z)/(len(r)-cfg['normalization_ddof']))
    return np.zeros_like(r) if scale == 0 else z/(scale+cfg['normalization_epsilon'])


def explicit_subset_advantage(rewards, k, cfg):
    r = np.asarray(rewards, dtype=float)
    n = len(r)
    subsets = np.asarray(list(itertools.combinations(range(n), k)))
    groups = r[subsets]
    centered = groups-groups.mean(axis=1, keepdims=True)
    scales = np.sqrt(np.sum(centered*centered, axis=1)/(k-cfg['normalization_ddof']))
    adv = centered/(scales[:, None]+cfg['normalization_epsilon'])
    out = np.zeros(n)
    np.add.at(out, subsets.ravel(), adv.ravel())
    return out/math.comb(n-1, k-1)


def conditioned_subset_advantage(rewards, k, cfg):
    r = np.asarray(rewards, dtype=int)
    n, successes = len(r), int(r.sum())
    out = np.empty(n)
    for i, bit in enumerate(r):
        positive, negative = successes-bit, n-successes-(1-bit)
        value = 0.
        for selected_positive in range(k):
            selected_negative = k-1-selected_positive
            if selected_positive > positive or selected_negative > negative:
                continue
            probability = math.comb(positive, selected_positive)*math.comb(negative, selected_negative)/math.comb(n-1, k-1)
            group = [bit]+[1]*selected_positive+[0]*selected_negative
            value += probability*standard_advantage(group, cfg)[0]
        out[i] = value
    return out


def independent_advantages(R, method, cfg, partition_rng):
    result = np.zeros_like(R)
    if method == 'rloo32':
        for prompt, row in enumerate(R):
            for i, reward in enumerate(row):
                result[prompt, i] = reward-np.delete(row, i).mean()
        return result
    if method.startswith('u8_n'):
        n = int(method[4:])
        for prompt, row in enumerate(R):
            for begin in range(0, len(row), n):
                result[prompt, begin:begin+n] = conditioned_subset_advantage(row[begin:begin+n], 8, cfg)
        return result
    if method.startswith('grpo'):
        n = int(method[4:])
        for prompt, row in enumerate(R):
            for begin in range(0, len(row), n):
                result[prompt, begin:begin+n] = standard_advantage(row[begin:begin+n], cfg)
        return result
    repeats = int(method.split('_')[0][6:])
    for _ in range(repeats):
        permutations = np.argsort(partition_rng.random(R.shape), axis=1)
        for prompt, indices in enumerate(permutations):
            for begin in range(0, len(indices), 8):
                selected = indices[begin:begin+8]
                result[prompt, selected] += standard_advantage(R[prompt, selected], cfg)/repeats
    return result


def torch_objective(theta, R, Y, A, old_theta, X, Z, offset, c, cfg):
    tx, tz = torch.tensor(X, dtype=torch.float64), torch.tensor(Z, dtype=torch.float64)
    logits = torch.tensor(offset, dtype=torch.float64)+tx@theta
    old_logits = torch.tensor(offset, dtype=torch.float64)+tx@old_theta
    binary = torch.distributions.Bernoulli(logits=logits[:, None])
    old_binary = torch.distributions.Bernoulli(logits=old_logits[:, None])
    gaussian = torch.distributions.Normal((c*(tz@theta))[:, None], 1.)
    old_gaussian = torch.distributions.Normal((c*(tz@old_theta))[:, None], 1.)
    tr, ty, ta = [torch.tensor(x, dtype=torch.float64) for x in [R, Y, A]]
    ratio = torch.exp(binary.log_prob(tr)+gaussian.log_prob(ty)-old_binary.log_prob(tr)-old_gaussian.log_prob(ty))
    clipped = torch.clamp(ratio, 1-cfg['clip_epsilon'], 1+cfg['clip_epsilon'])
    return torch.minimum(ratio*ta, clipped*ta).mean(), ratio


def reference_geometry(cfg):
    rows = []
    for j in range(8):
        rows.append([1., .6*math.cos(2*math.pi*j/8), .6*math.sin(2*math.pi*j/8)])
    X = np.array(rows+[[ -x for x in row] for row in rows])
    Z = np.array([[math.cos(2*math.pi*j/16+.3), math.sin(2*math.pi*j/16+.3), .5*(-1)**j] for j in range(16)])
    Z /= np.sqrt((Z*Z).sum(axis=1))[:, None]
    p = np.array([.05*(j+1) for j in range(8)]+[.5+.05*j for j in range(8)])
    return X, Z, np.log(p)-np.log1p(-p)


def check_advantages(ch, producer, cfg, ref):
    checks = 0
    for n in [8, 10, 12, 16]:
        for successes in sorted(set([0, 1, n//2, n-1, n])):
            r = np.array([1.]*successes+[0.]*(n-successes))
            explicit = explicit_subset_advantage(r, 8, cfg)
            conditional = conditioned_subset_advantage(r, 8, cfg)
            ch.close(conditional, explicit, 'conditional hypergeometric versus labeled subsets')
            if n == 16:
                coefficients = np.asarray(ref['tables']['16'])[successes]
                ch.close(np.where(r == 1, coefficients[1], coefficients[0]), explicit, 'producer table versus actual subsets')
            checks += 1
    for n in [16, 32]:
        for s in range(n+1):
            r = np.array([1.]*s+[0.]*(n-s))
            expected = conditioned_subset_advantage(r, 8, cfg)
            coefficients = np.asarray(ref['tables'][str(n)])[s]
            ch.close(np.where(r == 1, coefficients[1], coefficients[0]), expected, 'every table success count')
    rng = np.random.default_rng(761031)
    R = (rng.random((16, 32)) < np.linspace(0, 1, 16)[:, None]).astype(float)
    for method in cfg['methods']:
        actual = producer.advantages(R, method, cfg, ref, np.random.default_rng(976))
        expected = independent_advantages(R, method, cfg, np.random.default_rng(976))
        ch.close(actual, expected, 'sampled advantage '+method)
    return {'explicit_subset_patterns': checks, 'full_lookup_counts': 50, 'methods': len(cfg['methods'])}


def check_gradients(ch, producer, cfg, ref):
    X, Z, offset = reference_geometry(cfg)
    rng = np.random.default_rng(19873)
    tested = 0
    max_grad_error = 0.
    active_cases = 0
    for c in [0., 1.5]:
        old = np.array([.12, -.08, .03])
        old_p = 1/(1+np.exp(-(offset+X@old)))
        old_mean = c*(Z@old)
        R = (rng.random((16, 32)) < old_p[:, None]).astype(float)
        Y = rng.standard_normal(R.shape)+old_mean[:, None]
        for method in cfg['methods']:
            A = independent_advantages(R, method, cfg, np.random.default_rng(178))
            for shift in [np.zeros(3), np.array([.65, -.2, .3]), np.array([-.6, .3, -.45])]:
                theta = torch.tensor(old+shift, dtype=torch.float64, requires_grad=True)
                objective, ratio = torch_objective(theta, R, Y, A, torch.tensor(old), X, Z, offset, c, cfg)
                gradient = torch.autograd.grad(objective, theta)[0].detach().numpy()
                actual, value, clip_fraction, rmin, rmax = producer.surrogate_gradient(theta.detach().numpy(), R, Y, A, old_p, old_mean, X, Z, c, dict(cfg, _offset=offset))
                ch.close(actual, gradient, 'NumPy versus Torch complete joint density gradient')
                ch.close(value, objective.detach().item(), 'clipped objective')
                ch.close([rmin, rmax], [ratio.min().item(), ratio.max().item()], 'joint ratio extrema')
                active_cases += clip_fraction > 0
                max_grad_error = max(max_grad_error, float(np.max(np.abs(actual-gradient))))
                tested += 1
    ch.yes(active_cases > 0, 'active-clipping tests exercised')
    return {'joint_gradient_cases': tested, 'active_clipping_cases': active_cases, 'maximum_gradient_error': max_grad_error}


def replay_first_batches(ch, producer, cfg, ref, output):
    engineering = dict(cfg, batches=1)
    X, Z, offset = reference_geometry(cfg)
    records = []
    seed = 261013901
    total_generated = 0
    projected_tests = 0
    for case in cfg['cases']:
        c = case['noise_scale']
        for opt in cfg['optimizers']:
            for method in cfg['methods']:
                for lr in [.1 if opt == 'sgd' else .03, 30.]:
                    row = producer.train((engineering, ref, case, opt, method, lr, seed, str(output)))
                    data = np.load(output/row['artifact'])
                    sampler = np.random.default_rng(np.random.SeedSequence([seed, 113]))
                    p = 1/(1+np.exp(-offset))
                    R = (sampler.random((16, 32)) < p[:, None]).astype(float)
                    Y = sampler.standard_normal(R.shape)
                    A = independent_advantages(R, method, cfg, np.random.default_rng(np.random.SeedSequence([seed, 887])))
                    ch.close(data['first_R'], R, 'actual sampled binary response', tolerance=0.)
                    ch.close(data['first_Y'], Y, 'actual sampled Gaussian response', tolerance=0.)
                    ch.close(data['first_A'], A, 'first batch coefficient')
                    ch.close(data['first_old_p'], p, 'first sampling policy')
                    ch.close(data['first_old_mean'], np.zeros(16), 'first Gaussian sampling policy')
                    theta = torch.zeros(3, dtype=torch.float64, requires_grad=True)
                    if opt == 'adam':
                        optimizer = torch.optim.Adam([theta], lr=lr, betas=(cfg['adam_beta1'], cfg['adam_beta2']), eps=cfg['adam_epsilon'], maximize=True)
                    else:
                        optimizer = torch.optim.SGD([theta], lr=lr, maximize=True)
                    projections = 0
                    gradient_max_error = parameter_max_error = 0.
                    for step in range(cfg['inner_updates']):
                        optimizer.zero_grad()
                        objective, ratio = torch_objective(theta, R, Y, A, torch.zeros(3, dtype=torch.float64), X, Z, offset, c, cfg)
                        objective.backward()
                        grad = theta.grad.detach().numpy().copy()
                        ch.close(data['first_grad'][step], grad, 'actual first-batch gradient')
                        gradient_max_error = max(gradient_max_error, float(np.max(np.abs(data['first_grad'][step]-grad))))
                        optimizer.step()
                        with torch.no_grad():
                            norm = torch.linalg.vector_norm(theta)
                            if norm > cfg['parameter_radius']:
                                theta.mul_(cfg['parameter_radius']/norm)
                                projections += 1
                        actual_theta = theta.detach().numpy()
                        ch.close(data['first_theta'][step+1], actual_theta, 'Torch optimizer and projection replay')
                        parameter_max_error = max(parameter_max_error, float(np.max(np.abs(data['first_theta'][step+1]-actual_theta))))
                        if opt == 'adam':
                            state = optimizer.state[theta]
                            # Torch maximize=True accumulates -gradient internally.
                            ch.close(data['first_m'][step], -state['exp_avg'].numpy(), 'Adam first moment ascent sign')
                            ch.close(data['first_v'][step], state['exp_avg_sq'].numpy(), 'Adam second moment')
                    ch.yes(row['projected_updates'] == projections, 'projection count')
                    ch.yes(row['actual_generated_responses'] == 512, 'engineering response count')
                    ch.yes(row['optimizer_updates'] == 4, 'engineering optimizer count')
                    ch.close(data['theta'], theta.detach().numpy(), 'engineering final parameters')
                    probabilities = torch.sigmoid(torch.tensor(offset)+torch.tensor(X)@theta.detach()).numpy()
                    expected_metrics = [probabilities.mean(), np.sort(probabilities)[:4].mean(), probabilities[:4].mean()]
                    ch.close(data['curve'][-1, 1:], expected_metrics, 'evaluation-only exact reward')
                    ch.close(row['auc_reward'], float((p.mean()+probabilities.mean())/2), 'one-batch trapezoid AUC')
                    total_generated += 512
                    projected_tests += projections > 0
                    records.append({'case': case['name'], 'optimizer': opt, 'method': method, 'lr': lr,
                                    'gradient_error': gradient_max_error, 'parameter_error': parameter_max_error,
                                    'projected_updates': projections, 'raw_artifact': str(output.name+'/'+row['artifact'])})
    ch.yes(projected_tests > 0, 'projection explicitly exercised')
    return {'runs': len(records), 'actual_verification_responses': total_generated,
            'bernoulli_action_draws': total_generated, 'gaussian_action_draws': total_generated,
            'optimizer_updates': 4*len(records), 'runs_with_projection': projected_tests,
            'learning_results_included': False, 'records': records}


def main():
    output = HERE/'learning_preflight_results.json'
    raw_folder = HERE/'preflight_sampled_01'
    if output.exists() or raw_folder.exists():
        raise FileExistsError('preserve completed engineering artifacts')
    start = time.perf_counter()
    files = [HERE/'protocol.json', HERE/'learning_screen.py', HERE/'freeze_selection.py', PRIOR/'subgroup_loss.py',
             PRIOR/'structure_probe.py', PRIOR/'score_noise_probe.py', PRIOR/'run_structure_01/results.json',
             PRIOR/'run_score_noise_01/results.json', PRIOR/'structure_verification_after_fix.json']
    before = {str(path): sha(path) for path in files}
    cfg = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    producer = load_producer()
    ref = producer.references(cfg)
    ch = Checks()
    X, Z, offset = reference_geometry(cfg)
    ch.close(ref['X'], X, 'prompt reward geometry')
    ch.close(ref['Z'], Z, 'prompt nuisance geometry')
    ch.close(ref['offset'], offset, 'sampling logits')
    ch.yes(set(cfg['development_seeds']).isdisjoint(cfg['confirmation_seeds']), 'development confirmation seed split')
    advantages = check_advantages(ch, producer, cfg, ref)
    gradients = check_gradients(ch, producer, cfg, ref)
    raw_folder.mkdir()
    replay = replay_first_batches(ch, producer, cfg, ref, raw_folder)
    for path, expected in before.items():
        ch.yes(sha(Path(path)) == expected, 'protected input unchanged '+path)
    result = {'status': 'passed', 'date': '2026-10-13', 'checks': ch.count,
              'maximum_absolute_comparison_error': ch.maximum_error,
              'elapsed_seconds': time.perf_counter()-start,
              'advantages': advantages, 'joint_policy_gradients': gradients, 'sampled_first_batch_replay': replay,
              'source_hashes_before_after': before, 'inputs_unchanged': True,
              'verifier_sha256': sha(Path(__file__)),
              'scope': 'Preflight identity and engineering checks only; no claim of learning improvement or confirmation outcome.',
              'independence': 'Explicit labeled subsets and combinatorial conditional counts; Torch normalized log-density/autograd and Torch optimizer replay. Producer gradients/optimizer arithmetic are never reference truth.'}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: result[key] for key in ['status', 'checks', 'maximum_absolute_comparison_error', 'elapsed_seconds']}))


if __name__ == '__main__':
    main()
