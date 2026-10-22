"""Raw-result audit and independent Torch replay of frozen learning runs.

No producer training or selection module is imported. The prior independent
preflight supplies combinatorial coefficient and Torch log-density references.
"""
from __future__ import annotations
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import torch
from scipy.stats import t as student_t
torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
RUNS = ['development_01', 'development_extension_01', 'confirmation_v2_01']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reference():
    spec = importlib.util.spec_from_file_location('independent_preflight_reference', HERE/'verify_learning_preflight.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def identities(rows):
    return [(r['case'], r['optimizer'], r['method'], r['lr'], r['seed']) for r in rows]


def independent_selection(ch, rows, cfg, saved):
    selected = {}
    boundaries = []
    for case in cfg['cases']:
        name = case['name']
        selected[name] = {}
        for optimizer in cfg['optimizers']:
            selected[name][optimizer] = {}
            for method in cfg['methods']:
                scores = []
                for lr in cfg['learning_rate_grids'][optimizer]:
                    group = [r for r in rows if (r['case'], r['optimizer'], r['method'], r['lr']) == (name, optimizer, method, lr)]
                    ch.yes(sorted(r['seed'] for r in group) == sorted(cfg['development_seeds']), 'equal development seed coverage')
                    scores.append((float(np.mean([r['auc_reward'] for r in group])), lr))
                best = sorted(scores, key=lambda x: (-x[0], x[1]))[0]
                actual = saved['choices'][name][optimizer][method]
                ch.close(actual['lr'], best[1], 'development-only selected learning rate', tolerance=0.)
                ch.close(actual['mean_development_auc'], best[0], 'development selected score')
                ch.close([[s['mean_development_auc'], s['lr']] for s in actual['all_learning_rates']], scores, 'all development learning rates retained')
                boundary = best[1] in [min(cfg['learning_rate_grids'][optimizer]), max(cfg['learning_rate_grids'][optimizer])]
                if 'grid_boundary' in actual:
                    ch.yes(actual['grid_boundary'] == boundary, 'selection grid boundary')
                if boundary:
                    boundaries.append({'case': name, 'optimizer': optimizer, 'method': method, 'lr': best[1]})
                selected[name][optimizer][method] = best
            allowed = [m for m in cfg['methods'] if not m.startswith('u8_')]
            comparator = sorted(allowed, key=lambda m: (-selected[name][optimizer][m][0], cfg['methods'].index(m)))[0]
            ch.yes(saved['comparators'][name][optimizer] == comparator, 'frozen strongest non-U baseline')
    if 'remaining_grid_boundary_choices' in saved:
        ch.yes(saved['remaining_grid_boundary_choices'] == boundaries, 'all boundary choices reported')
    return {'remaining_boundary_count': len(boundaries), 'remaining_boundary_choices': boundaries}


def audit_all_raw(ch, reference, datasets, cfg, base, extension, freeze):
    X, Z, offset = reference.reference_geometry(cfg)
    advantage_cache = {}
    sample_cache = {}
    records = []
    counts = {}
    first_batch_arrays = 0
    for run in RUNS:
        data = datasets[run]
        rows = data['rows']
        expected = []
        for case in cfg['cases']:
            for opt in cfg['optimizers']:
                for method in cfg['methods']:
                    if run == 'development_01':
                        lrs, seeds = base['learning_rate_grids'][opt], cfg['development_seeds']
                    elif run == 'development_extension_01':
                        lrs, seeds = extension['added_learning_rates'][opt], cfg['development_seeds']
                    else:
                        lrs = [freeze['choices'][case['name']][opt][method]['lr']]
                        seeds = cfg['confirmation_seeds']
                    expected.extend((case['name'], opt, method, lr, seed) for lr in lrs for seed in seeds)
        ch.yes(sorted(identities(rows)) == sorted(expected), 'every predeclared arm exactly once '+run)
        ch.yes(len(set(identities(rows))) == len(rows), 'unique arms '+run)
        total_responses = total_updates = 0
        run_folder = HERE/run
        for row in rows:
            path = run_folder/row['artifact']
            ch.yes(path.resolve().parent == (run_folder/'runs').resolve(), 'local raw artifact path')
            ch.yes(read(path.with_suffix('.json')) == row, 'raw JSON equals aggregate row')
            with np.load(path) as raw:
                curve, diag = raw['curve'], raw['diagnostics']
                ch.yes(curve.shape == (cfg['batches']+1, 4), 'complete learning curve')
                ch.yes(diag.shape == (cfg['batches'], cfg['inner_updates'], 5), 'complete inner-update diagnostics')
                ch.yes(np.isfinite(curve).all() and np.isfinite(diag).all(), 'finite complete raw trace')
                ch.close(curve[:, 0], np.arange(cfg['batches']+1)*cfg['prompts']*cfg['responses_per_prompt_per_batch'], 'exact response cost axis', tolerance=0.)
                ch.yes(np.all((curve[:, 1:] >= 0)&(curve[:, 1:] <= 1)), 'reward range')
                ch.yes(np.all(curve[:, 2] <= curve[:, 1]+1e-13) and np.all(curve[:, 2] <= curve[:, 3]+1e-13), 'bottom-four semantic bound')
                p0 = torch.sigmoid(torch.tensor(offset)).numpy()
                ch.close(curve[0, 1:], [p0.mean(), np.sort(p0)[:4].mean(), p0[:4].mean()], 'same initial expected rewards')
                final_p = torch.sigmoid(torch.tensor(offset)+torch.tensor(X)@torch.tensor(raw['theta'])).numpy()
                ch.close(curve[-1, 1:], [final_p.mean(), np.sort(final_p)[:4].mean(), final_p[:4].mean()], 'independent final reward reference')
                ch.yes(np.linalg.norm(raw['theta']) <= cfg['parameter_radius']+1e-12, 'final parameter projection feasibility')
                widths = np.diff(curve[:, 0])
                auc = float(np.dot(widths, (curve[:-1, 1]+curve[1:, 1])/2)/curve[-1, 0])
                ch.close(row['auc_reward'], auc, 'raw trapezoid AUC')
                ch.close([row['final_reward'], row['final_bottom_four'], row['final_initial_hard_four']], curve[-1, 1:], 'final metrics')
                ch.close([row['mean_active_clip_fraction'], row['max_gradient_norm'], row['ratio_min'], row['ratio_max']],
                         [diag[:, :, 0].mean(), diag[:, :, 1].max(), diag[:, :, 2].min(), diag[:, :, 3].max()], 'all diagnostics aggregation')
                ch.yes(np.all((diag[:, :, 0] >= 0)&(diag[:, :, 0] <= 1)), 'clip fraction range')
                ch.yes(np.all(diag[:, :, 1] >= 0) and np.all(diag[:, :, 2] > 0) and np.all(diag[:, :, 3] >= diag[:, :, 2]), 'gradient and ratio diagnostic ranges')
                ch.yes(row['actual_generated_responses'] == 32768 and row['binary_action_draws'] == 32768 and row['gaussian_action_draws'] == 32768, 'actual full-run generation cost')
                ch.yes(row['optimizer_updates'] == 256 and 0 <= row['projected_updates'] <= 256, 'optimizer and projection count range')
                seed = row['seed']
                if seed not in sample_cache:
                    generator = np.random.default_rng(np.random.SeedSequence([seed, 113]))
                    R = (generator.random((16, 32)) < p0[:, None]).astype(float)
                    Y = generator.standard_normal(R.shape)
                    sample_cache[seed] = R, Y
                R, Y = sample_cache[seed]
                key = (seed, row['method'])
                if key not in advantage_cache:
                    advantage_cache[key] = reference.independent_advantages(R, row['method'], cfg, np.random.default_rng(np.random.SeedSequence([seed, 887])))
                ch.close(raw['first_R'], R, 'initial binary prefix exact', tolerance=0.)
                ch.close(raw['first_Y'], Y, 'initial Gaussian prefix exact', tolerance=0.)
                ch.close(raw['first_A'], advantage_cache[key], 'initial advantage all arms')
                ch.close(raw['first_old_p'], p0, 'initial on-policy probabilities')
                ch.close(raw['first_old_mean'], np.zeros(16), 'initial Gaussian on-policy mean')
                ch.close(raw['first_theta'][0], np.zeros(3), 'same initial parameters', tolerance=0.)
                ch.yes(raw['first_theta'].shape == (5, 3) and raw['first_grad'].shape == (4, 3), 'complete first batch raw data')
                first_batch_arrays += 1
                total_responses += row['actual_generated_responses']
                total_updates += row['optimizer_updates']
        ch.yes(data['actual_generated_responses_all_arms'] == total_responses, 'phase total generation cost')
        ch.yes(data['exact_evaluation_generated_responses'] == 0, 'analytic evaluation sample accounting')
        counts[run] = {'runs': len(rows), 'learning_curve_rows': len(rows)*65, 'diagnostic_update_rows': len(rows)*256,
                       'actual_training_responses': total_responses, 'optimizer_updates': total_updates}
    return {'phases': counts, 'all_first_batches_reconstructed': first_batch_arrays,
            'new_verification_initial_prefix_responses': len(sample_cache)*512,
            'cost_note': 'Initial prefixes are generated once per distinct seed and compared to all arms. Replay below regenerates and charges its own full sequences.'}


def replay(ch, reference, cfg, data, freeze):
    X, Z, offset = reference.reference_geometry(cfg)
    # Independently computed conditional coefficients, cached for replay speed.
    tables = {}
    for n in [16, 32]:
        table = np.zeros((n+1, 2))
        for s in range(n+1):
            r = np.r_[np.ones(s), np.zeros(n-s)]
            adv = reference.conditioned_subset_advantage(r, 8, cfg)
            table[s] = [adv[-1] if s < n else 0., adv[0] if s else 0.]
        tables[n] = table
    records = []
    selected = [row for row in data['rows'] if row['seed'] == cfg['confirmation_seeds'][0]]
    ch.yes(len(selected) == 40, 'all method optimizer case combinations replayed')
    for index, row in enumerate(selected):
        raw = np.load(HERE/'confirmation_v2_01'/row['artifact'])
        c = next(case['noise_scale'] for case in cfg['cases'] if case['name'] == row['case'])
        generator = np.random.default_rng(np.random.SeedSequence([row['seed'], 113]))
        partitions = np.random.default_rng(np.random.SeedSequence([row['seed'], 887]))
        theta = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        if row['optimizer'] == 'adam':
            optimizer = torch.optim.Adam([theta], lr=row['lr'], betas=(cfg['adam_beta1'], cfg['adam_beta2']), eps=cfg['adam_epsilon'], maximize=True)
        else:
            optimizer = torch.optim.SGD([theta], lr=row['lr'], maximize=True)
        projection_count = 0
        maximum_curve_error = maximum_diagnostic_error = 0.
        for batch in range(cfg['batches']):
            old = theta.detach().clone()
            old_p = torch.sigmoid(torch.tensor(offset)+torch.tensor(X)@old).numpy()
            old_mean = c*(Z@old.numpy())
            R = (generator.random((16, 32)) < old_p[:, None]).astype(float)
            Y = old_mean[:, None]+generator.standard_normal(R.shape)
            if row['method'].startswith('u8_n'):
                n = int(row['method'][4:])
                A = np.empty_like(R)
                for prompt in range(16):
                    for start in range(0, 32, n):
                        rewards = R[prompt, start:start+n].astype(int)
                        A[prompt, start:start+n] = tables[n][int(rewards.sum()), rewards]
            else:
                A = reference.independent_advantages(R, row['method'], cfg, partitions)
            for inner in range(cfg['inner_updates']):
                optimizer.zero_grad()
                objective, ratio = reference.torch_objective(theta, R, Y, A, old, X, Z, offset, c, cfg)
                objective.backward()
                gradient = theta.grad.detach().numpy().copy()
                rr = ratio.detach().numpy()
                suppressed = ((A > 0)&(rr > 1+cfg['clip_epsilon']))|((A < 0)&(rr < 1-cfg['clip_epsilon']))
                count = np.count_nonzero(A)
                fraction = np.count_nonzero(suppressed)/count if count else 0.
                diagnostic = np.array([fraction, np.linalg.norm(gradient), rr.min(), rr.max(), objective.detach().item()])
                expected = raw['diagnostics'][batch, inner]
                ch.close(diagnostic, expected, 'full replay diagnostic '+str(index), tolerance=2e-8)
                maximum_diagnostic_error = max(maximum_diagnostic_error, float(np.max(np.abs(diagnostic-expected))))
                optimizer.step()
                with torch.no_grad():
                    norm = torch.linalg.vector_norm(theta)
                    if norm > cfg['parameter_radius']:
                        theta.mul_(cfg['parameter_radius']/norm)
                        projection_count += 1
            probabilities = torch.sigmoid(torch.tensor(offset)+torch.tensor(X)@theta.detach()).numpy()
            metrics = np.array([probabilities.mean(), np.sort(probabilities)[:4].mean(), probabilities[:4].mean()])
            ch.close(metrics, raw['curve'][batch+1, 1:], 'full replay reward curve', tolerance=2e-10)
            maximum_curve_error = max(maximum_curve_error, float(np.max(np.abs(metrics-raw['curve'][batch+1, 1:]))))
        ch.close(theta.detach().numpy(), raw['theta'], 'full replay final policy', tolerance=2e-9)
        ch.yes(projection_count == row['projected_updates'], 'full replay exact projection count')
        records.append({'case': row['case'], 'optimizer': row['optimizer'], 'method': row['method'], 'lr': row['lr'], 'seed': row['seed'],
                        'maximum_curve_error': maximum_curve_error, 'maximum_diagnostic_error': maximum_diagnostic_error,
                        'projection_count': projection_count})
        if (index+1) % 10 == 0:
            print(json.dumps({'replayed_runs': index+1, 'total': len(selected)}), flush=True)
    return {'runs': len(records), 'actual_verification_responses': len(records)*32768,
            'optimizer_updates': len(records)*256, 'records': records,
            'reference': 'Torch normalized joint log-density, autograd, actual SGD/Adam, and explicit Euclidean projection; no producer update imported.'}


def conclusions(cfg, confirmation, freeze):
    primary = []
    tcritical = float(student_t.ppf(1-.05/(2*4), len(cfg['confirmation_seeds'])-1))
    for case in cfg['cases']:
        name = case['name']
        for optimizer in cfg['optimizers']:
            baseline = freeze['comparators'][name][optimizer]
            arms = {}
            for method in ['u8_n32', baseline]:
                group = [r for r in confirmation['rows'] if (r['case'], r['optimizer'], r['method']) == (name, optimizer, method)]
                arms[method] = sorted(group, key=lambda r: r['seed'])
            delta = np.array([a['auc_reward']-b['auc_reward'] for a, b in zip(arms['u8_n32'], arms[baseline])])
            center = float(delta.mean())
            halfwidth = float(tcritical*float(delta.std(ddof=1))/np.sqrt(len(delta)))
            primary.append({'case': name, 'optimizer': optimizer, 'comparator': baseline,
                            'paired_seeds': len(delta), 'mean_auc_difference': center,
                            'bonferroni_approximate_t_interval': [center-halfwidth, center+halfwidth],
                            'gain_at_least_point005': bool(center >= .005), 'lower_interval_positive': bool(center-halfwidth > 0),
                            'candidate_mean_projection_fraction': float(np.mean([r['projected_updates']/256 for r in arms['u8_n32']])),
                            'comparator_mean_projection_fraction': float(np.mean([r['projected_updates']/256 for r in arms[baseline]]))})
    groups = []
    for case in cfg['cases']:
        for optimizer in cfg['optimizers']:
            for method in cfg['methods']:
                rows = [r for r in confirmation['rows'] if (r['case'], r['optimizer'], r['method']) == (case['name'], optimizer, method)]
                groups.append({'case': case['name'], 'optimizer': optimizer, 'method': method,
                               'projection_fraction': float(np.mean([r['projected_updates']/256 for r in rows])),
                               'mean_final_reward': float(np.mean([r['final_reward'] for r in rows]))})
    adam = [r for r in primary if r['optimizer'] == 'adam']
    return {'primary_comparisons': primary,
            'original_both_adam_internal_gate_passed': all(r['gain_at_least_point005'] and r['lower_interval_positive'] for r in adam),
            'projection_groups': groups,
            'projection_group_mean_range': [min(r['projection_fraction'] for r in groups), max(r['projection_fraction'] for r in groups)],
            'limitations': ['Many selected rates still lie on the declared expanded grid boundary.',
                            'Frequent radius-two projection and reward plateau limit interpretation beyond this constrained policy geometry.',
                            'The internal gate concerns this bounded learning screen. Failure does not prove all subgroup learning or all RL methods ineffective.',
                            'The Gaussian score is unbounded; this run is not evidence for a bounded-score theorem.',
                            'Intervals summarize paired training-seed uncertainty under this fixed setup, not uncertainty across natural tasks or LLMs.']}


def main():
    output = HERE/'learning_results_verification.json'
    if output.exists():
        raise FileExistsError('preserve completed audit')
    started = time.perf_counter()
    tracked = [HERE/name for name in ['protocol.json', 'protocol_grid_extension.json', 'learning_screen.py', 'freeze_selection.py',
               'freeze_selection_v2.py', 'grid_extension_runner.py', 'selection_freeze.json', 'selection_freeze_v2.json',
               'verify_learning_preflight.py', 'learning_preflight_results.json']]
    tracked += [HERE.parent/'stage2_structure'/name for name in ['subgroup_loss.py', 'structure_probe.py', 'score_noise_probe.py',
                'run_structure_01/results.json', 'run_score_noise_01/results.json', 'structure_verification_after_fix.json']]
    for run in RUNS:
        tracked.extend(path for path in (HERE/run).rglob('*') if path.is_file() and path.suffix in ['.json', '.npz'])
    before = {str(path): digest(path) for path in tracked}
    reference = load_reference()
    ch = reference.Checks()
    base = read(HERE/'protocol.json')
    extension = read(HERE/'protocol_grid_extension.json')
    cfg = dict(base, learning_rate_grids={opt: base['learning_rate_grids'][opt]+extension['added_learning_rates'][opt] for opt in base['optimizers']})
    freeze = read(HERE/'selection_freeze_v2.json')
    oldfreeze = read(HERE/'selection_freeze.json')
    datasets = {run: read(HERE/run/'results.json') for run in RUNS}
    original_reference = read(HERE/'development_01'/'references.json')
    X, Z, offset = reference.reference_geometry(cfg)
    ch.close(original_reference['X'], X, 'independent reference geometry')
    ch.close(original_reference['Z'], Z, 'independent nuisance geometry')
    ch.close(original_reference['offset'], offset, 'independent reference logits')
    for n in [16, 32]:
        for s in range(n+1):
            rewards = np.r_[np.ones(s), np.zeros(n-s)]
            expected = reference.conditioned_subset_advantage(rewards, 8, cfg)
            table = original_reference['tables'][str(n)][s]
            ch.close(np.where(rewards == 1, table[1], table[0]), expected, 'reference lookup protected and independently reconstructed')
    for run, data in datasets.items():
        actual_cfg = base if run == 'development_01' else cfg
        provenance = read(HERE/run/'provenance.json')
        ch.yes(data['status'] == 'completed', 'completed phase')
        ch.yes(data['protocol'] == actual_cfg and provenance['protocol'] == actual_cfg, 'unchanged scientific protocol except declared grid extension')
        ch.yes(read(HERE/run/'references.json') == original_reference, 'same references across phases including lookup')
        for path, expected in data['source_hashes'].items():
            ch.yes(digest(Path(path)) == expected, 'saved producer source hash')
        ch.yes(provenance['source_hashes'] == data['source_hashes'], 'provenance source hashes')
        status = read(HERE/run/'status.json')
        ch.yes(status['status'] == 'completed' and status['completed'] == status['total'] == len(data['rows']), 'phase completion counts')
    ch.yes(set(cfg['development_seeds']).isdisjoint(cfg['confirmation_seeds']), 'heldout seed split')
    ch.yes(read(HERE/'confirmation_v2_01'/'provenance.json')['selection_sha256'] == digest(HERE/'selection_freeze_v2.json'), 'confirmation uses frozen v2 selection')
    for relative, expected in freeze['development_result_hashes'].items():
        ch.yes(digest(HERE/relative) == expected, 'development preservation through confirmation')
    ch.yes(freeze['selection_v1_sha256'] == digest(HERE/'selection_freeze.json'), 'original selection preserved')
    for path, expected in freeze['source_hashes'].items():
        ch.yes(digest(Path(path)) == expected, 'selection source freeze')
    oldselect = independent_selection(ch, datasets['development_01']['rows'], base, oldfreeze)
    selection = independent_selection(ch, datasets['development_01']['rows']+datasets['development_extension_01']['rows'], cfg, freeze)
    raw = audit_all_raw(ch, reference, datasets, cfg, base, extension, freeze)
    print(json.dumps({'raw_audit_complete': True, 'runs': sum(len(d['rows']) for d in datasets.values())}), flush=True)
    trajectories = replay(ch, reference, cfg, datasets['confirmation_v2_01'], freeze)
    interpretation = conclusions(cfg, datasets['confirmation_v2_01'], freeze)
    for path, expected in before.items():
        ch.yes(digest(Path(path)) == expected, 'input preserved during full audit')
    result = {'status': 'passed', 'date': '2026-10-13', 'checks': ch.count, 'maximum_absolute_comparison_error': ch.maximum_error,
              'elapsed_seconds': time.perf_counter()-started, 'raw_audit': raw, 'selection_v2': selection,
              'full_trajectory_replay': trajectories, 'independent_confirmation_analysis': interpretation,
              'total_verification_responses': raw['new_verification_initial_prefix_responses']+trajectories['actual_verification_responses'],
              'earlier_serialization_failed_attempt_verification_responses': 1331200,
              'actual_verification_responses_both_attempts': 1331200+raw['new_verification_initial_prefix_responses']+trajectories['actual_verification_responses'],
              'auditor_engineering_correction': 'First complete audit passed all comparisons but failed JSON serialization of a NumPy bool. This auditor alone was corrected to use native bool/float, then rerun. No producer source or data changed.',
              'prior_preflight_verification_responses_separate': 40960,
              'protected_inputs_count': len(before), 'protected_input_hashes': before, 'inputs_unchanged': True,
              'verifier_sha256': digest(Path(__file__)),
              'scope': 'All stored cost/curve/diagnostic aggregations, final-policy reward and initial samples verified for 3520 arms; all 64 batch states and 256 updates independently replayed for the predeclared 40 confirmation arms. Unsaved intermediate states of other arms were not individually replayed.'}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: result[key] for key in ['status', 'checks', 'maximum_absolute_comparison_error', 'elapsed_seconds', 'protected_inputs_count']}))


if __name__ == '__main__':
    main()
