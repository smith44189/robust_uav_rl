"""Independent, read-only consistency audit of controlled BR warm restarts.

No trainer/evaluator imports, updates, simulation, or checkpoint selection.
Numerical tolerances are declared before first verification execution.
"""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUN = HERE/'ablation_run_01'
NETS = ['user_actor', 'user_actor_anchor', 'adv_actor', 'critic', 'user_actor_target', 'adv_actor_target', 'critic_target']
ARRAYS = ['state', 'obs', 'next_state', 'next_obs', 'user_action', 'adv_action', 'adv_mu_prev', 'cost', 'done']
OPTS = ['user_actor_opt', 'adv_actor_opt', 'critic_opt']
TOL = dict(summary=1e-8, energy_cost=0.03, executed_rate=1e-4, box=2e-6)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def content_hash(obj):
    """Documented serialization used by run: sorted keys, typed array bytes."""
    h = hashlib.sha256()
    def add(x):
        if torch.is_tensor(x):
            x = x.detach().cpu().contiguous().numpy()
        if isinstance(x, np.ndarray):
            h.update(str((x.shape, str(x.dtype))).encode())
            h.update(x.tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                add(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                add(v)
        else:
            h.update(repr(x).encode())
    add(obj)
    return h.hexdigest()


class Audit:
    def __init__(self):
        self.count = 0
        self.failures = []
        self.errors = {}

    def check(self, ok, name, detail=None):
        self.count += 1
        if not bool(ok):
            self.failures.append(dict(check=name, detail=detail))

    def close(self, actual, expected, name, tol=1e-8, group='summary'):
        x, y = np.asarray(actual, float), np.asarray(expected, float)
        if x.shape != y.shape:
            self.check(False, name, dict(actual_shape=list(x.shape), expected_shape=list(y.shape)))
            return
        error = float(np.abs(x-y).max()) if x.size else 0.
        self.errors[group] = max(self.errors.get(group, 0.), error)
        self.check(np.allclose(x, y, atol=tol, rtol=0.), name, dict(max_abs_error=error, tolerance=tol))


def load_pt(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def network_hashes(checkpoint):
    return {n: content_hash(checkpoint.get(n, checkpoint['user_actor']) if n == 'user_actor_anchor' else checkpoint[n]) for n in NETS}


def fresh_optimizer_hashes(checkpoint):
    answer = {}
    for name, net, lr in [('user_actor_opt', 'user_actor', 1e-4), ('adv_actor_opt', 'adv_actor', 1e-4), ('critic_opt', 'critic', 1e-3)]:
        params = [torch.nn.Parameter(torch.zeros_like(x)) for x in checkpoint[net].values()]
        answer[name] = content_hash(torch.optim.Adam(params, lr=lr).state_dict())
    return answer


def replay_check(a, buf, size, label):
    a.check(set(buf) == set(ARRAYS), label+'/fields')
    for k, x in buf.items():
        a.check(len(x) == size and np.isfinite(x).all(), label+'/'+k+'/shape_finite')
    a.check(buf['state'].shape == (size, 52) and buf['obs'].shape == (size, 52), label+'/state_observation_shape')
    a.check(set(np.unique(buf['done'])) <= {0., 1.}, label+'/terminal_mask')
    a.check(np.abs(buf['user_action']).max() <= 1.+1e-6, label+'/defender_bounds')
    a.check(np.linalg.norm(buf['adv_action'], axis=1).max() <= 1+TOL['executed_rate'], label+'/executed_attack_rate')
    box = np.array([1., 1., .3])
    a.check((np.abs(buf['adv_mu_prev']) <= box+TOL['box']).all(), label+'/prior_bias_box')
    a.check((np.abs(buf['adv_mu_prev']+buf['adv_action']/30.) <= box+TOL['box']).all(), label+'/post_bias_box')


def audit_arm(a, folder, victim, base, warm, updates):
    label = str(folder.relative_to(RUN))
    tr = read(folder/'training_result.json')
    initial = read(folder/'initial_state.json')
    a.check(initial == tr['initial'], label+'/initial_record')
    a.check(initial['networks'] == network_hashes(base), label+'/all_seven_networks_restored')
    a.check(initial['optimizers'] == fresh_optimizer_hashes(base), label+'/fresh_adam')
    a.check(initial['replay'] == content_hash(warm) and initial['replay_size'] == 2048, label+'/common_warmup_restored')
    a.check(content_hash(load_pt(folder/'initial_rng.pt')) == initial['rng'], label+'/initial_rng_hash')
    a.check(initial['total_it'] == base['total_it'] == tr['start_total_it'], label+'/restored_counter')
    a.check(tr['updates'] == updates == tr['online_transitions'], label+'/equal_updates_and_interactions')
    a.check(tr['end_total_it']-tr['start_total_it'] == updates, label+'/exact_update_budget')
    a.check(tr['actor_updates'] == updates//2, label+'/actor_update_budget')
    a.check(tr['replay_size'] == 2048+updates, label+'/replay_size')
    metrics = read(folder/'training_metrics.json')
    a.check(len(metrics) == updates, label+'/metric_count')
    a.check([r['update'] for r in metrics] == list(range(1, updates+1)), label+'/consecutive_updates')
    a.check([r['total_it'] for r in metrics] == list(range(base['total_it']+1, base['total_it']+updates+1)), label+'/consecutive_total_it')
    a.check(sum('actor_loss' in r for r in metrics) == updates//2, label+'/logged_actor_updates')
    a.check(all(('actor_loss' in r) == (r['total_it']%2 == 0) for r in metrics), label+'/policy_freq_two')
    a.check(all(np.isfinite(x) for r in metrics for x in r.values()), label+'/finite_losses')
    endpoint = load_pt(folder/'endpoint.pt')
    a.check(sha(folder/'endpoint.pt') == tr['endpoint_sha256'], label+'/endpoint_hash')
    a.check(network_hashes(endpoint) == tr['final_networks'], label+'/final_network_hashes')
    a.check(endpoint['total_it'] == tr['end_total_it'], label+'/checkpoint_counter')
    for k in ['critic_mode', 'adv_action_mode', 'critic_adv_projection', 'twin_reduce', 'critic_loss', 'adv_stochastic', 'adv_episode_z', 'actor_residual_scale', 'action_semantics']:
        a.check(endpoint[k] == base[k], label+'/restored_metadata/'+k)
    victim_ck = load_pt(victim['checkpoint'])
    frozen = content_hash(victim_ck['user_actor'])
    for k in ['user_actor', 'user_actor_anchor', 'user_actor_target']:
        a.check(content_hash(endpoint[k]) == frozen == initial['networks'][k], label+'/frozen/'+k)
    a.check(tr['fixed_victim']['passed'] and tr['fixed_victim']['expected_weights'] == frozen and all(tr['fixed_victim']['networks'].values()), label+'/frozen_record')
    a.check(tr['final_networks']['adv_actor'] != initial['networks']['adv_actor'], label+'/attacker_changed')
    opt = load_pt(folder/'final_optimizers.pt')
    a.check({k: content_hash(v) for k, v in opt.items()} == tr['final_optimizers'], label+'/final_optimizer_hashes')
    a.check(not opt['user_actor_opt']['state'], label+'/victim_optimizer_unused')
    for key, expected in [('adv_actor_opt', updates//2), ('critic_opt', updates)]:
        states = opt[key]['state'].values()
        a.check(bool(opt[key]['state']) and all(float(x['step']) == expected for x in states), label+'/'+key+'/actual_adam_steps')
    rng = load_pt(folder/'final_rng.pt')
    a.check(content_hash(rng) == tr['final_rng'], label+'/final_rng_hash')
    final_replay = load_npz(folder/'final_replay.npz')
    replay_check(a, final_replay, 2048+updates, label+'/replay')
    a.check(content_hash(final_replay) == tr['final_replay'], label+'/final_replay_hash')
    for k in ARRAYS:
        a.check(np.array_equal(final_replay[k][:2048], warm[k]), label+'/untouched_warmup/'+k)
    return tr


def audit_eval(a, path, victim, seeds, targets):
    ev = read(path)
    label = str(path.relative_to(RUN))
    rows = ev['episodes']
    a.check(len(rows) == ev['episode_queries'] == 32, label+'/queries')
    a.check([r['seed'] for r in rows] == seeds, label+'/fixed_ordered_seeds')
    a.check(ev['simulator_transitions'] == sum(r['steps'] for r in rows), label+'/steps')
    for key, value in ev['summary'].items():
        a.close(value, np.mean([r[key] for r in rows]), label+'/'+key)
    for r in rows:
        name = label+'/'+str(r['seed'])
        a.check(all(np.isfinite(x) for x in r.values() if isinstance(x, (float, int))), name+'/finite')
        if r['seed'] in targets:
            a.close(r['target'], targets[r['seed']], name+'/same_goal', 0., 'paired_goal')
        targets[r['seed']] = r['target']
        a.check(r['dt'] == 1/30 and 0 < r['steps'] <= 603, name+'/time_domain')
        a.close(r['duration_s'], r['dt']*r['steps'], name+'/duration')
        a.check(r['terminated'] or r['truncated'], name+'/final_done')
        a.check(r['operational_failure'] == bool(r['terminated'] or not r['took_off']), name+'/failure')
        a.check(r['mission_success'] == bool(not r['terminated'] and r['truncated'] and r['final_hold_s'] >= 3-1e-9), name+'/mission_success')
        a.close(r['J_user'], r['J_track']+r['J_crash'], name+'/cost_decomposition', 1e-7, 'cost_decomposition')
        a.close(r['J_crash'], 28000*r['terminated'], name+'/crash_cost', 1e-7, 'crash_cost')
        a.close(r['discounted_J_crash'], 28000*r['terminated']*.99**(r['steps']-1), name+'/discounted_crash', 1e-7, 'crash_cost')
        for prefix in ['', 'discounted_']:
            a.close(r[prefix+'J_user']-r[prefix+'J_game'], victim['eta']**2/r['dt']*r[prefix+'mu_energy_m2s'], name+'/'+prefix+'energy_identity', TOL['energy_cost'], 'energy_identity')
    return ev


def main():
    if not (RUN/'results.json').exists() or read(RUN/'results.json')['status'] != 'completed':
        raise RuntimeError('Completed ablation required.')
    torch.set_num_threads(1)
    a = Audit()
    p, manifest, result = [read(RUN/n) for n in ['protocol.json', 'source_manifest.json', 'results.json']]
    artifacts = read(RUN/'artifact_manifest.json')
    for path, expected in manifest['sources'].items():
        a.check(sha(path) == expected, 'source_hash/'+path)
    a.check(sha(RUN/'protocol.json') == manifest['protocol_sha256'], 'protocol_hash')
    actual_files = {str(f.relative_to(RUN)) for f in RUN.rglob('*') if f.is_file() and f.name != 'artifact_manifest.json'}
    a.check(actual_files == set(artifacts), 'artifact_inventory')
    for name, expected in artifacts.items():
        a.check(sha(RUN/name) == expected, 'artifact_hash/'+name)
    source_paths = [Path(x) for x in manifest['sources'] if x.endswith('algos\\rddpg_asym.py') or x.endswith('algos/rddpg_asym.py')]
    a.check(len(source_paths) == 1, 'original_source_unique')
    old, controlled = source_paths[0].read_bytes(), (HERE/'controlled_rddpg_asym.py').read_bytes()
    needle = b'u_tilde = (self._user_policy(next_obs, target=True) + noise_u).clamp('
    replacement = b'u_tilde = (self._user_policy(next_obs, target=True) + self.br_victim_noise_scale * noise_u).clamp('
    a.check(old.count(needle) == 1 and old.replace(needle, replacement) == controlled, 'exact_single_line_change_retains_noise_draw')
    a.check(p['source_change']['original_sha256'] == sha(source_paths[0]) and p['source_change']['controlled_sha256'] == sha(HERE/'controlled_rddpg_asym.py'), 'source_change_hashes')
    a.check(p['training_seeds'] == list(range(26105000, 26105003)) and p['test_seeds'] == list(range(26106000, 26106032)), 'predeclared_seeds')
    a.check(p['updates_per_arm'] == 5000 and p['warmup_transitions'] == 2048 and p['noise_scales'] == [1, 0], 'predeclared_budget')
    hp = p['hyperparameters']
    required = dict(freeze_user=True, target_noise=.2, target_noise_clip=.5, actor_delay=0, policy_freq=2, gamma=.99, batch_size=256, actor_residual_scale=1., adv_stochastic=False, adv_episode_z=False, adv_action_mode='velocity', critic_adv_projection='projected', critic_loss='mse', twin_reduce='min')
    a.check(all(hp[k] == v for k, v in required.items()), 'learning_metadata')
    prior = read(HERE/'run_01/protocol.json')
    a.check(p['victims'] == prior['victims'], 'same_frozen_checkpoints')
    a.check(not set(p['test_seeds']) & set(prior['validation_seeds']+prior['test_seeds']+p['training_seeds']+[p['engineering_seed']]), 'disjoint_holdout')
    victims = {v['id']: v for v in p['victims']}
    bases = {v: load_pt(spec['br_checkpoint']) for v, spec in victims.items()}
    for vid, spec in victims.items():
        a.check(sha(spec['checkpoint']) == spec['checkpoint_sha256'] and sha(spec['br_checkpoint']) == spec['br_checkpoint_sha256'], vid+'/input_checkpoint_hashes')
        a.check(not any('optim' in k.lower() or 'replay' in k.lower() or 'rng' in k.lower() for k in bases[vid]), vid+'/network_only_restart_label')
    engineering = read(RUN/'engineering_result.json')
    a.check(engineering['passed'] and engineering['on_original_bitwise_equal'] and engineering['on_off_initial_and_final_rng_equal'], 'engineering_report')
    evictim = p['victims'][0]
    ewarm = load_npz(RUN/'engineering/warmup_buffer.npz')
    engineering_runs = {}
    for arm in ['controlled_on', 'original_on', 'controlled_off']:
        engineering_runs[arm] = audit_arm(a, RUN/'engineering'/arm, evictim, bases[evictim['id']], ewarm, 100)
    for key in ['initial', 'final_networks', 'final_optimizers', 'final_rng', 'final_replay']:
        a.check(engineering_runs['controlled_on'][key] == engineering_runs['original_on'][key], 'original_controlled_ON_bitwise/'+key)
    for key in ['initial', 'final_rng']:
        a.check(engineering_runs['controlled_on'][key] == engineering_runs['controlled_off'][key], 'engineering_ON_OFF_common/'+key)
    a.check(engineering_runs['controlled_on']['final_networks']['critic'] != engineering_runs['controlled_off']['final_networks']['critic'], 'engineering_intervention_changes_learning')
    pair_effects, total_queries, targets = [], 0, {}
    for vid, victim in victims.items():
        baseline = audit_eval(a, RUN/'baseline'/vid/'evaluation.json', victim, p['test_seeds'], targets)
        total_queries += 32
        reported = next(r for r in result['summaries'] if r['victim'] == vid)
        a.check(reported['original_BR'] == baseline['summary'], vid+'/original_reference_summary')
        local_effects, evals = [], {0: [], 1: []}
        for seed in p['training_seeds']:
            folder = RUN/'pairs'/f'{vid}__{seed}'
            warm, info = load_npz(folder/'warmup_buffer.npz'), read(folder/'warmup.json')
            replay_check(a, warm, 2048, vid+'/'+str(seed)+'/warmup')
            a.check(info['transitions'] == 2048 and info['content_sha256'] == content_hash(warm) and info['file_sha256'] == sha(folder/'warmup_buffer.npz'), vid+'/'+str(seed)+'/warmup_hashes')
            pair = read(folder/'pair_result.json')
            arms, evaluations = {}, {}
            for scale in [1, 0]:
                af = folder/f'noise_{scale}'
                tr = audit_arm(a, af, victim, bases[vid], warm, 5000)
                a.check(tr['noise_scale'] == scale and tr['seed'] == seed and tr['victim'] == vid and not tr['original_source'], str(af)+'/arm_identity')
                ev = audit_eval(a, af/'evaluation.json', victim, p['test_seeds'], targets)
                a.check(pair['arms'][str(scale)] == dict(training=tr, evaluation=ev), str(af)+'/pair_record')
                arms[scale], evaluations[scale] = tr, ev
                evals[scale].append(ev)
                total_queries += 32
            a.check(arms[1]['initial'] == arms[0]['initial'], vid+'/'+str(seed)+'/identical_initial_state')
            a.check(arms[1]['final_rng'] == arms[0]['final_rng'], vid+'/'+str(seed)+'/identical_final_rng_draw_budget')
            delta = {}
            for metric in pair['paired_goal_differences']:
                vector = [float(off[metric])-float(on[metric]) for off, on in zip(evaluations[0]['episodes'], evaluations[1]['episodes'])]
                a.close(pair['paired_goal_differences'][metric], vector, vid+'/'+str(seed)+'/'+metric+'/paired_vector')
                delta[metric] = float(np.mean(vector))
                a.close(pair['noise_off_minus_on'][metric], delta[metric], vid+'/'+str(seed)+'/'+metric+'/paired_mean')
            seed_report = next(r for r in reported['seed_results'] if r['training_seed'] == seed)
            a.check(seed_report['on'] == evaluations[1]['summary'] and seed_report['off'] == evaluations[0]['summary'], vid+'/'+str(seed)+'/reported_seed_summaries')
            for metric in delta:
                a.close(seed_report['off_minus_on'][metric], delta[metric], vid+'/'+str(seed)+'/'+metric+'/reported_effect')
            local_effects.append(delta)
            pair_effects.append(dict(victim=vid, seed=seed, off_minus_on=delta))
        for metric in local_effects[0]:
            values = [d[metric] for d in local_effects]
            a.close(reported['off_minus_on_mean'][metric], np.mean(values), vid+'/'+metric+'/three_seed_mean')
            a.close(reported['off_minus_on_seed_sd'][metric], np.std(values, ddof=1), vid+'/'+metric+'/three_seed_sd')
            for scale, name in [(1, 'on_mean'), (0, 'off_mean')]:
                a.close(reported[name][metric], np.mean([ev['summary'][metric] for ev in evals[scale]]), vid+'/'+metric+'/'+name)
    a.check(total_queries == result['test_episodes'] == p['planned_test_episodes'] == 448, 'total_test_queries')
    a.check(result['updates'] == 60000 and result['trained_arms'] == 12 and result['paired_seeds'] == 6, 'total_training_budget')
    a.check(len(list((RUN/'pairs').glob('*/pair_result.json'))) == 6, 'pair_file_count')
    gate = read(HERE/'ablation_investment_gate.json')
    gate_results = []
    for r in result['summaries']:
        effects = [x['off_minus_on']['discounted_J_game'] for x in r['seed_results']]
        fraction = r['off_minus_on_mean']['discounted_J_game']/abs(r['on_mean']['discounted_J_game'])
        gate_results.append(dict(victim=r['victim'], relative_mean_improvement=fraction, positive_training_seeds=sum(v > 0 for v in effects), meets_predeclared_practical_gate=bool(fraction >= gate['minimum_relative_mean_improvement'] and sum(v > 0 for v in effects) >= 2)))
    report = dict(passed=not a.failures, checks=a.count, failures=a.failures, maximum_absolute_residuals=a.errors,
                  created_utc=datetime.now(timezone.utc).isoformat(), verifier_sha256=sha(__file__),
                  tolerances=TOL, source_files_verified=len(manifest['sources']), artifact_files_verified=len(artifacts),
                  protocol_sha256=sha(RUN/'protocol.json'), artifact_manifest_sha256=sha(RUN/'artifact_manifest.json'),
                  investment_gate_sha256=sha(HERE/'ablation_investment_gate.json'), training_updates=60000,
                  engineering_training_updates=300, warmup_transitions_per_pair=2048,
                  test_episodes=total_queries, recomputed_pair_effects=pair_effects, practical_gate_results=gate_results,
                  limitations=['Consistency audit of saved evidence and source; no independent retraining or simulation.',
                               'Six paired runs are three attacker training seeds for each of two fixed defender checkpoints, not six sampled tasks.',
                               'No historical optimizer/replay/RNG was restored; network and counter restoration is not original training resumption.',
                               'RNG equality controls draws; post-update replay and environment trajectories may diverge as treatment consequences.',
                               'No full test traces were stored for this ablation; evaluation episode rows are reaggregated and checked algebraically.',
                               'The practical gate controls follow-up investment; failure does not establish absence of longer-training or from-scratch effects.'])
    (HERE/'ablation_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k: report[k] for k in ['passed', 'checks', 'failures', 'maximum_absolute_residuals', 'source_files_verified', 'artifact_files_verified', 'test_episodes', 'practical_gate_results']}, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
