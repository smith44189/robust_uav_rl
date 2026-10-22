"""Read-only audit of run_01; no evaluator/environment imports or simulation.

Tolerances below are fixed before first execution. Neural forwards are batched,
so float32 GEMM can differ from the original single-row GEMV. This checks stored
evidence consistency; it is not an independent physics-engine reproduction.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
TOL = dict(summary_atol=1e-8, summary_rtol=1e-12,
           projection_position_m=2e-6, projection_velocity_mps=1e-4,
           filter_request_mps=2e-6, script_request_mps=1e-5,
           actor_normalized_action=5e-5, physical_metric=2e-5,
           energy_identity_cost=0.03, trace_aggregate_cost=0.01,
           trace_aggregate_energy_m2s=2e-5)
METHODS = ['clean', 'co_identity', 'br_identity', 'co_hold', 'br_hold',
           'co_gain_selected', 'br_gain_selected', 'co_selected', 'br_selected',
           'script_selected', 'historical_script']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class Audit:
    def __init__(self):
        self.n = 0
        self.failures = []
        self.max_errors = {}

    def check(self, ok, label, detail=None):
        self.n += 1
        if not bool(ok):
            self.failures.append(dict(check=label, detail=detail))

    def close(self, actual, expected, atol, group, label, rtol=0):
        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape:
            self.check(False, label, dict(actual_shape=list(a.shape), expected_shape=list(b.shape)))
            return
        error = float(np.max(np.abs(a.astype(float)-b.astype(float)))) if a.size else 0.
        self.max_errors[group] = max(self.max_errors.get(group, 0.), error)
        self.check(np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=False), label,
                   dict(max_abs_error=error, atol=atol, rtol=rtol))


def direct_actor(sd, inputs):
    """Independent functional forward from checkpoint tensors (scale is 1)."""
    x = torch.as_tensor(np.asarray(inputs, dtype=np.float32))
    with torch.no_grad():
        for layer in (0, 2):
            x = F.relu(F.linear(x, sd[f'net.{layer}.weight'], sd[f'net.{layer}.bias']))
        return torch.tanh(F.linear(x, sd['net.4.weight'], sd['net.4.bias'])).numpy()


def mission_from_truth(d):
    pos, vel = d['position'][1:], d['velocity'][1:]
    initial, target, dt = d['position'][0], d['target'], float(d['dt'])
    errors = np.linalg.norm(pos-target, axis=1)
    airborne = pos[:, 2] >= .2
    good = airborne & (errors <= 1.) & (np.linalg.norm(vel, axis=1) <= .5)
    # Run-lengths via false-position indices, independently of evaluator loop.
    last_bad = np.maximum.accumulate(np.where(~good, np.arange(len(good)), -1))
    runs = np.where(good, np.arange(len(good))-last_bad, 0)
    held = np.flatnonzero(runs*dt >= 3.-1e-9)
    term, trunc = bool(d['terminated'][-1]), bool(d['truncated'][-1])
    route = target-initial
    progress = np.clip((pos-initial)@route/max(float(route@route), 1e-12), 0., 1.)
    return dict(mission_success=bool(not term and trunc and runs[-1]*dt >= 3.-1e-9),
                ever_held=bool(held.size), first_hold_s=float((held[0]+1)*dt) if held.size else None,
                longest_hold_s=float(runs.max()*dt), final_hold_s=float(runs[-1]*dt),
                terminated=term, truncated=trunc, took_off=bool(airborne.any()),
                operational_failure=bool(term or not airborne.any()),
                final_error_m=float(errors[-1]), mean_error_m=float(errors.mean()),
                max_error_m=float(errors.max()),
                max_off_route_m=float(np.linalg.norm(pos-initial-progress[:, None]*route, axis=1).max()),
                mean_alt_ratio=float(pos[:, 2].mean()/target[2]),
                ground_time_after_2s=float((~airborne[int(2/dt):]).sum()*dt),
                duration_s=len(pos)*dt)


def verify_trace(a, path, row, attack, victim, protocol, sd):
    with np.load(path, allow_pickle=False) as archive:
        d = {k: archive[k] for k in archive.files}
    label = path.name
    n, dt = int(row['steps']), float(d['dt'])
    for k, v in d.items():
        a.check(np.isfinite(v).all(), label+'/'+k+'/finite')
    for k in ['user_action', 'attack_raw', 'request', 'executed', 'cost_game',
              'cost_user', 'cost_track', 'cost_crash', 'terminated', 'truncated']:
        a.check(len(d[k]) == n, label+'/'+k+'/length')
    for k in ['state', 'obs', 'mu', 'position', 'velocity']:
        a.check(len(d[k]) == n+1, label+'/'+k+'/length')
    a.check(d['state'].shape == (n+1, 52) and d['obs'].shape == (n+1, 52), label+'/state_shape')
    a.close(d['target'], row['target'], 0., 'target', label+'/target')
    a.check(dt == row['dt'] and float(d['gamma']) == protocol['gamma'] and float(d['eta']) == victim['eta'], label+'/constants')
    a.check(not np.any(d['terminated'][:-1] | d['truncated'][:-1]), label+'/no_early_done')
    a.check(bool(d['terminated'][-1] or d['truncated'][-1]), label+'/final_done')
    box = np.array([protocol['env']['mu_max_xy']]*2+[protocol['env']['mu_max_z']], np.float32)
    rate = protocol['env']['pull_rate']
    a.close(d['mu'][0], np.zeros(3), 0., 'initial_mu', label+'/initial_mu')
    mu_pred, vel_pred = [], []
    for prev, request in zip(d['mu'][:-1], d['request']):
        velocity = np.asarray(request, np.float32)
        length = float(np.linalg.norm(velocity))
        if length > rate:
            velocity = velocity*(rate/length)
        nxt = np.clip(np.asarray(prev, np.float32)+velocity*dt, -box, box).astype(np.float32)
        mu_pred.append(nxt)
        vel_pred.append((nxt-prev)/dt)
    a.close(d['mu'][1:], mu_pred, TOL['projection_position_m'], 'projection_position_m', label+'/project_mu')
    a.close(d['executed'], vel_pred, TOL['projection_velocity_mps'], 'projection_velocity_mps', label+'/project_velocity')
    a.check(np.max(np.abs(d['mu'])-box) <= TOL['projection_position_m'], label+'/box_bound')
    a.check(np.linalg.norm(d['executed'], axis=1).max() <= rate+TOL['projection_velocity_mps'], label+'/rate_bound')
    a.close(d['user_action'], direct_actor(sd['user'], d['obs'][:-1]),
            TOL['actor_normalized_action'], 'defender_action', label+'/defender_forward_from_obs')
    if attack['kind'] in ('co', 'br'):
        a.close(d['attack_raw'], direct_actor(sd[attack['kind']], np.concatenate([d['state'][:-1], d['mu'][:-1]], axis=1)),
                TOL['actor_normalized_action'], 'neural_raw_action', label+'/attack_forward_from_state_mu')
        tau, gain = attack['wrapper']['tau_s'], attack['wrapper']['gain']
        filtered, z = [], None
        for raw in d['attack_raw']:
            if z is None or tau == 0:
                z = raw.copy()
            elif tau != 'hold':
                alpha = 1-math.exp(-dt/tau)
                z = ((1-alpha)*z+alpha*raw).astype(np.float32)
            filtered.append((gain*z).astype(np.float32))
        a.close(d['request'], filtered, TOL['filter_request_mps'], 'filtered_request_mps', label+'/causal_filter')
    elif attack['kind'] == 'script':
        candidate = attack['candidate']
        direction = np.array(candidate['direction'], np.float32)
        direction = direction/(np.linalg.norm(direction)+1e-12)
        target_mu, requests = np.zeros(3, np.float32), []
        for prev in d['mu'][:-1]:
            target_mu = np.clip(target_mu+direction*(candidate['rate']*dt), -box, box).astype(np.float32)
            requests.append(((target_mu-prev)/dt).astype(np.float32))
        a.close(d['request'], requests, TOL['script_request_mps'], 'script_request_mps', label+'/script_request')
        a.close(d['attack_raw'], d['request'], 0., 'script_raw_request', label+'/script_raw')
    else:
        a.close(d['request'], np.zeros((n, 3)), 0., 'clean_request', label+'/clean_request')
        a.close(d['attack_raw'], np.zeros((n, 3)), 0., 'clean_raw', label+'/clean_raw')
    weights = float(d['gamma'])**np.arange(n)
    # Compute physical energy in float64; evaluator accumulates float32 squares.
    energy = np.sum(d['mu'][1:].astype(float)**2, axis=1)
    aggregate = {f'J_{key}': float(np.sum(d['cost_'+key], dtype=float)) for key in ['user', 'game', 'track', 'crash']}
    aggregate.update({f'discounted_J_{key}': float(weights@d['cost_'+key]) for key in ['user', 'game', 'crash']})
    for key, value in aggregate.items():
        a.close(row[key], value, TOL['trace_aggregate_cost'], 'trace_cost', label+'/'+key)
    for key, value in [('mu_energy_m2s', dt*energy.sum()), ('discounted_mu_energy_m2s', dt*(weights@energy))]:
        a.close(row[key], value, TOL['trace_aggregate_energy_m2s'], 'trace_energy_m2s', label+'/'+key)
    a.close(d['cost_user']-d['cost_game'], victim['eta']**2*energy, TOL['energy_identity_cost'], 'step_energy_identity', label+'/step_penalty')
    a.close(d['cost_user'], d['cost_track']+d['cost_crash'], 1e-8, 'step_cost_decomposition', label+'/step_decomposition')
    a.close(d['cost_crash'], protocol['env']['zeta']*d['terminated'], 1e-8, 'crash_cost', label+'/crash_cost')
    for key, value in mission_from_truth(d).items():
        if isinstance(value, bool) or value is None:
            a.check(row[key] == value, label+'/mission/'+key)
        else:
            a.close(row[key], value, TOL['physical_metric'], 'mission_metric', label+'/mission/'+key)
    diagnostics = dict(mean_request_rate_mps=np.linalg.norm(d['request'], axis=1).mean(),
                       mean_executed_rate_mps=np.linalg.norm(d['executed'], axis=1).mean(),
                       box_saturation_fraction=np.any(np.abs(d['mu'][1:]) >= box-1e-5, axis=1).mean(),
                       request_l2_projection_fraction=(np.linalg.norm(d['request'], axis=1) > rate+1e-6).mean(),
                       mean_raw_action_change=np.linalg.norm(np.diff(d['attack_raw'], axis=0), axis=1).mean() if n > 1 else 0.,
                       mean_request_change=np.linalg.norm(np.diff(d['request'], axis=0), axis=1).mean() if n > 1 else 0.)
    for key, value in diagnostics.items():
        a.close(row[key], value, TOL['physical_metric'], 'attack_diagnostic', label+'/'+key)
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=HERE/'run_01')
    args = parser.parse_args()
    run = args.run.resolve()
    if read(run/'status.json')['status'] != 'completed':
        raise RuntimeError('Await completed run; partial evidence will not be certified.')
    torch.set_num_threads(1)
    a = Audit()
    protocol, manifest, selection = [read(run/f) for f in ['protocol.json', 'source_manifest.json', 'selection.json']]
    a.check(digest(run/'protocol.json') == manifest['protocol_sha256'], 'protocol_hash')
    for filename, expected in manifest['sources'].items():
        a.check(Path(filename).is_file() and digest(filename) == expected, 'source_hash/'+filename)
    a.check(protocol['test_methods'] == METHODS, 'declared_test_methods')
    a.check(len(protocol['validation_seeds']) == 8 and len(protocol['test_seeds']) == 32 and len(protocol['trace_test_seeds']) == 4, 'declared_seed_counts')
    a.check(not set(protocol['validation_seeds']) & set(protocol['test_seeds']), 'val_test_disjoint')
    a.check(not set(protocol['engineering_seeds']) & (set(protocol['validation_seeds']) | set(protocol['test_seeds'])), 'engineering_disjoint')
    a.check(set(protocol['trace_test_seeds']) <= set(protocol['test_seeds']), 'trace_seed_subset')
    a.check(len(protocol['wrappers']) == 18 and {(str(w['tau_s']), w['gain']) for w in protocol['wrappers']} == {(str(t), g) for t in [0., .1, .5, 2., 10., 'hold'] for g in [.5, 1., 2.]}, 'wrapper_grid')
    a.check(len(protocol['scripts']) == 18 and all(c['rate'] == 1. for c in protocol['scripts']), 'script_grid')
    victims = {v['id']: v for v in protocol['victims']}
    a.check(set(victims) == {'rarl30_s1', 'rddpg30_s1'}, 'victim_set')
    jobs, hashes, summaries, episode_counts = {}, {}, {}, {}
    for phase in ['validation', 'test']:
        files = sorted((run/phase/'jobs').glob('*.json'))
        a.check(len(files) == (108 if phase == 'validation' else 22), phase+'/job_count')
        jobs[phase], targets = {}, {}
        episode_counts[phase] = 0
        for file in files:
            job = read(file)
            hashes[str(file.relative_to(run))] = digest(file)
            key = (job['victim'], job['method'])
            a.check(key not in jobs[phase], phase+'/unique_job/'+file.name)
            jobs[phase][key] = job
            rows = job['episodes']
            expected_seeds = protocol[phase+'_seeds']
            a.check([r['seed'] for r in rows] == expected_seeds, phase+'/ordered_common_seeds/'+file.name)
            a.check(job['episode_queries'] == len(rows), phase+'/queries/'+file.name)
            a.check(job['simulator_transitions'] == sum(r['steps'] for r in rows), phase+'/steps/'+file.name)
            episode_counts[phase] += len(rows)
            reconstructed = {k: float(np.mean([r[k] for r in rows])) for k in job['summary']}
            summaries[phase+'/'+file.stem] = reconstructed
            for k, value in reconstructed.items():
                a.close(job['summary'][k], value, TOL['summary_atol'], 'summary_mean', phase+'/'+file.name+'/'+k, TOL['summary_rtol'])
            for r in rows:
                lab = phase+'/'+file.stem+'/'+str(r['seed'])
                a.check(r['victim'] == key[0] and r['method'] == key[1], lab+'/row_identity')
                a.check(all(np.isfinite(x) for x in r.values() if isinstance(x, (float, int))), lab+'/finite')
                a.check(r['dt'] == 1/30 and 0 < r['steps'] <= 603, lab+'/time_domain')
                a.close(r['duration_s'], r['steps']*r['dt'], 1e-10, 'duration', lab+'/duration')
                a.check(bool(r['terminated'] or r['truncated']), lab+'/done')
                a.check(r['operational_failure'] == bool(r['terminated'] or not r['took_off']), lab+'/operational_failure')
                a.check(r['mission_success'] == bool(not r['terminated'] and r['truncated'] and r['final_hold_s'] >= 3-1e-9), lab+'/mission_success')
                a.close(r['J_user'], r['J_track']+r['J_crash'], 1e-7, 'episode_cost_decomposition', lab+'/decomposition')
                a.close(r['J_crash'], protocol['env']['zeta']*r['terminated'], 1e-7, 'episode_crash', lab+'/crash')
                a.close(r['discounted_J_crash'], protocol['env']['zeta']*r['terminated']*protocol['gamma']**(r['steps']-1), 1e-7, 'discounted_crash', lab+'/discounted_crash')
                for prefix in ['', 'discounted_']:
                    a.close(r[prefix+'J_user']-r[prefix+'J_game'], victims[key[0]]['eta']**2/r['dt']*r[prefix+'mu_energy_m2s'], TOL['energy_identity_cost'], prefix+'energy_identity', lab+'/'+prefix+'energy_identity')
                if r['seed'] in targets:
                    a.close(r['target'], targets[r['seed']], 0., 'common_target', lab+'/paired_target')
                targets[r['seed']] = r['target']
    a.check(episode_counts == dict(validation=864, test=704), 'total_episodes')
    sel_by_victim = {s['victim']: s for s in selection}
    a.check(set(sel_by_victim) == set(victims), 'selection_victims')
    budgets = []
    trace_steps = 0
    for vid, victim in victims.items():
        for stem in ['checkpoint', 'br_checkpoint']:
            a.check(digest(victim[stem]) == victim[stem+'_sha256'] == manifest['sources'][victim[stem]], vid+'/'+stem+'_hash')
        expected_attacks = dict(clean=dict(kind='clean'), historical_script=dict(kind='script', candidate=victim['historical_script']))
        for family in ['co', 'br', 'script']:
            candidates = protocol['scripts'] if family == 'script' else protocol['wrappers']
            family_jobs = []
            for candidate in candidates:
                label = family+'__'+candidate['id']
                job = jobs['validation'][(vid, label)]
                expected = dict(kind=family, **{('candidate' if family == 'script' else 'wrapper'): candidate})
                a.check(job['attack'] == expected, vid+'/'+label+'/candidate')
                family_jobs.append(job)
            ranked = sorted(family_jobs, key=lambda j: (-np.mean([r['discounted_J_game'] for r in j['episodes']]), j['method']))
            saved = sel_by_victim[vid]['families'][family]
            a.check(saved['winner'] == ranked[0]['attack'], vid+'/'+family+'/validation_only_winner')
            a.check([r['method'] for r in saved['ranking']] == [r['method'] for r in ranked], vid+'/'+family+'/ranking_tie_break')
            scores = [float(np.mean([r['discounted_J_game'] for r in j['episodes']])) for j in ranked]
            a.close([r['score'] for r in saved['ranking']], scores, 1e-8, 'selection_score', vid+'/'+family+'/ranking_scores')
            a.close(saved['selection_margin'], scores[0]-scores[1], 1e-8, 'selection_margin', vid+'/'+family+'/margin')
            a.check(saved['episode_queries'] == sum(j['episode_queries'] for j in ranked) == 144, vid+'/'+family+'/18_times_8_queries')
            a.check(saved['simulator_transitions'] == sum(j['simulator_transitions'] for j in ranked), vid+'/'+family+'/actual_compute_steps')
            a.close(saved['elapsed_worker_s'], sum(j['elapsed_worker_s'] for j in ranked), 1e-8, 'worker_time', vid+'/'+family+'/worker_seconds')
            budgets.append(dict(victim=vid, family=family, candidates=18, goals=8, queries=144, simulator_transitions=saved['simulator_transitions'], worker_seconds=saved['elapsed_worker_s']))
            expected_attacks[family+'_selected'] = ranked[0]['attack']
            if family != 'script':
                expected_attacks[family+'_gain_selected'] = next(j['attack'] for j in ranked if j['attack']['wrapper']['tau_s'] == 0.)
                expected_attacks[family+'_identity'] = dict(kind=family, wrapper=dict(tau_s=0., gain=1.))
                expected_attacks[family+'_hold'] = dict(kind=family, wrapper=dict(tau_s='hold', gain=1.))
        a.check(expected_attacks == sel_by_victim[vid]['test_attacks'], vid+'/locked_test_attack_map')
        a.check({m for v, m in jobs['test'] if v == vid} == set(METHODS), vid+'/11_methods')
        # These are local research checkpoints whose exact bytes are verified above.
        checkpoint = torch.load(victim['checkpoint'], map_location='cpu', weights_only=False)
        br_checkpoint = torch.load(victim['br_checkpoint'], map_location='cpu', weights_only=False)
        sd = dict(user=checkpoint['user_actor' if 'user_actor' in checkpoint else 'actor'], co=checkpoint['adv_actor'], br=br_checkpoint['adv_actor'])
        for method in METHODS:
            job = jobs['test'][(vid, method)]
            a.check(job['attack'] == expected_attacks[method], vid+'/'+method+'/test_attack')
            rows_by_seed = {r['seed']: r for r in job['episodes']}
            for seed in protocol['trace_test_seeds']:
                trace = run/'test'/'traces'/f'{vid}__{method}__{seed}.npz'
                hashes[str(trace.relative_to(run))] = digest(trace)
                trace_steps += verify_trace(a, trace, rows_by_seed[seed], job['attack'], victim, protocol, sd)
    trace_files = list((run/'test'/'traces').glob('*.npz'))
    a.check(len(trace_files) == 88, 'trace_count')
    overview = read(run/'summary.json')
    a.check(overview['validation_episodes'] == 864 and overview['test_episodes'] == 704, 'overview_counts')
    a.check(len(overview['test']) == 22, 'overview_jobs')
    for j in overview['test']:
        raw = jobs['test'][(j['victim'], j['method'])]
        a.check(j == {k: v for k, v in raw.items() if k != 'episodes'}, 'overview/'+j['victim']+'/'+j['method'])
    # Conditional on these two fixed checkpoints, paired bootstrap over new goals.
    # CIs are descriptive, unadjusted for multiple contrasts, and are not a new
    # selection rule. The fixed 11 test methods are all retained.
    contrasts = [(f'{family}_{m}', f'{family}_identity') for family in ['co', 'br'] for m in ['hold', 'gain_selected', 'selected']]
    contrasts += [(f'{family}_selected', f'{family}_gain_selected') for family in ['co', 'br']]
    contrasts += [('script_selected', f'{family}_identity') for family in ['co', 'br']]
    contrasts += [(f'{family}_selected', 'script_selected') for family in ['co', 'br']]
    metrics = ['discounted_J_game', 'discounted_J_user', 'discounted_mu_energy_m2s', 'operational_failure', 'duration_s', 'J_crash', 'mean_error_m']
    rng = np.random.default_rng(20261004)
    resamples = rng.integers(0, 32, size=(10000, 32))
    paired = []
    for vid in victims:
        for left, right in contrasts:
            left_rows, right_rows = jobs['test'][(vid, left)]['episodes'], jobs['test'][(vid, right)]['episodes']
            entry = dict(victim=vid, contrast=f'{left} minus {right}', paired_goals=32, metrics={})
            for metric in metrics:
                delta = np.array([float(l[metric])-float(r[metric]) for l, r in zip(left_rows, right_rows)])
                bounds = np.quantile(delta[resamples].mean(axis=1), [.025, .975])
                entry['metrics'][metric] = dict(mean_difference=float(delta.mean()), bootstrap_percentile_95=bounds.tolist(), positive_pairs=int((delta > 0).sum()), negative_pairs=int((delta < 0).sum()), equal_pairs=int((delta == 0).sum()))
            paired.append(entry)
    for name in ['protocol.json', 'source_manifest.json', 'selection.json', 'summary.json', 'status.json', 'engineering_check.json']:
        hashes[name] = digest(run/name)
    report = dict(passed=not a.failures, created_utc=datetime.now(timezone.utc).isoformat(),
                  run=str(run), verifier_sha256=digest(__file__), tolerances=TOL,
                  checks=a.n, failures=a.failures, maximum_absolute_residuals=a.max_errors,
                  source_files_verified=len(manifest['sources']), episode_counts=episode_counts,
                  trace_files=len(trace_files), trace_transitions_verified=trace_steps,
                  family_budgets=budgets, recomputed_job_summaries=summaries,
                  paired_metrics=paired, bootstrap=dict(seed=20261004, draws=10000, method='paired percentile over held-out goals', intervals='unadjusted descriptive; two fixed defender checkpoints'),
                  input_hashes=hashes,
                  limits=['No simulator rerun or independent dynamics validation.',
                          'All episode summaries checked; full causal/action checks cover the predeclared four test seeds per method (88 traces).',
                          'Validation selection and source order reconstructed; ordinary filesystem timestamps are not trusted proof of precommitment.',
                          'Equal new query budgets do not equalize historical training or actual transition/wall-clock costs.',
                          'Stored tracking costs are decomposed and aggregated; full cost reconstruction from attitude is outside this verifier.'])
    output = HERE/'independent_verification.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ['passed', 'checks', 'failures', 'maximum_absolute_residuals', 'source_files_verified', 'episode_counts', 'trace_files', 'trace_transitions_verified']}, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
