"""Auditable fixed-direction/rate search using the historical 108 candidates.

This is finite scripted search, not a worst-case certificate. Validation picks
attacks; disjoint test episodes report those fixed attacks, without reranking.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import statistics as st
import time

import numpy as np
import torch

from robust_uav_rl.envs import JammingDroneEnv, SlowDriftSpoofer
from robust_uav_rl.eval.mission_phase6 import BASE_ENV, MISSION, load_actor, mission_metrics, sha256


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def candidates():
    dirs = []
    for i, label in enumerate(('E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE')):
        angle = i*np.pi/4
        dirs.append((label, [np.cos(angle), np.sin(angle), 0.]))
    dirs.extend([('up', [0., 0., 1.]), ('down', [0., 0., -1.])])
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                direction = np.array([sx, sy, .3*sz])
                dirs.append((f'corner_{sx}_{sy}_{sz}', (direction/np.linalg.norm(direction)).tolist()))
    return [dict(id=f'd{i:02d}_v{j}', direction_name=name, direction=list(d), rate=v)
            for i, (name, d) in enumerate(dirs)
            for j, v in enumerate((.05, .105, .15, .2, .3, 1.))]


def rollout(env, actor, candidate, seeds, attacker=None, gamma=.99):
    """Evaluate a fixed script or a deterministic [state, previous mu] attacker.

    Defaults preserve the historical scripted protocol. Discounted finite-horizon
    returns are diagnostics, not bootstrap-corrected Q values.
    """
    if attacker is not None and candidate is not None:
        raise ValueError('Choose a script or a neural attacker, not both')
    rows = []
    for seed in seeds:
        state, obs, _ = env.reset(seed=seed)
        initial = env._getDroneStateVector(0)[:3].copy()
        sp = None if candidate is None else SlowDriftSpoofer(
            mu_max_xy=1., mu_max_z=.3, drift_rate=candidate['rate'],
            ctrl_freq=int(env.CTRL_FREQ), direction=np.asarray(candidate['direction']),
            rng=np.random.RandomState(seed))
        if sp:
            sp.reset()
        pos, vel, errors = [], [], []
        totals = dict(J_user=0., J_game=0., J_track=0., J_position=0., J_velocity=0.,
                      J_attitude=0., J_crash=0., discounted_J_user=0., discounted_J_game=0.,
                      mu_energy_m2s=0.)
        # Presentation diagnostic: exclude the first 5 s (the commanded transit)
        # and retain the original pure tracking cost thereafter.  This is not used
        # in attack selection or in any training objective.
        post5_track = []
        wall = z_wall = rate_hit = 0
        mean_mu = mean_request = mean_rate = 0.
        for k in range(int(20*env.CTRL_FREQ)+3):
            with torch.no_grad():
                u = actor(torch.as_tensor(obs).unsqueeze(0)).numpy()[0]
            if attacker is not None:
                with torch.no_grad():
                    inp = torch.as_tensor(np.concatenate([state, env._mu]))
                    request = attacker(inp.unsqueeze(0)).numpy()[0]
            else:
                request = np.zeros(3, np.float32) if sp is None else env.mu_dot_from_target(sp.step())
            state, obs, game, term, trunc, info = env.step(u, request)
            truth = env._getDroneStateVector(0)
            pos.append(np.asarray(info['pos']))
            vel.append(truth[10:13].copy())
            errors.append(float(np.linalg.norm(info['pos_error'])))
            totals['J_user'] += float(env._last_c_user)
            totals['J_game'] += float(game)
            totals['J_track'] += float(env._last_c_track)
            totals['J_position'] += float(env._last_cp)
            totals['J_velocity'] += float(env._last_cv)
            totals['J_attitude'] += float(env._last_cro)
            totals['J_crash'] += float(env._last_c_user-env._last_c_track)
            if k * env._ctrl_dt >= 5.0:
                post5_track.append(float(env._last_c_track))
            totals['discounted_J_user'] += gamma**k * float(env._last_c_user)
            totals['discounted_J_game'] += gamma**k * float(game)
            mu = np.asarray(info['mu'])
            md = float(np.linalg.norm(info['mu_dot']))
            totals['mu_energy_m2s'] += float(mu @ mu)*env._ctrl_dt
            mean_mu += float(np.linalg.norm(mu))
            mean_request += float(np.linalg.norm(request))
            mean_rate += md
            hit = np.abs(mu) >= env._mu_max_vec-1e-5
            wall += int(hit.any())
            z_wall += int(hit[2])
            rate_hit += int(md >= env._pull_rate-1e-5)
            if term or trunc:
                break
        if not (term or trunc):
            raise RuntimeError('Episode exceeded horizon')
        n = len(pos)
        row = mission_metrics(pos, vel, errors, initial, env.target_pos, env._ctrl_dt, term, trunc)
        row.update(totals)
        row.update(seed=int(seed), target=env.target_pos.tolist(), steps=n,
                   operational_failure=bool(term or not row['took_off']),
                   track_per_step=totals['J_track']/n, mean_mu_m=mean_mu/n,
                   post5_track_per_step=(float(np.mean(post5_track)) if post5_track else None),
                   post5_track_steps=len(post5_track),
                   mean_request_rate_mps=mean_request/n, mean_executed_rate_mps=mean_rate/n,
                   box_saturation_fraction=wall/n, z_saturation_fraction=z_wall/n,
                   rate_saturation_fraction=rate_hit/n)
        assert abs(row['J_user']-row['J_track']-row['J_crash']) < 1e-5
        if env._eta_dot == 0.:
            assert abs(row['J_user']-row['J_game']-env._eta**2/env._ctrl_dt*row['mu_energy_m2s']) < .02
        assert abs(row['J_crash'] - (env._zeta if term else 0.)) < 1e-5
        rows.append(row)
    keys = ('J_user', 'J_game', 'J_track', 'J_position', 'J_velocity', 'J_attitude', 'J_crash',
            'discounted_J_user', 'discounted_J_game', 'mission_success', 'operational_failure',
            'terminated', 'took_off', 'duration_s', 'mean_error_m', 'final_error_m',
            'track_per_step', 'post5_track_per_step', 'mu_energy_m2s', 'box_saturation_fraction', 'z_saturation_fraction',
            'mean_mu_m', 'mean_request_rate_mps', 'mean_executed_rate_mps')
    return dict(candidate=candidate, seeds=list(seeds), episodes=rows,
                summary={key: st.fmean(float(r[key]) for r in rows) for key in keys})


def prepare(output, bridge, workers, smoke=False):
    if output.exists():
        raise FileExistsError(output)
    original = read(bridge)
    output.mkdir(parents=True)
    package = Path(__file__).resolve().parents[1]
    hashes = {}
    for path in sorted(package.rglob('*.py')):
        rel = Path('robust_uav_rl')/path.relative_to(package)
        target = output/'source'/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(rel)] = sha256(target)
    policies = []
    for r in original['rows']:
        if r['stage'] != 'selected':
            continue
        assert sha256(r['checkpoint']) == r['checkpoint_sha256']
        policies.append(dict(id=f"{r['era']}_{r['arm']}_s{r['seed']}",
                             era=r['era'], arm=r['arm'], seed=r['seed'],
                             checkpoint=r['checkpoint'], checkpoint_sha256=r['checkpoint_sha256']))
    # Interleave all arms for each seed so early progress does not cover only one model.
    policies.sort(key=lambda r:(r['seed'], r['era'], r['arm']))
    if smoke:
        policies = policies[:2]
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), workers=workers,
                smoke=smoke,
                source_sha256=hashes, bridge_manifest=str(bridge), bridge_sha256=sha256(bridge),
                policies=policies, candidates=candidates(), env=BASE_ENV, mission=MISSION,
                validation_seeds=list(range(1520000,1520040)), test_seeds=list(range(1620000,1620050)),
                primary='Largest validation mean J_user; its disjoint test score, without reranking',
                secondary='Validation top 3 J_user and largest failure rate (J_user tie-break); test all unique winners',
                interpretation='Descriptive common evaluation of existing selected policies. Historical/current selection differs. Finite search, not certified worst case.',
                discounted_diagnostic_gamma=.99)
    if smoke:
        plan.update(candidates=plan['candidates'][:2], validation_seeds=[1720100,1720101],
                    test_seeds=[1720200,1720201], interpretation='Engineering smoke only; no performance inference')
    write(output/'plan.json', plan)
    print(f'Prepared {len(policies)} policies, {len(plan["candidates"])} candidates: {output}', flush=True)


def worker(output_string, policy):
    torch.set_num_threads(1)
    output = Path(output_string)
    plan = read(output/'plan.json')
    folder = output/'policies'/policy['id']
    assert sha256(policy['checkpoint']) == policy['checkpoint_sha256']
    actor, ck = load_actor(policy['checkpoint'])
    assert ck.get('actor_residual_scale', 1.) == 1.
    assert actor.net[0].in_features == 52
    if (folder/'result.json').exists():
        return read(folder/'result.json')
    started = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        env = JammingDroneEnv(target_pos=np.array([0.,0.,1.], np.float32), **plan['env'])
    try:
        scored = []
        for i, candidate in enumerate(plan['candidates']):
            path = folder/'validation'/(candidate['id']+'.json')
            if path.exists():
                result = read(path)
                assert result['candidate'] == candidate and result['seeds'] == plan['validation_seeds']
            else:
                result = rollout(env, actor, candidate, plan['validation_seeds'])
                write(path, result)
            scored.append((candidate, result['summary']))
            write(folder/'progress.json', dict(status='validating', candidates_done=i+1,
                  candidates_total=len(plan['candidates']), elapsed_seconds=time.time()-started))
            if (i+1)%12 == 0:
                print(f'{policy["id"]}: validation {i+1}/{len(plan["candidates"])}', flush=True)
        ranked = sorted(scored, key=lambda x:(-x[1]['J_user'], x[0]['id']))
        failure = sorted(scored, key=lambda x:(-x[1]['operational_failure'], -x[1]['J_user'], x[0]['id']))[0]
        winners = {c['id']:c for c,_ in ranked[:3] + [failure]}
        selection = dict(primary=ranked[0][0]['id'], top_three=[c['id'] for c,_ in ranked[:3]],
                         failure_winner=failure[0]['id'], validation_ranking=[dict(candidate=c,summary=s) for c,s in ranked])
        write(folder/'selection.json', selection)
        tested = {}
        for key, candidate in [('clean', None)] + list(winners.items()):
            path = folder/'test'/(key+'.json')
            if path.exists():
                result = read(path)
                assert result['candidate'] == candidate and result['seeds'] == plan['test_seeds']
            else:
                result = rollout(env, actor, candidate, plan['test_seeds'])
                write(path, result)
            tested[key] = result['summary']
        report = dict(policy=policy, primary_attack=selection['primary'],
                      failure_attack=selection['failure_winner'], test=tested,
                      elapsed_seconds=time.time()-started)
        write(folder/'result.json', report)
        write(folder/'progress.json', dict(status='completed', elapsed_seconds=time.time()-started))
        print(f'{policy["id"]}: completed', flush=True)
        return report
    except BaseException as exc:
        write(folder/'progress.json', dict(status='failed', error=repr(exc)))
        raise
    finally:
        env.close()


def execute(output):
    plan = read(output/'plan.json')
    source = Path(__file__).resolve().parents[2]
    assert source == output/'source', 'Execute from frozen source'
    for path, digest in plan['source_sha256'].items():
        assert sha256(source/path) == digest, path
    fingerprint = dict(plan_sha256=sha256(output/'plan.json'))
    if (output/'execution_manifest.json').exists():
        assert read(output/'execution_manifest.json') == fingerprint, 'Plan changed since execution'
    else:
        write(output/'execution_manifest.json', fingerprint)
    assert not set(plan['validation_seeds']) & set(plan['test_seeds'])
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['PYTHONPATH'] = str(source)
    os.environ['PYTHONUTF8'] = '1'
    write(output/'status.json', dict(status='running', pid=os.getpid(), completed=0, total=len(plan['policies'])))
    reports, failures = [], []
    with ProcessPoolExecutor(max_workers=plan['workers']) as pool:
        futures = {pool.submit(worker, str(output), p):p for p in plan['policies']}
        for future in as_completed(futures):
            p = futures[future]
            try:
                reports.append(future.result())
            except Exception as exc:
                failures.append(dict(policy=p['id'], error=repr(exc)))
            write(output/'status.json', dict(status='running', pid=os.getpid(),
                  completed=len(reports), total=len(plan['policies']), failures=failures))
    write(output/'summary.json', dict(reports=reports, failures=failures, protocol=plan))
    write(output/'status.json', dict(status='failed' if failures else 'completed',
          completed=len(reports), total=len(plan['policies']), failures=failures))
    if failures:
        raise RuntimeError(f'{len(failures)} policy evaluations failed; resumable after repair')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prepare','execute'])
    p.add_argument('--output', required=True)
    p.add_argument('--bridge', default='research_review_2026-09-09/phase6_followup/bridge_results_2026-09-14/manifest.json')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if not 1 <= a.workers <= 4:
        p.error('workers must be 1..4')
    output = Path(a.output).resolve()
    if a.stage == 'prepare':
        prepare(output, Path(a.bridge).resolve(), a.workers, a.smoke)
    else:
        execute(output)


if __name__ == '__main__':
    main()
