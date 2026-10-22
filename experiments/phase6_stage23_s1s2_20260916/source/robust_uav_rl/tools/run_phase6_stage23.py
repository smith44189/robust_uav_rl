"""Frozen, resumable selection stability and independent attack evaluation.

Prepare once, then execute from output/source. No defender retraining. A smoke
profile exercises selection, BR training, cross attacks and game diagnostics.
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
import subprocess
import sys
import time

import numpy as np
import torch

from robust_uav_rl.eval.dr30_dr100_common import candidates as checkpoints, metric_summary
from robust_uav_rl.eval.mission_phase6 import BASE_ENV, MISSION, evaluate_checkpoint, load_actor, sha256
from robust_uav_rl.eval.worst_script_phase6 import candidates as scripts, read, write, rollout, worker as script_worker
from robust_uav_rl.envs import JammingDroneEnv

SCENARIOS = ['clean', 'uniform', 'delayed', 'reverse']
ARMS = ['clean_sq', 'dr30_sq', 'dr100_sq', 'rarl30', 'rddpg30']


def stamp():
    return datetime.now(timezone.utc).isoformat()


def update_status(output, data):
    write(output/'status.json', data)
    stage = data.get('stage', '')
    finished = data['status']=='completed'
    second_done = stage.startswith('stage3')
    lines = ['# 전체 연구 진행상황', '',
        f"갱신: {data.get('updated_utc', stamp())}", '',
        '| 단계 | 상태 |', '|---|---|',
        '| 준비: 기존·새 정책 scripted 평가 | 완료 |',
        '| 1. 전후 성능 차이 진단 | 일부 확인, 장기 warmup×Q 보류 |',
        f'| 2. 선택 안정성과 공통 대조군 비교 | {"완료" if second_done else data["status"]} |',
        f'| 3. 독립 BR·교차 공격·게임 진단 | {"완료" if finished else (data["status"] if second_done else "대기")} |',
        '| 4. η·box·rate 관계 | 예정 |', '| 5. 임무·적용 가능성 | 예정 |',
        '| Phase 5·7 전체 확장 | 범위 제외 |', '',
        f'현재 세부 작업: `{stage}`',
        f"완료 작업 수: {data.get('completed', '—')} / {data.get('total', '—')}",
        '선택 단계의 세부 checkpoint 진행률은 stage2/<정책>/progress.json에 저장한다.',
        'BR 세부 진행과 학습 로그는 stage3_br/<공격학습>/에 저장한다.',
        'status는 작업 실행 상태이며 연구 가설의 성공 여부를 뜻하지 않는다.', '']
    if data.get('error'):
        lines += [f"실행 오류: {data['error']}", '']
    (output/'진행상황.md').write_text('\n'.join(lines), encoding='utf-8')


def prepare(output, smoke=False):
    if output.exists():
        raise FileExistsError(output)
    root = Path(__file__).resolve().parents[2]
    runs = []
    for seed in ([1] if smoke else [1, 2]):
        for arm in ARMS:
            name = f'{arm}_s{seed}'
            experiment = root / 'experiments' / (
                'phase6_dr100_s1s2_20260915' if arm == 'dr100_sq'
                else f'phase6_fourarm_full_s{seed}_20260911')
            manifest = read(experiment/'experiment.json')
            recorded = next(r for r in manifest['runs'] if r['name'] == name)
            if recorded['status'] != 'completed':
                raise ValueError(f'Incomplete defender: {name}')
            choices = checkpoints(experiment/'runs'/name/'checkpoints')
            if [s for s, _ in choices] != list(range(0, 2_000_001, 100_000)):
                raise ValueError(f'Unexpected candidate updates: {name}')
            if smoke:
                choices = [choices[0], choices[-1]]
            runs.append(dict(run=name, arm=arm, seed=seed,
                training_manifest=str(experiment/'experiment.json'),
                training_manifest_sha256=sha256(experiment/'experiment.json'),
                candidates=[dict(step=step, checkpoint=str(path.resolve()),
                                 checkpoint_sha256=sha256(path)) for step, path in choices]))
    output.mkdir(parents=True)
    package = root/'robust_uav_rl'
    hashes = {}
    for path in sorted(package.rglob('*.py')):
        rel = Path('robust_uav_rl')/path.relative_to(package)
        dest = output/'source'/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        hashes[str(rel)] = sha256(dest)
    # Distinct seed ranges for policy selection, policy test, attack selection,
    # attack test, and attack learning; smoke uses a separate namespace.
    offset = 1_000_000 if smoke else 0
    nval, ntest, nav = (5, 2, 2) if smoke else (50, 50, 40)
    plan = dict(created_utc=stamp(), profile='smoke' if smoke else 'full',
        source=str(output/'source'), source_sha256=hashes, workers=2,
        env=BASE_ENV, mission=MISSION, scenarios=SCENARIOS, runs=runs,
        policy_validation_seeds=list(range(9_100_000+offset, 9_100_000+offset+nval)),
        policy_test_seeds=list(range(9_200_000+offset, 9_200_000+offset+ntest)),
        attack_validation_seeds=list(range(9_300_000+offset, 9_300_000+offset+nav)),
        attack_test_seeds=list(range(9_400_000+offset, 9_400_000+offset+ntest)),
        attack_training_seeds=[9_600_001+offset] if smoke else [9_600_001,9_600_002,9_600_003],
        br_steps=2000 if smoke else 100_000, br_warmup=256 if smoke else 10_000,
        br_save=1000 if smoke else 50_000, br_actor_delay=0 if smoke else 5_000,
        br_buffer=8192 if smoke else 120_000,
        scripts=[scripts()[0], scripts()[-1]] if smoke else scripts(),
        gamma=.99,
        selection_rule='max mission success, min termination OR no-takeoff, min J_user, earliest step',
        stability='five fixed disjoint validation blocks; no tuning based on test',
        defense_attack_objective='train discounted J_user with timeout bootstrap; select maximum finite-episode undiscounted J_user',
        game_objective='RARL eta=0: reuse identical-reward track training, reselect by discounted J_game; RDDPG eta=2: separate game BR training; gamma=.99',
        br_critic='both state/observation, twin min for the single maximizing player; defender frozen',
        cross_protocol='each victim tested against every victim-specific validation-selected track BR; common-pool winner selected on attack validation only',
        limitations=['Two defender training seeds; exploratory comparison, not final ranking.',
            'Finite attack search is not a worst-case certificate or minimax proof.',
            'Discounted finite-horizon game diagnostics omit the timeout bootstrap tail; not a Q-value or exploitability certificate.',
            'Interrupted BR training restarts as a logged new attempt; completed jobs and evaluations are reused.'])
    write(output/'plan.json', plan)
    update_status(output, dict(status='prepared', stage='stage2', updated_utc=stamp()))
    (output/'실행계획.md').write_text(
        '# Phase 6: 2단계 마무리와 3단계\n\n'
        '| 단계 | 상태/범위 |\n|---|---|\n'
        '| 준비 | 기존 정책 scripted 평가 완료 |\n'
        '| 1 | 원인 일부 확인, 장기 warmup×Q 진단 보류 |\n'
        '| 2 | 공통 validation 50개와 5개 부분집합, 5조건×2 seed 정책 선택·test·endpoint |\n'
        '| 3 | 108 scripted 후보, 정책별 BR 3개 초기값, 공통 공격 풀·교차 공격, 게임 목적 진단 |\n'
        '| 4 | η·box·rate 관계, 예정 |\n| 5 | 임무·적용 가능성, 예정 |\n'
        '| Phase 5·7 | 전체 확장 제외 |\n\n'
        '방어자 재학습 없음. BR은 피해자당 3 seeds × 100k updates, warmup 10k, '
        '50k/100k 두 후보. 학습 seed 실패를 제외하지 않음. '
        '실행 worker는 2개, worker별 CPU thread는 1개.\n\n'
        '실행 순서: stage2_selection → stage2_test → stage3_script → stage3_br_train '
        '→ stage3_br_select → stage3_cross → stage3_game → completed. '
        '정책 및 공격 선택은 test와 분리. 과정 중 test를 보고 계획을 수정하지 않음.\n\n'
        '피해 평가 BR은 학습 할인 목적과 평가의 비할인 합이 다름을 명시한다. '
        'RARL(η=0)은 J_game=J_user이므로 동일한 BR 학습 후보를 재사용하고 할인 기준으로 다시 선택한다. '
        'RDDPG(η=2)는 게임 BR을 별도로 학습한다. 총 BR 학습은 36개다. 유한 구간 할인합을 비교하며 '
        '무한기간 가치·minimax 수렴을 검증했다고 부르지 않는다.\n\n'
        f'현재 프로필: {plan["profile"]}. smoke는 실행 검증용 축소 예산이다.\n', encoding='utf-8')
    print(f'Prepared {output}', flush=True)


def selection_score(episodes, step):
    return [-float(np.mean([e['mission_success'] for e in episodes])),
            float(np.mean([e['terminated'] or not e['took_off'] for e in episodes])),
            float(np.mean([e['J_user'] for e in episodes])), step]


def evaluate_policy(path, victim, seeds):
    if sha256(victim['checkpoint']) != victim['checkpoint_sha256']:
        raise ValueError('Policy checkpoint changed')
    if path.exists():
        result = read(path)
        if (result['checkpoint_sha256'] != victim['checkpoint_sha256'] or
                result['protocol']['seeds'] != seeds or result['protocol']['scenarios'] != SCENARIOS):
            raise ValueError(f'Policy cache mismatch: {path}')
        return result
    result = evaluate_checkpoint(victim['checkpoint'], SCENARIOS, seeds)
    write(path, result)
    return result


def selection_job(output_string, run):
    torch.set_num_threads(1)
    output = Path(output_string)
    plan = read(output/'plan.json')
    folder = output/'stage2'/run['run']
    results = []
    for i, entry in enumerate(run['candidates']):
        result = evaluate_policy(folder/'validation'/f'{entry["step"]}.json', entry,
                                 plan['policy_validation_seeds'])
        results.append((entry, result))
        write(folder/'progress.json', dict(stage='validation', completed=i+1,
              total=len(run['candidates']), updated_utc=stamp()))
    def pick(seeds):
        ranked = sorted([(selection_score([e for e in r['episodes'] if e['seed'] in seeds], c['step']), c)
                         for c, r in results], key=lambda x: x[0])
        return dict(**ranked[0][1], score=ranked[0][0])
    blocks = [list(map(int, b)) for b in np.array_split(plan['policy_validation_seeds'], 5)]
    selected = pick(plan['policy_validation_seeds'])
    sub = [dict(seeds=b, **pick(b)) for b in blocks]
    report = dict(run=run['run'], arm=run['arm'], seed=run['seed'], **selected,
                  endpoint=run['candidates'][-1], validation_blocks=sub,
                  block_agreement_with_full=sum(b['step']==selected['step'] for b in sub)/5,
                  candidate_count=len(results))
    write(folder/'selection.json', report)
    return report


def policy_test_job(output_string, victim):
    torch.set_num_threads(1)
    output = Path(output_string)
    plan = read(output/'plan.json')
    folder = output/'stage2'/victim['run']
    selected = evaluate_policy(folder/'test_selected.json', victim, plan['policy_test_seeds'])
    if victim['checkpoint_sha256'] == victim['endpoint']['checkpoint_sha256']:
        endpoint = selected
    else:
        endpoint = evaluate_policy(folder/'test_endpoint.json', victim['endpoint'], plan['policy_test_seeds'])
    report = dict(run=victim['run'], arm=victim['arm'], seed=victim['seed'],
                  selected=metric_summary(selected), endpoint=metric_summary(endpoint))
    write(folder/'test_summary.json', report)
    return report


def attack_eval(output, victim, seeds, eta=2., attacker=None, candidate=None):
    spec = dict(victim_sha256=victim['checkpoint_sha256'], seeds=seeds, eta=eta,
                attacker_sha256=sha256(attacker) if attacker else None, candidate=candidate,
                gamma=.99)
    if output.exists():
        result = read(output)
        if result['spec'] != spec:
            raise ValueError(f'Attack cache mismatch: {output}')
        return result
    if sha256(victim['checkpoint']) != victim['checkpoint_sha256']:
        raise ValueError('Victim changed')
    actor, ck = load_actor(victim['checkpoint'])
    if ck.get('actor_residual_scale', 1.) != 1.:
        raise ValueError('Unsupported residual actor')
    adv = None
    if attacker:
        adv, ack = load_actor(attacker, 'adv_actor', np.ones(3, np.float32))
        if (ack.get('adv_action_mode') != 'velocity' or ack.get('adv_stochastic', False)
                or ack.get('adv_episode_z', False) or adv.net[0].in_features != 55):
            raise ValueError('Unsupported attack representation')
    with contextlib.redirect_stdout(io.StringIO()):
        env = JammingDroneEnv(target_pos=np.array([0.,0.,1.], np.float32), **dict(BASE_ENV, eta=eta))
    try:
        result = rollout(env, actor, candidate, seeds, attacker=adv)
    finally:
        env.close()
    result['spec'] = spec
    write(output, result)
    return result


def frozen_victim_check(victim, checkpoint, steps):
    source = torch.load(victim['checkpoint'], map_location='cpu', weights_only=False)
    trained = torch.load(checkpoint, map_location='cpu', weights_only=False)
    sd = source.get('user_actor', source.get('actor'))
    if trained['total_it'] != steps:
        raise ValueError('BR did not finish its fixed update budget')
    for key, value in sd.items():
        for network in ('user_actor', 'user_actor_target'):
            if not torch.equal(value, trained[network][key]):
                raise ValueError(f'Frozen victim changed: {network}/{key}')


def br_train_job(output_string, job):
    torch.set_num_threads(1)
    output = Path(output_string)
    plan = read(output/'plan.json')
    folder = output/'stage3_br'/job['name']
    receipt = folder/'completed.json'
    if receipt.exists():
        report = read(receipt)
        for ck in report['candidates']:
            if sha256(ck['checkpoint']) != ck['checkpoint_sha256']:
                raise ValueError('BR checkpoint changed')
        return report
    folder.mkdir(parents=True, exist_ok=True)
    attempt = len(list(folder.glob('attempt_*'))) + 1
    attempt_dir = folder/f'attempt_{attempt:02d}'
    attempt_dir.mkdir()
    victim = job['victim']
    if sha256(victim['checkpoint']) != victim['checkpoint_sha256']:
        raise ValueError('Victim changed before BR training')
    command = [sys.executable, '-X','utf8','-u','-m','robust_uav_rl.train_best_response',
        '--victim',victim['checkpoint'],'--run_name','attack','--log_dir',str(attempt_dir),
        '--objective',job['objective'],'--seed',str(job['attack_seed']), '--device','cpu',
        '--max_steps',str(plan['br_steps']),'--warmup_steps',str(plan['br_warmup']),
        '--max_episodes','300000','--save_freq',str(plan['br_save']),
        '--actor_delay',str(plan['br_actor_delay']),'--buffer_size',str(plan['br_buffer']),
        '--eval_freq','1000000000','--log_freq','100','--episode_len','20',
        '--adv_action_mode','velocity','--mu_max_xy','1','--mu_max_z','.3',
        '--target_xy_range','6','--target_z_range','1','3','--fail_radius','14',
        '--zeta','28000','--eta',str(job['eta']),'--eta_dot','0']
    started = time.time()
    with (attempt_dir/'train.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=plan['source'], stdout=log, stderr=subprocess.STDOUT)
        write(folder/'progress.json', dict(status='training', pid=process.pid, command=command,
                                           attempt=attempt, started_utc=stamp()))
        try:
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if code:
        write(folder/'progress.json', dict(status='failed', exit_code=code, attempt=attempt))
        raise RuntimeError(f'BR training failed: {job["name"]}; see {attempt_dir}/train.log')
    choices = checkpoints(attempt_dir/'attack'/'checkpoints')
    if [s for s, _ in choices] != [plan['br_save'], plan['br_steps']]:
        raise ValueError(f'Unequal BR candidate budgets: {job["name"]}')
    frozen_victim_check(victim, choices[-1][1], plan['br_steps'])
    manifest = read(attempt_dir/'attack'/'run_manifest.json')
    resolved = manifest['resolved_env']
    if (resolved['ctrl_freq'] != 30 or resolved['observation_dim'] != 52
            or resolved['pull_rate'] != 1. or not resolved['mu_clip']
            or not np.allclose(resolved['mu_box'], [1.,1.,.3])
            or manifest['external_inputs']['victim']['sha256'] != victim['checkpoint_sha256']):
        raise ValueError('BR training environment or victim differs from the evaluation protocol')
    report = dict(name=job['name'], victim=victim['run'], objective=job['objective'], eta=job['eta'],
        attack_seed=job['attack_seed'], attempts=attempt, elapsed_seconds=time.time()-started,
        candidates=[dict(step=s, checkpoint=str(p), checkpoint_sha256=sha256(p)) for s,p in choices],
        frozen_victim_verified=True, resolved_env_verified=resolved)
    write(receipt, report)
    write(folder/'progress.json', dict(status='completed', elapsed_seconds=time.time()-started))
    return report


def br_select_job(output_string, job):
    torch.set_num_threads(1)
    output = Path(output_string)
    plan = read(output/'plan.json')
    victim = job['victim']
    objective = job['objective']
    folder = output/'stage3_br_selection'/f'{victim["run"]}_{objective}'
    score_key = 'J_user' if objective == 'track' else 'discounted_J_game'
    ranked = []
    for attempt in job['training']:
        for ck in attempt['candidates']:
            if sha256(ck['checkpoint']) != ck['checkpoint_sha256']:
                raise ValueError('BR changed before selection')
            result = attack_eval(folder/'validation'/f'{attempt["attack_seed"]}_{ck["step"]}.json',
                victim, plan['attack_validation_seeds'], job['eta'], ck['checkpoint'])
            ranked.append(dict(**ck, attack_seed=attempt['attack_seed'],
                               score=result['summary'][score_key], validation=result['summary']))
    ranked.sort(key=lambda x: (-x['score'],x['attack_seed'],x['step']))
    winner = ranked[0]
    report = dict(victim=victim['run'], objective=objective, eta=job['eta'],
        criterion=score_key, winner=winner, candidates=ranked)
    write(folder/'selection.json', report)
    # No holdout result is used to choose the attacker.
    result = attack_eval(folder/'test.json', victim, plan['attack_test_seeds'], job['eta'], winner['checkpoint'])
    report['test'] = result['summary']
    write(folder/'result.json', report)
    return report


def cross_job(output_string, job):
    torch.set_num_threads(1)
    output = Path(output_string)
    plan = read(output/'plan.json')
    victim = job['victim']
    folder = output/'stage3_cross'/victim['run']
    rows = []
    for entry in job['attackers']:
        adv = entry['winner']['checkpoint']
        if sha256(adv) != entry['winner']['checkpoint_sha256']:
            raise ValueError('Selected attack changed')
        validation = attack_eval(folder/'validation'/f'{entry["victim"]}.json', victim,
                                 plan['attack_validation_seeds'], attacker=adv)
        rows.append(dict(source_victim=entry['victim'], attacker=adv,
                         validation=validation['summary']))
    winner = min(rows, key=lambda r:(-r['validation']['J_user'],r['source_victim']))
    write(folder/'selection.json', dict(primary=winner, validation=rows))
    for row in rows:
        row['test'] = attack_eval(folder/'test'/f'{row["source_victim"]}.json', victim,
                                  plan['attack_test_seeds'], attacker=row['attacker'])['summary']
    primary = next(r for r in rows if r['source_victim']==winner['source_victim'])
    report = dict(victim=victim['run'], primary=primary, matrix=rows,
                  note='Common pool winner selected on validation; no maximum taken over test scores')
    write(folder/'result.json', report)
    return report


def game_job(output_string, job):
    torch.set_num_threads(1)
    output = Path(output_string)
    plan = read(output/'plan.json')
    victim = job['victim']
    eta = 0. if victim['arm']=='rarl30' else 2.
    folder = output/'stage3_game'/victim['run']
    # eta changes only cost, so saved scripted physical trajectories are shared.
    ranking = []
    script_folder = output/'stage3_script'/'policies'/victim['run']
    for candidate in plan['scripts']:
        result = read(script_folder/'validation'/f'{candidate["id"]}.json')
        score = result['summary']['discounted_J_user' if eta==0. else 'discounted_J_game']
        ranking.append((score, candidate))
    best_script = min(ranking, key=lambda x:(-x[0],x[1]['id']))[1]
    own = attack_eval(folder/'co_trained_test.json', victim, plan['attack_test_seeds'],
                      eta, victim['checkpoint'])
    fixed = attack_eval(folder/'script_test.json', victim, plan['attack_test_seeds'],
                        eta, candidate=best_script)
    clean = attack_eval(folder/'clean_test.json', victim, plan['attack_test_seeds'], eta)
    report = dict(victim=victim['run'], eta=eta, gamma=.99,
        script_selected_by='validation discounted J_game', script=best_script,
        clean=clean['summary'], co_trained=own['summary'], script_test=fixed['summary'],
        independent_game_br=job['game_br']['test'],
        independent_track_br=attack_eval(folder/'track_br_test.json', victim, plan['attack_test_seeds'],
                        eta, job['track_br']['winner']['checkpoint'])['summary'],
        limitation='Finite-horizon discounted returns, no Q calibration or global equilibrium certificate')
    write(folder/'result.json', report)
    return report


def run_jobs(output, stage, worker, jobs):
    started = time.time()
    results, failures = [], []
    update_status(output, dict(status='running', stage=stage, completed=0, total=len(jobs),
          pid=os.getpid(), updated_utc=stamp()))
    print(f'{stage}: {len(jobs)} jobs', flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(worker, str(output), job): i for i,job in enumerate(jobs)}
        for future in as_completed(futures):
            try:
                results.append((futures[future], future.result()))
            except Exception as exc:
                failures.append(dict(job=futures[future], error=repr(exc)))
            update_status(output, dict(status='running', stage=stage,
                completed=len(results), total=len(jobs), failures=failures, pid=os.getpid(),
                elapsed_seconds=time.time()-started, updated_utc=stamp()))
            print(f'{stage}: {len(results)}/{len(jobs)}, failures={len(failures)}', flush=True)
    if failures:
        raise RuntimeError(f'{stage}: {failures}')
    return [r for _,r in sorted(results)]


def script_job(output_string, policy):
    return script_worker(str(Path(output_string)/'stage3_script'), policy)


def write_stage2_report(output, selection, results):
    lines = ['# 2단계: 공통 정책 선택과 안정성', '',
             '50개 목표를 4조건에서 평가하고, 10개씩 고정한 5개 부분집합으로 선택 변동을 진단한다. '
             'smoke에서는 목표 수를 줄인다. 부분집합은 독립 학습 seed가 아니다.', '',
             '| 정책 | 전체 선택 update | 다섯 부분집합 선택 update | 전체 선택과 일치 |',
             '|---|---:|---|---:|']
    for v in selection:
        lines.append(f'| {v["run"]} | {v["step"]:,} | '+
            ', '.join(f'{b["step"]:,}' for b in v['validation_blocks'])+
            f' | {v["block_agreement_with_full"]:.0%} |')
    for mode in ('selected','endpoint'):
        lines += ['',f'## {mode}: 별도 test (공격별)', '',
            '| 정책 | 조건 | J_user | 운용실패 | 임무성공 | 시간(s) | 평균오차(m) |',
            '|---|---|---:|---:|---:|---:|---:|']
        for r in results:
            for scenario,m in r[mode].items():
                lines.append(f'| {r["run"]} | {scenario} | {m["J_user"]:.1f} | '
                    f'{m["operational_failure"]:.1%} | {m["mission_success"]:.1%} | '
                    f'{m["duration_s"]:.2f} | {m["mean_error_m"]:.2f} |')
    lines += ['', '비용은 조기 종료의 영향을 받으므로 운용실패·시간과 함께 해석한다. '
              '학습 seed 2개로 최종 우열이나 DR/RDDPG의 단독 인과 기여를 확정하지 않는다.', '']
    (output/'stage2'/'결과요약.md').write_text('\n'.join(lines), encoding='utf-8')


def execute(output):
    plan = read(output/'plan.json')
    source = Path(__file__).resolve().parents[2]
    if source != Path(plan['source']):
        raise ValueError('Execute from frozen source directory')
    for rel,digest in plan['source_sha256'].items():
        if sha256(source/rel)!=digest:
            raise ValueError(f'Frozen source changed: {rel}')
    fingerprint = dict(plan_sha256=sha256(output/'plan.json'))
    if (output/'execution_manifest.json').exists():
        if read(output/'execution_manifest.json') != fingerprint:
            raise ValueError('Plan changed after execution')
    else:
        write(output/'execution_manifest.json', fingerprint)
    seed_groups = [set(plan[k]) for k in ('policy_validation_seeds','policy_test_seeds',
                    'attack_validation_seeds','attack_test_seeds','attack_training_seeds')]
    if any(a & b for i,a in enumerate(seed_groups) for b in seed_groups[i+1:]):
        raise ValueError('Overlapping seed partitions')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[k]='1'
    os.environ.update(PYTHONUTF8='1', PYTHONPATH=str(source), CUDA_VISIBLE_DEVICES='-1')
    torch.set_num_threads(1)
    write(output/'runner.json', dict(pid=os.getpid(), started_utc=stamp()))
    selection = run_jobs(output, 'stage2_selection', selection_job, plan['runs'])
    write(output/'stage2'/'selection.json', dict(runs=selection,
           validation_seeds=plan['policy_validation_seeds'], rule=plan['selection_rule']))
    tests = run_jobs(output, 'stage2_test', policy_test_job, selection)
    write(output/'stage2'/'summary.json', dict(runs=tests, selection=selection))
    write_stage2_report(output, selection, tests)
    # Freeze all defenders before any attack optimization begins.
    policies = [dict(id=v['run'], checkpoint=v['checkpoint'], checkpoint_sha256=v['checkpoint_sha256'],
                     arm=v['arm'], seed=v['seed']) for v in selection]
    script_plan = dict(env=plan['env'], candidates=plan['scripts'], policies=policies,
        validation_seeds=plan['attack_validation_seeds'], test_seeds=plan['attack_test_seeds'])
    write(output/'stage3_script'/'plan.json', script_plan)
    scripted = run_jobs(output, 'stage3_script', script_job, policies)
    write(output/'stage3_script'/'summary.json', scripted)
    br_jobs = []
    for objective in ('track','game'):
        for v in selection:
            if objective=='game' and v['arm'] != 'rddpg30':
                continue
            for seed in plan['attack_training_seeds']:
                br_jobs.append(dict(name=f'{v["run"]}_{objective}_a{seed}', victim=v,
                    objective=objective, attack_seed=seed,
                    eta=0. if objective=='game' and v['arm']=='rarl30' else 2.))
    write(output/'stage3_br'/'jobs.json', br_jobs)
    trained = run_jobs(output, 'stage3_br_train', br_train_job, br_jobs)
    write(output/'stage3_br'/'summary.json', trained)
    selection_jobs = []
    for v in selection:
        for objective in ('track','game'):
            attempts = [t for t in trained if t['victim']==v['run'] and t['objective']==objective]
            if objective=='game' and v['arm']=='rarl30':
                # eta=0 has exactly the same per-step reward and dynamics.
                # Select these same attack candidates by the GAME criterion.
                attempts = [t for t in trained if t['victim']==v['run'] and t['objective']=='track']
            if attempts:
                selection_jobs.append(dict(victim=v, objective=objective,
                    eta=0. if objective=='game' and v['arm']=='rarl30' else 2., training=attempts))
    br_selected = run_jobs(output, 'stage3_br_select', br_select_job, selection_jobs)
    write(output/'stage3_br_selection'/'summary.json', br_selected)
    track = [r for r in br_selected if r['objective']=='track']
    crossed = run_jobs(output, 'stage3_cross', cross_job,
                       [dict(victim=v, attackers=track) for v in selection])
    write(output/'stage3_cross'/'summary.json', crossed)
    game_jobs = [dict(victim=v,
        game_br=next(r for r in br_selected if r['victim']==v['run'] and r['objective']=='game'),
        track_br=next(r for r in track if r['victim']==v['run']))
        for v in selection if v['arm'] in ('rarl30','rddpg30')]
    games = run_jobs(output, 'stage3_game', game_job, game_jobs)
    summary = dict(profile=plan['profile'], stage2=tests, selection=selection,
                   scripted=scripted, br=br_selected, cross=crossed, game=games,
                   limitations=plan['limitations'])
    write(output/'summary.json', summary)
    lines = ['# 3단계: 독립 공격 평가', '',
        '각 공격은 validation에서 선택하고 별도 test에서 평가했다. '
        '교차 BR의 primary는 공통 풀에서 validation으로 선택한 공격이다.', '',
        '| 정책 | 공격 | J_user | 운용실패 | 임무성공 | 시간(s) |',
        '|---|---|---:|---:|---:|---:|']
    for v in selection:
        s=next(r for r in scripted if r['policy']['id']==v['run'])
        b=next(r for r in track if r['victim']==v['run'])
        c=next(r for r in crossed if r['victim']==v['run'])
        for label,m in [('clean',s['test']['clean']), ('scripted',s['test'][s['primary_attack']]),
                        ('own-BR',b['test']), ('common-pool BR',c['primary']['test'])]:
            lines.append(f'| {v["run"]} | {label} | {m["J_user"]:.1f} | '
                         f'{m["operational_failure"]:.1%} | {m["mission_success"]:.1%} | {m["duration_s"]:.2f} |')
    lines += ['', '## 게임 목적 진단', '', '| 정책 | η | 공격 | 할인 J_game |', '|---|---:|---|---:|']
    for g in games:
        for label in ('clean','co_trained','script_test','independent_game_br','independent_track_br'):
            lines.append(f'| {g["victim"]} | {g["eta"]} | {label} | {g[label]["discounted_J_game"]:.2f} |')
    lines += ['', '할인 게임 점수는 유한 시간 진단이며 Q의 bootstrap 꼬리까지 맞춘 값이 아니다. '
              'BR이 scripted보다 약하면 탐색 한계로 기록하고, 강건성 보장으로 해석하지 않는다.',
              '실패 정책과 모든 방어 학습 seed를 포함했다. 학습 seed 두 개는 최종 통계적 우열 주장에 부족하다.', '']
    (output/'결과요약.md').write_text('\n'.join(lines), encoding='utf-8')
    update_status(output, dict(status='completed', stage='stage3', updated_utc=stamp()))


@contextlib.contextmanager
def execution_lock(output):
    # OS lock automatically releases after a crash, unlike a stale PID file.
    with (output/'execution.lock').open('a+b') as handle:
        handle.seek(0)
        if os.name=='nt':
            import msvcrt
            if (output/'execution.lock').stat().st_size==0:
                handle.write(b'0')
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name=='nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prepare','execute'])
    p.add_argument('--output', required=True)
    p.add_argument('--smoke', action='store_true')
    a=p.parse_args()
    output=Path(a.output).resolve()
    torch.set_num_threads(1)
    if a.stage=='prepare':
        prepare(output, a.smoke)
    else:
        with execution_lock(output):
            try:
                execute(output)
            except BaseException as exc:
                status=read(output/'status.json')
                status.update(status='failed', error=repr(exc), updated_utc=stamp())
                update_status(output, status)
                raise


if __name__=='__main__':
    main()
