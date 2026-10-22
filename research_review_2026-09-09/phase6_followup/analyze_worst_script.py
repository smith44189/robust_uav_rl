"""Summarize a completed phase6 worst-script study without reranking on test."""
import argparse
import csv
import json
from pathlib import Path
import statistics as st


LABELS = {
    'historical/clean': '기존 Clean',
    'historical/rddpg_dr': '기존 RDDPG+DR',
    'current/clean': '새 Clean',
    'current/dr_only': '새 DR30',
    'current/rarl_dr': '새 RARL+DR30',
    'current/rddpg_dr': '새 RDDPG+DR30',
}
METRICS = ('J_user','J_track','J_crash','discounted_J_user','mission_success',
           'operational_failure','terminated','took_off','duration_s','mean_error_m',
           'mu_energy_m2s','box_saturation_fraction','z_saturation_fraction')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fmt(mean, sd, percent=False):
    scale = 100 if percent else 1
    suffix = '%' if percent else ''
    if sd is None:
        return (f'{mean*scale:.1f}'+suffix) if percent else f'{mean:,.0f}'
    return (f'{mean*scale:.1f} ± {sd*scale:.1f}'+suffix) if percent else f'{mean:,.0f} ± {sd:,.0f}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', required=True)
    a = p.parse_args()
    root = Path(a.experiment).resolve()
    status = read(root/'status.json')
    if status['status'] != 'completed':
        raise SystemExit(f"Experiment is {status['status']} ({status['completed']}/{status['total']})")
    plan = read(root/'plan.json')
    reports = []
    for policy in plan['policies']:
        result = read(root/'policies'/policy['id']/'result.json')
        selection = read(root/'policies'/policy['id']/'selection.json')
        primary = result['primary_attack']
        attack = next(c for c in plan['candidates'] if c['id'] == primary)
        val = next(r['summary'] for r in selection['validation_ranking'] if r['candidate']['id'] == primary)
        clean = result['test']['clean']
        tested = result['test'][primary]
        raw_clean = read(root/'policies'/policy['id']/'test'/'clean.json')['episodes']
        raw_attack = read(root/'policies'/policy['id']/'test'/(primary+'.json'))['episodes']
        assert [e['seed'] for e in raw_clean] == [e['seed'] for e in raw_attack] == plan['test_seeds']
        row = dict(policy_id=policy['id'], era=policy['era'], arm=policy['arm'], seed=policy['seed'],
                   group=f"{policy['era']}/{policy['arm']}", attack_id=primary,
                   direction=attack['direction_name'], rate=attack['rate'],
                   validation_J_user=val['J_user'])
        for key in METRICS:
            row['clean_'+key] = clean[key]
            row['attack_'+key] = tested[key]
        row['paired_delta_J_user'] = st.fmean(ae['J_user']-ce['J_user']
                                               for ce,ae in zip(raw_clean,raw_attack))
        row['paired_delta_failure'] = st.fmean(ae['operational_failure']-ce['operational_failure']
                                                for ce,ae in zip(raw_clean,raw_attack))
        reports.append(row)
    csv_path = root/'policy_results.csv'
    with csv_path.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(reports[0]))
        w.writeheader(); w.writerows(reports)
    groups = {}
    for row in reports:
        groups.setdefault(row['group'],[]).append(row)
    aggregate = []
    for key, rows in groups.items():
        if not plan.get('smoke'):
            assert len(rows) == 5 and {r['seed'] for r in rows} == set(range(1,6))
        item = dict(group=key,label=LABELS[key],policies=len(rows))
        for metric in ('clean_J_user','attack_J_user','paired_delta_J_user',
                       'attack_J_track','attack_J_crash','attack_discounted_J_user',
                       'clean_mission_success','attack_mission_success',
                       'clean_operational_failure','attack_operational_failure',
                       'paired_delta_failure','attack_duration_s','attack_mean_error_m',
                       'attack_mu_energy_m2s','attack_box_saturation_fraction','attack_z_saturation_fraction'):
            values = [float(r[metric]) for r in rows]
            item[metric+'_mean'] = st.fmean(values)
            item[metric+'_sd'] = st.stdev(values) if len(values)>1 else None
        aggregate.append(item)
    (root/'group_results.json').write_text(json.dumps(aggregate,ensure_ascii=False,indent=2),encoding='utf-8')
    lines = ['# 공통 scripted attack search 결과','',
             f'- 정책: {len(reports)}개' + (', 그룹당 학습 seed 5개' if not plan.get('smoke') else ' (공학 smoke)'),
             f'- 후보: {len(plan["candidates"])}개, validation {len(plan["validation_seeds"])}개/후보, test {len(plan["test_seeds"])}개/선택 공격',
             '- 각 정책은 validation의 최대 평균 J_user 공격을 먼저 고른 뒤, 겹치지 않는 test에서 한 번 평가했다. test에서 재선택하지 않았다.',
             ('- ±는 episode 변동이 아니라 5개 학습 seed 사이 표본표준편차다. '
              if not plan.get('smoke') else '- smoke 수치는 성능 해석에 사용하지 않는다. ') +
             '유한 후보 검색이므로 worst-case 보장은 아니다.','',
             '| 모델 | Clean J_user | 선택 공격 J_user | 공격 증가량 | 공격 성공률 | 공격 실패율 | 공격 시간 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for g in aggregate:
        lines.append('| {label} | {clean} | {attack} | {delta} | {success} | {failure} | {duration:.2f}s |'.format(
            label=g['label'], clean=fmt(g['clean_J_user_mean'],g['clean_J_user_sd']),
            attack=fmt(g['attack_J_user_mean'],g['attack_J_user_sd']),
            delta=fmt(g['paired_delta_J_user_mean'],g['paired_delta_J_user_sd']),
            success=fmt(g['attack_mission_success_mean'],g['attack_mission_success_sd'],True),
            failure=fmt(g['attack_operational_failure_mean'],g['attack_operational_failure_sd'],True),
            duration=g['attack_duration_s_mean']))
    lines += ['', '## 정책별 선택 공격','',
              '| 모델 | seed | 방향 | rate | validation J | test J | 실패율 | box 포화 | z 포화 |',
              '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in reports:
        lines.append(f"| {LABELS[r['group']]} | {r['seed']} | {r['direction']} | {r['rate']:.3g} | "
                     f"{r['validation_J_user']:,.0f} | {r['attack_J_user']:,.0f} | "
                     f"{100*r['attack_operational_failure']:.1f}% | {100*r['attack_box_saturation_fraction']:.1f}% | "
                     f"{100*r['attack_z_saturation_fraction']:.1f}% |")
    lines += ['', '해석 시 J_user와 함께 J_track/J_crash 분해, 비행 시간, 실패율을 확인한다. '
                  '정책별 공격이 다르므로 방향·속도의 선택 빈도 자체도 결과이며, 한 공격을 모든 정책의 공통 최악으로 간주하지 않는다.']
    (root/'결과요약.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(root/'결과요약.md')


if __name__ == '__main__':
    main()
