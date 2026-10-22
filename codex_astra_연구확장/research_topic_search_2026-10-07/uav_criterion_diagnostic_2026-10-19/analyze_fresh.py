"""Analyze frozen selections on fresh paired target clusters, without reselection."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from diagnose import features, read, write, digest

HERE=Path(__file__).resolve().parent


def metric_vector(row,scale):
    f=features(row,scale)
    return np.array([float(row['mission_success']),f[1],float(row['J_user']),f[2],
                     float(row['mean_error_m']),float(row['final_hold_s'])])


def main():
    p=read(HERE/'protocol.json');dev=read(HERE/'development_results.json')
    bank=read(HERE/'policy_bank.json');scenarios=p['scenarios']
    names=['mission_success','operational_failure','J_user','corrected_cost','mean_error_m','final_hold_s']
    seed_list=list(range(p['fresh_evaluation']['seed_start'],p['fresh_evaluation']['seed_start']+p['fresh_evaluation']['target_count']))
    summary={};arrays={};raw={};targets=None
    for policy in bank['unique_selected']:
        d=read(HERE/'fresh'/f'{policy}.json')
        assert d['diagnostic_metadata']['protocol_sha256']==digest(HERE/'protocol.json')
        assert d['checkpoint_sha256']==next(b['checkpoint_sha256'] for b in bank['policies'] if b['id']==policy)
        rows=d['episodes']; raw[policy]=rows
        lookup={(r['scenario'],r['seed']):r for r in rows}
        assert len(rows)==len(lookup)==80
        this_targets={key:row['target'] for key,row in lookup.items()}
        if targets is None:targets=this_targets
        assert targets==this_targets
        arr=np.array([[metric_vector(lookup[(s,seed)],p['main_cost_scale']) for s in scenarios] for seed in seed_list])
        arrays[policy]=arr.mean(axis=1)  # Four scenarios share one random target and attack direction.
        summary[policy]=dict(episodes=len(rows),target_clusters=len(seed_list),
            mission_success_count=int(sum(r['mission_success'] for r in rows)),
            operational_failure_count=int(sum(r['terminated'] or not r['took_off'] for r in rows)),
            metrics={n:float(x) for n,x in zip(names,arr.mean(axis=(0,1)))},
            by_scenario={s:{n:float(x) for n,x in zip(names,arr[:,j].mean(axis=0))} for j,s in enumerate(scenarios)})
    cfg=p['fresh_evaluation']
    rng=np.random.default_rng(20261019)
    resample=rng.integers(0,len(seed_list),size=(10000,len(seed_list)))
    chosen=bank['selected'];g=chosen['common_reward_regret']
    paired={}
    for baseline in ['mission_first','proxy_mean_J']:
        other=chosen[baseline]
        delta=arrays[g]-arrays[other]
        interval=np.quantile(delta[resample].mean(axis=1),[.025,.975],axis=0)
        paired[baseline]=dict(candidate=g,baseline=other,
            target_clusters=len(seed_list),method='10000 paired target-cluster percentile bootstrap resamples; exploratory marginal intervals',
            metrics={n:dict(delta=float(delta[:,j].mean()),ci95_low=float(interval[0,j]),ci95_high=float(interval[1,j]))
                     for j,n in enumerate(names)})
    replay=[read(x) for x in (HERE/'fresh').glob('replay_*.json')]
    replay_checks=[c for d in replay for c in d['compatibility_checks']]
    assert len(replay_checks)==12 and all(c['passed'] for c in replay_checks)
    candidate=summary[g]['metrics'];baseline=summary[chosen['mission_first']]['metrics']
    practical=(candidate['mission_success']-baseline['mission_success']>=.05-1e-12 and
               candidate['operational_failure']<=baseline['operational_failure']+1e-12)
    # The fresh test cannot compute a 20-policy oracle from only three evaluated policies.
    result=dict(protocol_sha256=digest(HERE/'protocol.json'),selected=chosen,summary=summary,paired=paired,
        practical_gate_passed=practical,main_G_equals_maximin=chosen['common_reward_regret']==chosen['maximin'],
        fresh_targets_and_scenarios_matched=True,distinct_target_count=len(seed_list),
        counts=dict(reused_development_episodes=4000,new_holdout_episodes=240,
                    new_historical_replay_episodes=12,new_environment_episodes_total=252,new_training_steps=0),
        historical_compatibility=dict(checks=len(replay_checks),all_passed=True,
            max_J_absolute_error=max(c['J_user_absolute_error'] for c in replay_checks)),
        full_bank_holdout_G=None,
        decision='No-go for a new combined G + H_inf + log-barrier algorithm claim. Retain the observed policy-choice tradeoff as a limited application diagnostic.',
        reasons=['Main G and maximin choose exactly the same policy.',
                 'The predeclared mission-success improvement gate versus mission-first is not met.',
                 'The fully unrestricted weight simplex changes G selection at one of three cost scales.',
                 'The weights are diagnostic assumptions, not elicited mission preferences or the original raw-Pearson reward class.'])
    write(HERE/'fresh_results.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
