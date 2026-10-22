"""Read frozen Phase 6 records and compare explicitly defined finite-bank selectors."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARMS = ('clean_sq', 'dr30_sq', 'rarl30', 'rddpg30')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(row, scale):
    fail = bool(row['terminated'] or not row['took_off'])
    cost = float(row['J_user'])
    assert cost >= 0 and np.isfinite(cost)
    return [1.0 - float(row['mission_success']), float(fail), 1.0 if fail else cost/(cost + scale)]


def scores(data, scenarios, weights, scale):
    # policy x scenario x feature, followed by policy x scenario x weight vertex
    f = np.array([[np.mean([features(r, scale) for r in rows if r['scenario'] == s], axis=0)
                   for s in scenarios] for rows in data])
    losses = np.einsum('isf,wf->isw', f, np.asarray(weights))
    regret = losses - losses.min(axis=0, keepdims=True)
    return f, losses.max(axis=(1,2)), regret.max(axis=(1,2)), losses


def argmin_tied(values, raw_cost, ids):
    candidates = np.flatnonzero(np.asarray(values) <= min(values) + 1e-12)
    return int(min(candidates, key=lambda i: (raw_cost[i], ids[i])))


def main():
    protocol = read(HERE/'protocol.json')
    scenarios = protocol['scenarios']
    paths = [HERE/'protocol.json']
    bank, data, selected_validation = [], [], []
    for seed in range(1,6):
        exp = ROOT/f'experiments/phase6_fourarm_full_s{seed}_20260911'
        selection_path = exp/'evaluation_operational/selection.json'
        paths.append(selection_path)
        selection = read(selection_path)
        assert len(selection['runs']) == 4
        for run in selection['runs']:
            assert run['arm'] in ARMS and run['seed'] == seed
            ck = Path(run['checkpoint'])
            test_path = exp/'evaluation_operational/test'/f"{run['run']}.json"
            test = read(test_path)
            assert digest(ck) == test['checkpoint_sha256'] == run['checkpoint_sha256']
            matches = []
            for vp in (exp/'evaluation/validation').glob(run['run']+'_*.json'):
                val = read(vp)
                if val['checkpoint_sha256'] == run['checkpoint_sha256']:
                    matches.append((vp,val))
            assert len(matches) == 1
            vp, val = matches[0]
            rows = [r for r in test['episodes'] if r['scenario'] in scenarios]
            assert len(rows) == 200
            assert len({(r['scenario'],r['seed']) for r in rows}) == 200
            assert all(r['duration_s'] > 0 for r in rows)
            paths.extend([ck,test_path,vp])
            bank.append(dict(id=run['run'], arm=run['arm'], training_seed=seed,
                             checkpoint=str(ck), checkpoint_sha256=digest(ck),
                             development_data=str(test_path), validation_data=str(vp),
                             training_status=run['training_status']))
            data.append(rows)
            selected_validation.append(val['episodes'])
    ids = [b['id'] for b in bank]
    reference = {(r['scenario'],r['seed']):r['target'] for r in data[0]}
    for rows in data:
        assert {(r['scenario'],r['seed']):r['target'] for r in rows} == reference
    assert len(set(ids)) == 20
    raw_cost = np.array([np.mean([r['J_user'] for r in rows]) for rows in data])
    mission = np.array([np.mean([r['mission_success'] for r in rows]) for rows in data])
    failure = np.array([np.mean([r['terminated'] or not r['took_off'] for r in rows]) for rows in data])
    mission_i = min(range(20), key=lambda i: (-mission[i],failure[i],raw_cost[i],ids[i]))
    all_scores = []
    main_scores = None
    for scale in protocol['sensitivity_cost_scales']:
        for weight_name, weights in protocol['weight_sets'].items():
            f, worst, regret, losses = scores(data, scenarios, weights, scale)
            chosen = {
                'proxy_mean_J': argmin_tied(raw_cost,raw_cost,ids),
                'failure_corrected_mean_cost': argmin_tied(f[:,:,2].mean(axis=1),raw_cost,ids),
                'maximin':argmin_tied(worst,raw_cost,ids),
                'common_reward_regret':argmin_tied(regret,raw_cost,ids),
                'mission_first':int(mission_i)}
            item = dict(cost_scale=scale,weight_set=weight_name,
                        selected={k:ids[i] for k,i in chosen.items()},
                        policy_scores=[dict(id=ids[i],mission_success=float(mission[i]),
                            operational_failure=float(failure[i]), mean_J_user=float(raw_cost[i]),
                            corrected_cost=float(f[i,:,2].mean()),worst_loss=float(worst[i]),
                            common_reward_regret=float(regret[i]),
                            scenario_features=f[i].tolist()) for i in range(20)])
            all_scores.append(item)
            if scale == protocol['main_cost_scale'] and weight_name == protocol['main_weight_set']:
                main_scores = item
                # Explicit competitor loop independently verifies vectorized G computation.
                brute = np.array([max(float(np.dot(weights[k], f[i,s]-f[j,s]))
                    for s in range(4) for k in range(len(weights)) for j in range(20)) for i in range(20)])
                assert np.allclose(brute,regret,atol=1e-14,rtol=0)
    assert main_scores is not None
    selected = main_scores['selected']
    unique_selected = sorted(set(selected.values()))
    fresh = protocol['fresh_evaluation']
    fresh_seeds = set(range(fresh['seed_start'], fresh['seed_start']+fresh['target_count']))
    assert not fresh_seeds.intersection(r['seed'] for rows in data for r in rows)
    assert not fresh_seeds.intersection(r['seed'] for rows in selected_validation for r in rows)
    # Strict Pareto dominance at every scenario for all three feature losses.
    f = np.asarray([x['scenario_features'] for x in main_scores['policy_scores']])
    dominance = {ids[i]:[ids[j] for j in range(20) if j != i and
                  np.all(f[j] <= f[i]+1e-12) and np.any(f[j] < f[i]-1e-12)] for i in range(20)}
    out = dict(protocol_sha256=digest(HERE/'protocol.json'), policy_count=20,
               development_episode_count=sum(map(len,data)),
               matched_keys_per_policy=len(reference), all_targets_matched=True,
               source_note='The former test set is reused as development data for selection.',
               main=main_scores, sensitivity=all_scores,
               pareto_dominators_by_all_scenarios_and_features=dominance,
               unique_selected=unique_selected, fresh_gate_triggered=len(unique_selected)>1,
               counts=dict(new_training_steps=0,new_environment_episodes=0),
               full_bank_oracle_scope='Development finite bank only; no full-policy optimum claim')
    write(HERE/'development_results.json',out)
    write(HERE/'policy_bank.json',dict(policies=bank,selected=selected,unique_selected=unique_selected))
    snapshot = []
    for p in sorted(set(paths)):
        st=p.stat()
        snapshot.append(dict(path=str(p),sha256=digest(p),size=st.st_size,mtime_ns=st.st_mtime_ns))
    write(HERE/'source_snapshot.json',dict(files=snapshot))
    with (HERE/'policy_scores.csv').open('w',encoding='utf-8',newline='') as stream:
        fields=['id','mission_success','operational_failure','mean_J_user','corrected_cost','worst_loss','common_reward_regret']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in main_scores['policy_scores']:
            writer.writerow({key:row[key] for key in fields})
    print(json.dumps(dict(selected=selected,unique_selected=unique_selected,
        selected_scores=[x for x in main_scores['policy_scores'] if x['id'] in unique_selected],
        sensitivity=[dict(scale=x['cost_scale'],weight_set=x['weight_set'],selected=x['selected']) for x in all_scores]),indent=2))


if __name__ == '__main__':
    main()
