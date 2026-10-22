"""Independent saved-artifact audit; no training or audited source imports."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import torch
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
RUN = HERE/'run_02'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(v, k):
    ans = np.zeros(len(v))
    ans[np.argsort(v,kind='stable')[:k]] = 1
    return ans


def expected_weights(r, method, alpha):
    n,m = r.shape
    k = round(n*alpha)
    if method=='erm':
        return np.ones_like(r)/(n*m)
    if method=='same_batch':
        return np.broadcast_to(rank(np.mean(r,axis=1),k)[:,None],r.shape)/(k*m)
    if method=='crossfit_loo':
        return np.stack([rank(np.mean(np.delete(r,j,axis=1),axis=1),k) for j in range(m)],axis=1)/(k*m)
    ans = np.zeros_like(r)
    half=m//2
    for held in [list(range(half)),list(range(half,m))]:
        selected = [j for j in range(m) if j not in held]
        ans[:,held] = rank(r[:,selected].mean(axis=1),k)[:,None]/(k*m)
    return ans


def main():
    cfg=json.loads((HERE/'protocol.json').read_text(encoding='utf8'))
    result=json.loads((RUN/'results.json').read_text(encoding='utf8'))
    manifest=json.loads((RUN/'artifact_manifest.json').read_text(encoding='utf8'))
    provenance=json.loads((RUN/'provenance.json').read_text(encoding='utf8'))
    checks=0
    for relative,digest in manifest['sha256'].items():
        assert sha(RUN/relative)==digest
        checks+=1
    for path,digest in provenance['source_hashes'].items():
        assert sha(Path(path))==digest
        checks+=1
    assert len(result['runs'])==len(cfg['training_seeds'])*len(cfg['methods'])==16
    assert result['status']=='completed'
    checks+=2
    paired={}
    final_by_seed={}
    max_error=0.
    max_gradient_norm=0.
    clipped_batches=0
    for row in result['runs']:
        seed,method=row['seed'],row['method']
        directory=RUN/f'seed_{seed}__{method}'
        with np.load(directory/'training_batches.npz') as data:
            r,w=data['returns'],data['weights']
            assert r.shape==(cfg['updates'],cfg['tasks_per_batch'],cfg['repetitions'])
            assert np.all(r>=1) and np.all(r<=cfg['horizon']) and np.all(r==np.floor(r))
            expected_baseline=cfg['initial_baseline']
            live=0
            for t,returns in enumerate(r):
                target=expected_weights(returns,method,cfg['tail_fraction'])
                error=float(np.max(np.abs(target-w[t])))
                assert error<1e-14
                max_error=max(max_error,error)
                assert abs(data['baseline_before'][t]-expected_baseline)<1e-11
                expected_baseline=cfg['baseline_decay']*expected_baseline+(1-cfg['baseline_decay'])*float(returns.mean())
                live+=int(returns.sum())
                assert data['cumulative_live_steps'][t]==live
                checks+=3
            assert abs(row['final_baseline']-expected_baseline)<1e-11
            assert live==row['training_live_steps']
            assert row['training_episodes']==r.size==40960
            assert row['training_horizon_slots']==r.size*cfg['horizon']
            assert row['training_updates']==cfg['updates']
            checks+=5
            norms=data['gradient_norm_before_clip']
            clipped_batches+=int(np.sum(norms>cfg['gradient_clip_norm']))
            max_gradient_norm=max(max_gradient_norm,float(norms.max()))
            state=torch.load(directory/'initial_policy.pt',map_location='cpu',weights_only=True)
            if seed not in paired:
                paired[seed]=(data['tasks'].copy(),state)
            else:
                assert np.array_equal(paired[seed][0],data['tasks'])
                assert all(torch.equal(state[k],paired[seed][1][k]) for k in state)
                checks+=2
        with np.load(directory/'evaluation.npz') as data:
            for label in ['initial','final']:
                ret=data[label+'_returns']
                mean=ret.mean(1)
                k=round(len(mean)*cfg['tail_fraction'])
                stats=dict(mean_return=float(mean.mean()),task_lower_cvar=float(np.sort(mean)[:k].mean()),
                           task_q25=float(np.quantile(mean,cfg['tail_fraction'])),
                           episode_survival_at_horizon_fraction=float(np.mean(ret==cfg['horizon'])),
                           live_steps=int(ret.sum()))
                for key,value in stats.items():
                    assert abs(value-row[label][key])<1e-11
                    checks+=1
            if seed not in final_by_seed:
                final_by_seed[seed]={}
            final_by_seed[seed][method]=row['final']['task_lower_cvar']
            if method!='erm':
                with np.load(RUN/f'seed_{seed}__erm'/'evaluation.npz') as ref:
                    assert np.array_equal(data['initial_returns'],ref['initial_returns'])
                    assert np.array_equal(data['task_parameters'],ref['task_parameters'])
                    checks+=2
        assert row['initial_policy_hash']==sha(directory/'initial_policy.pt')
        assert row['final_policy_hash']==sha(directory/'final_policy.pt')
        checks+=2
    for method,summary in result['summary'].items():
        rows=[r for r in result['runs'] if r['method']==method]
        finals=np.array([r['final']['task_lower_cvar'] for r in rows])
        vals=dict(seed_count=len(rows),final_task_cvar_mean=finals.mean(),
                  final_task_cvar_std_across_training_seeds=finals.std(ddof=1),
                  initial_task_cvar_mean=np.mean([r['initial']['task_lower_cvar'] for r in rows]),
                  final_mean_return=np.mean([r['final']['mean_return'] for r in rows]),
                  training_episodes_per_seed=rows[0]['training_episodes'],
                  training_live_steps_mean=np.mean([r['training_live_steps'] for r in rows]))
        for key,value in vals.items():
            assert abs(float(value)-summary[key])<1e-10
            checks+=1
    for method in ['erm','crossfit_twofold','crossfit_loo']:
        delta=np.array([final_by_seed[s][method]-final_by_seed[s]['same_batch'] for s in cfg['training_seeds']])
        row=result['paired_contrasts'][method+'_minus_same_batch']
        half=student_t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/math.sqrt(len(delta))
        assert np.array_equal(delta,row['paired_seed_differences'])
        assert np.max(np.abs(np.array(row['descriptive_student_t_95_interval'])-[delta.mean()-half,delta.mean()+half]))<1e-12
        checks+=2
    output={'status':'passed','checks':checks,'run':'run_02','max_weight_difference':max_error,
            'max_preclip_gradient_norm':max_gradient_norm,'clipped_batches':clipped_batches,
            'source_sha256':provenance['source_hashes'],'artifact_manifest_sha256':sha(RUN/'artifact_manifest.json'),
            'verifier_sha256':sha(Path(__file__)),
            'review':['Full undiscounted return times full alive-trajectory score, normalized by fixed horizon, is an ordinary valid unselected score estimator.',
                      'Baseline uses previous batches only; weights computed without autograd; held-out return does not enter its own cross-fit mask.',
                      'Fixed k and fixed k*M denominator; stable task-index ties are explicit.',
                      'Adam and gradient clipping do not inherit an unbiased-update theorem from the pre-optimizer score estimator.',
                      'Equal episodes and updates are verified; actual environment live steps differ and are separately reported.',
                      'Initial networks, task streams and initial evaluation returns match within each seed. Predrawn full-horizon action uniforms make RNG consumption independent of survival.',
                      'Final metric is a finite-replication plug-in task CVaR, with observed near-ceiling results. It is not an exact risk certificate or evidence that correction improves learning.',
                      'The interrupted run_01 is preserved with an engineering correction record; the verified complete analysis is run_02 only.']}
    (HERE/'verify_pilot_results.json').write_text(json.dumps(output,indent=2),encoding='utf8')
    print(json.dumps({k:output[k] for k in ['status','checks','max_weight_difference','max_preclip_gradient_norm','clipped_batches']},indent=2))


if __name__=='__main__':
    main()
