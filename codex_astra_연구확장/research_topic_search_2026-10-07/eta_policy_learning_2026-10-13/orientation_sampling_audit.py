"""Independently audit all packed orientation observations and deployments."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
gamma=.8;scale=.2;tau=.2;low=1/np.sqrt(2);high=.9
g=np.array([1.,1.,-1.,-1.])/2;b=np.array([1.,-1.,1.,-1.])/2;k=np.array([1.,-1.,-1.,1.])/2
n=(-17*g+4*b)/np.sqrt(305);m=(4*g+17*b)/np.sqrt(305)
v=(n+m)/np.sqrt(2);e=(m-n)/np.sqrt(2)
q=np.full(4,.25);raw=2*v;initial=np.array([.5,.5]);K=20*np.sqrt(2)/np.sqrt(305)
C=np.repeat(np.eye(2),2,axis=1);p0=np.array([.2,.4,.6,.8])
E0=C-gamma*np.stack([1-p0,p0],axis=0)
checks=0;maximum_error=0.

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def same(a,b,tol=2e-10):
    global checks,maximum_error
    checks+=1
    if isinstance(b,(str,bool,type(None))):assert a==b,(a,b);return
    a=np.asarray(a);b=np.asarray(b);assert a.shape==b.shape
    gap=float(np.max(np.abs(a.astype(float)-b.astype(float)))) if a.size else 0.
    maximum_error=max(maximum_error,gap)
    assert gap<=tol,(gap,a,b)
def R(theta):
    return np.eye(4)+(np.cos(theta)-1)*(np.outer(e,e)+np.outer(k,k))+np.sin(theta)*(np.outer(k,e)-np.outer(e,k))
def transition(theta):return ((C-E0@R(theta))/gamma).T.reshape(2,2,2)
def independent_policy(counts,method):
    if method=='reference':return np.ones((2,2))/2,0.
    theta=0.
    if method=='estimated_axis':
        points=np.asarray(counts)[:,1]/np.asarray(counts).sum(1)
        sine=-K*(k@points)
        theta=float(np.arcsin(np.clip(sine,-np.sin(.1),np.sin(.1))))
    elif method!='no_data_axis_zero':raise ValueError(method)
    proposed=q+(tau/2)*(R(theta).T@m)
    policy=proposed.reshape(2,2)/proposed.reshape(2,2).sum(1)[:,None]
    return policy,theta
def actual_evaluation(theta,policy):
    P=transition(theta)
    T=np.einsum('sa,san->sn',policy,P)
    d=np.linalg.solve(np.eye(2)-gamma*T.T,(1-gamma)*initial)
    mu=(d[:,None]*policy).ravel();z=2*(mu-q)
    x=raw@(mu-q);orth=z-x*v;y=np.linalg.norm(orth)
    lo=scale*(low*x-np.sqrt(1-low*low)*y)
    hi=scale*(high*x-np.sqrt(1-high*high)*y)
    E=C-gamma*P.reshape(4,2).T
    same(E@mu,(1-gamma)*initial)
    return {'occupancy':mu.tolist(),'worst_low_improvement':float(lo),'worst_high_improvement':float(hi)}

def main():
    run=HERE/'orientation_run_01';result=read(run/'results.json')
    assert result['status']=='completed'
    cfg=read(HERE/'protocol_orientation_learning.json');assert result['protocol']==cfg
    source_checks={name:sha(HERE/name)==h for name,h in result['source_sha256'].items()}
    assert all(source_checks.values())
    manifest=read(run/'artifact_manifest.json')['sha256']
    assert all(sha(run/name)==h for name,h in manifest.items())
    assert read(run/'provenance.json')['source_sha256_before_first_draw']==result['source_sha256']
    checkpoints=cfg['checkpoints'];maxm=max(c['per_row_m'] for c in checkpoints)
    alpha=cfg['alpha_per_checkpoint'];assert len(checkpoints)*alpha<=cfg['alpha_runwise']+1e-15
    for cp in checkpoints:
        theoretical_m=int(np.ceil(scale*tau*K*K*np.log(2/alpha)/(2*cp['eta_bounded']*np.cos(.1)**2)))
        same(cp['per_row_m'],theoretical_m,0)
        same(cp['total_used_prefix_transitions'],4*theoretical_m,0)
    byrun=defaultdict(list);bygroup=defaultdict(list)
    for row in result['rows']:byrun[row['case_index'],row['seed']].append(row)
    assert len(byrun)==len(cfg['theta_simulator_and_evaluation'])*cfg['seeds']==320
    ledger_bykey={(l['case_index'],l['seed']):l for l in result['ledgers']}
    replayed=0;packed_bytes=0;outputs=0;estimated_joint=0;confidence_count=0;confidence_runwise=0
    failures=[];runwise_failure=[];minimum_estimated_gain=1.;maximum_estimated_loss=0.;maximum_angle_error=0.
    for (case_index,seed),rows in byrun.items():
        theta=cfg['theta_simulator_and_evaluation'][case_index];P=transition(theta).reshape(4,2)
        ledger=ledger_bykey[case_index,seed];path=run/ledger['raw_path']
        same(sha(path),ledger['raw_sha256'])
        with np.load(path,allow_pickle=False) as data:
            packed=np.asarray(data['packed']);valid=int(data['valid_bits_per_row'])
        same(valid,maxm,0);same(packed.shape,[4,(maxm+7)//8],0)
        full=np.unpackbits(packed,axis=1,bitorder='little')
        assert np.all(full[:,maxm:]==0)
        bits=full[:,:maxm]
        for row_index in range(4):
            rng=np.random.default_rng(np.random.SeedSequence([seed,case_index,row_index]))
            expected=(rng.random(maxm)<P[row_index,1])
            assert np.array_equal(expected,bits[row_index])
            assert np.array_equal(np.packbits(expected,bitorder='little'),packed[row_index])
            replayed+=maxm
        packed_bytes+=packed.nbytes
        same(ledger['actual_generated_transitions'],4*maxm,0)
        assert {r['per_row_m'] for r in rows}=={c['per_row_m'] for c in checkpoints}
        covered_run=True;joint_run=True
        for row in rows:
            cp=next(c for c in checkpoints if c['per_row_m']==row['per_row_m'])
            samplem=row['per_row_m'];eta=row['eta_bounded'];same(eta,cp['eta_bounded'])
            ones=bits[:,:samplem].sum(1).astype(int)
            counts=np.stack([samplem-ones,ones],axis=1)
            same(row['root_row_counts'],counts,0)
            radius=K/np.cos(.1)*np.sqrt(np.log(2/alpha)/(2*samplem))
            same(row['theta_radius'],radius)
            same(row['theoretical_loss_upper_bound'],scale*tau*radius**2)
            assert row['theoretical_loss_upper_bound']<=eta+1e-14
            assert [o['method'] for o in row['outputs']]==cfg['methods']
            for output in row['outputs']:
                method=output['method'];policy,estimate=independent_policy(counts,method)
                same(output['theta_estimate'],estimate);same(output['policy'],policy)
                evaluated=actual_evaluation(theta,policy)
                for field,value in evaluated.items():same(output['deployed_population_evaluation_only'][field],value)
                safe=bool(evaluated['worst_low_improvement']>=-eta-cfg['evaluation_tolerance'])
                gain=bool(evaluated['worst_high_improvement']>=cfg['fixed_high_gain']-cfg['evaluation_tolerance'])
                covered=bool(abs(theta-estimate)<=radius+1e-12) if method=='estimated_axis' else None
                same(output['safe_evaluation_only'],safe)
                same(output['fixed_gain_evaluation_only'],gain)
                same(output['joint_evaluation_only'],safe and gain)
                same(output['confidence_event_evaluation_only'],covered)
                bygroup[case_index,eta,method].append(output);outputs+=1
                if method=='estimated_axis':
                    estimated_joint+=safe and gain;confidence_count+=covered
                    covered_run=covered_run and covered;joint_run=joint_run and safe and gain
                    minimum_estimated_gain=min(minimum_estimated_gain,evaluated['worst_high_improvement'])
                    maximum_estimated_loss=max(maximum_estimated_loss,-evaluated['worst_low_improvement'])
                    maximum_angle_error=max(maximum_angle_error,abs(theta-estimate))
                    if covered:assert safe and gain
                    if not safe or not gain:failures.append({'case_index':case_index,'seed':seed,'eta':eta,'safe':safe,'gain':gain,'covered':covered})
        confidence_runwise+=covered_run
        if not joint_run:runwise_failure.append({'case_index':case_index,'seed':seed})
    for group in result['groups']:
        rr=bygroup[group['case_index'],group['eta_bounded'],group['method']]
        same(group['theta_evaluation_only'],cfg['theta_simulator_and_evaluation'][group['case_index']])
        expected={'seeds':len(rr),'safe_count':sum(o['safe_evaluation_only'] for o in rr),'gain_count':sum(o['fixed_gain_evaluation_only'] for o in rr),'joint_count':sum(o['joint_evaluation_only'] for o in rr)}
        for field,value in expected.items():same(group[field],value)
    same(result['actual_generated_transitions'],replayed,0)
    same(result['logical_method_charges'],replayed*len(cfg['methods']),0)
    assert len(result['rows'])==960 and outputs==2880 and estimated_joint==960
    methodtotals={method:{'safe':sum(o['safe_evaluation_only'] for (ci,eta,m),rr in bygroup.items() if m==method for o in rr),'gain':sum(o['fixed_gain_evaluation_only'] for (ci,eta,m),rr in bygroup.items() if m==method for o in rr),'joint':sum(o['joint_evaluation_only'] for (ci,eta,m),rr in bygroup.items() if m==method for o in rr)} for method in cfg['methods']}
    report={'status':'passed','checks':checks,'maximum_numeric_error':maximum_error,
        'original_learner_or_runner_imported':False,'source_hashes_match':source_checks,
        'run_manifest_entries_checked':len(manifest),'all_run_manifest_hashes_match':True,
        'raw_stream_files_checked':len(byrun),'raw_row_streams_checked':len(byrun)*4,
        'raw_uncompressed_packed_bytes_checked':packed_bytes,'raw_bits_and_RNG_replayed':replayed,
        'checkpoint_rows_recomputed':len(result['rows']),'method_outputs_recomputed':outputs,
        'actual_unique_research_next_state_observations':replayed,
        'logical_three_method_charges':replayed*len(cfg['methods']),
        'additional_research_queries':0,'replays_are_audit_not_new_experiment':True,
        'estimated_axis_joint_successes':estimated_joint,'estimated_axis_trials':960,
        'estimated_axis_actual_failures':failures,'estimated_axis_runwise_failures':runwise_failure,
        'estimated_axis_observed_confidence_events':confidence_count,
        'estimated_axis_observed_runwise_confidence_events':confidence_runwise,
        'minimum_estimated_axis_actual_bounded_high_gain':minimum_estimated_gain,
        'maximum_estimated_axis_actual_bounded_safety_loss':maximum_estimated_loss,
        'maximum_estimated_axis_absolute_angle_error':maximum_angle_error,
        'baseline_totals':methodtotals,
        'limitations':['Fixed-gain eta-safety goal, not near-optimal eta-safe full-regret learning.','Known rotation family and fixed q/proxy/critical scalar; only orientation is unknown.','Real stationary policies are evaluated at their actual true-model occupancy.','Three prefix checkpoints share each maximum-budget stream; their budgets must not be added as unique samples.','Every case-seed generated maximum budget; prefix cost is not observed early-stopping cost.','95% confidence is runwise across three planned eta checkpoints, not joint across 320 runs.','960 observed successes do not prove zero failure probability.','Budget inverse-eta relation follows a prescribed theoretical sufficient formula; no empirical rate exponent or minimax optimality is inferred.','Nonlearning reference and fixed-zero-axis arms are diagnostic baselines, not reproductions of published safe RL algorithms.','This is fast Bernoulli transition sampling and finite-model policy learning, not GPU or neural RL training.'],
        'sources':{'orientation_run_01/results.json':sha(run/'results.json'),'orientation_sampling_audit.py':sha(__file__)}}
    target=HERE/'orientation_sampling_audit.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
