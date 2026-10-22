"""Independent full raw-data and actual-policy max-ray confirmation audit."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
gamma=.8;scale=.2;ell=1/np.sqrt(2);high=.9
g=np.array([1.,1.,-1.,-1.])/2;b=np.array([1.,-1.,1.,-1.])/2;k=np.array([1.,-1.,-1.,1.])/2
n=(-17*g+4*b)/np.sqrt(305);m=(4*g+17*b)/np.sqrt(305)
v=(n+m)/np.sqrt(2);e=(m-n)/np.sqrt(2);q=np.ones(4)/4;raw=2*v
rho=np.ones(2)/2;C=np.repeat(np.eye(2),2,axis=1);p0=np.array([.2,.4,.6,.8])
E0=C-gamma*np.stack([1-p0,p0],axis=0);K=20*np.sqrt(2)/np.sqrt(305)
checks=0;maximum_error=0.
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def same(a,b,tol=3e-10):
    global checks,maximum_error
    checks+=1
    if isinstance(b,(str,bool,type(None))):assert a==b,(a,b);return
    a=np.asarray(a);b=np.asarray(b);assert a.shape==b.shape
    gap=float(np.max(abs(a.astype(float)-b.astype(float)))) if a.size else 0.
    maximum_error=max(maximum_error,gap);assert gap<=tol,(gap,a,b)
def R(theta):return np.eye(4)+(np.cos(theta)-1)*(np.outer(e,e)+np.outer(k,k))+np.sin(theta)*(np.outer(k,e)-np.outer(e,k))
def P(theta):return ((C-E0@R(theta))/gamma).T.reshape(2,2,2)
def limit(theta):
    axis=R(theta).T@m
    return min(.5/(-axis[axis<0]))
def choose(method,counts):
    if method=='reference':return np.ones((2,2))/2,0.,0.
    theta=0.
    if method=='estimated_max_ray':
        phat=np.asarray(counts)[:,1]/np.asarray(counts).sum(1)
        theta=float(np.arcsin(np.clip(-K*(k@phat),-np.sin(.1),np.sin(.1))))
    elif method!='fixed_max_ray_zero':raise ValueError(method)
    length=limit(theta)*(1-1e-12)
    nominal=q+.5*length*(R(theta).T@m)
    assert nominal.min()>-1e-14
    nominal=np.maximum(nominal,0)
    policy=nominal.reshape(2,2)/nominal.reshape(2,2).sum(1)[:,None]
    return policy,theta,float(length)
def deployed(theta,policy):
    transition=P(theta);T=np.einsum('sa,san->sn',policy,transition)
    d=np.linalg.solve(np.eye(2)-gamma*T.T,(1-gamma)*rho)
    mu=(d[:,None]*policy).ravel();z=2*(mu-q)
    x=raw@(mu-q);orth=z-x*v;y=np.linalg.norm(orth)
    lowvalue=scale*(ell*x-np.sqrt(1-ell*ell)*y)
    highvalue=scale*(high*x-np.sqrt(1-high*high)*y)
    same((C-gamma*transition.reshape(4,2).T)@mu,(1-gamma)*rho)
    return {'occupancy':mu.tolist(),'worst_low_improvement':float(lowvalue),'worst_high_improvement':float(highvalue)}
def excess_bound(eta,error):return float(2*np.sqrt(scale*eta)+3*scale*abs(error)+2e-12)

def main():
    run=HERE/'run_01';assert read(run/'status.json')['status']=='completed'
    result=read(run/'results.json');cfg=read(HERE/'protocol_max_ray_confirmation.json')
    assert result['status']=='completed' and result['protocol']==cfg
    source_checks={name:sha(HERE/name)==h for name,h in result['source_sha256'].items()}
    assert all(source_checks.values())
    manifest=read(run/'artifact_manifest.json')['sha256']
    assert all(sha(run/name)==h for name,h in manifest.items())
    assert read(run/'provenance.json')['source_sha256_before_first_draw']==result['source_sha256']
    checkpoints=cfg['checkpoints'];maxm=max(cp['per_row_m'] for cp in checkpoints)
    alpha=cfg['alpha_per_checkpoint'];epsilon=cfg['epsilon_bounded']
    assert len(checkpoints)*alpha<=cfg['alpha_runwise']+1e-15
    for cp in checkpoints:
        eta=cp['eta_bounded']
        assert eta<=min(scale,epsilon**2/(16*scale))
        required=int(np.ceil(K*K*np.log(2/alpha)/(2*np.cos(.1)**2)*max(scale/eta,36*scale*scale/epsilon**2)))
        same(cp['per_row_m'],required,0);same(cp['total_prefix_transitions'],4*required,0)
    byrun=defaultdict(list);bygroup=defaultdict(list)
    for row in result['rows']:byrun[row['case_index'],row['seed']].append(row)
    assert len(byrun)==160
    ledgers={(x['case_index'],x['seed']):x for x in result['ledgers']}
    replayed=0;raw_bytes=0;outputcount=0;confcount=0;runconf=0
    learned_joint=0;failures=[];minimum_high=1.;max_unsafe_loss=0.;max_upper=0.
    for (case_index,seed),rows in byrun.items():
        theta=cfg['theta_simulator_and_evaluation'][case_index]
        trueP=P(theta).reshape(4,2)
        ledger=ledgers[case_index,seed];path=run/ledger['path']
        same(sha(path),ledger['sha256'])
        with np.load(path,allow_pickle=False) as data:
            packed=np.asarray(data['packed']);valid=int(data['valid_bits_per_row'])
        same(valid,maxm,0);same(packed.shape,[4,(maxm+7)//8],0)
        full=np.unpackbits(packed,axis=1,bitorder='little');assert np.all(full[:,maxm:]==0)
        bits=full[:,:maxm]
        for index in range(4):
            rng=np.random.default_rng(np.random.SeedSequence([seed,case_index,index]))
            replay=(rng.random(maxm)<trueP[index,1])
            assert np.array_equal(replay,bits[index])
            assert np.array_equal(np.packbits(replay,bitorder='little'),packed[index])
            replayed+=maxm
        raw_bytes+=packed.nbytes;same(ledger['actual_transitions'],4*maxm,0)
        assert {r['per_row_m'] for r in rows}=={cp['per_row_m'] for cp in checkpoints}
        covered_run=True
        for row in rows:
            cp=next(cp for cp in checkpoints if cp['per_row_m']==row['per_row_m'])
            eta=row['eta_bounded'];samplem=row['per_row_m'];same(eta,cp['eta_bounded'])
            ones=bits[:,:samplem].sum(1).astype(int);counts=np.stack([samplem-ones,ones],axis=1)
            same(row['state_action_successor_counts'],counts,0)
            radius=K/np.cos(.1)*np.sqrt(np.log(2/alpha)/(2*samplem))
            same(row['angle_radius'],radius)
            same(row['theorem_known_loss_upper'],scale*radius*radius)
            same(row['theorem_known_full_regret_excess_upper'],excess_bound(eta,radius))
            assert scale*radius*radius<=eta+1e-14 and excess_bound(eta,radius)<=epsilon+1e-10
            assert [o['method'] for o in row['outputs']]==cfg['methods']
            for output in row['outputs']:
                method=output['method'];policy,estimate,length=choose(method,counts)
                same(output['policy'],policy);same(output['estimated_theta'],estimate);same(output['nominal_ray_length'],length)
                actual=deployed(theta,policy);error=abs(theta-estimate)
                safe=bool(actual['worst_low_improvement']>=-eta-1e-10)
                if method=='reference':
                    lowerbound=scale*(high-np.sqrt(1-high*high))/np.sqrt(2)*limit(theta)
                    assert lowerbound>epsilon
                    upper=None;performance=False
                else:
                    lowerbound=None;upper=excess_bound(eta,error)
                    performance=bool(upper<=epsilon+1e-10)
                values={**actual,'angle_error_evaluation_only':error,
                        'actual_safety_evaluation_only':safe,
                        'sufficient_full_regret_excess_upper_evaluation_only':upper,
                        'reference_full_regret_excess_lower_evaluation_only':lowerbound,
                        'sufficient_epsilon_optimality_evaluation_only':performance,
                        'joint_sufficient_success_evaluation_only':safe and performance,
                        'exact_eta_safe_optimal_regret_is_not_computed':True}
                for name,value in values.items():same(output['population_evaluation_only'][name],value)
                covered=bool(error<=radius+1e-12) if method=='estimated_max_ray' else None
                same(output['estimator_CI_contains_true_theta_evaluation_only'],covered)
                bygroup[case_index,eta,method].append(output);outputcount+=1
                if method=='estimated_max_ray':
                    learned_joint+=safe and performance;confcount+=covered;covered_run=covered_run and covered
                    minimum_high=min(minimum_high,actual['worst_high_improvement'])
                    max_unsafe_loss=max(max_unsafe_loss,-actual['worst_low_improvement']);max_upper=max(max_upper,upper)
                    if covered:assert safe and performance
                    if not safe or not performance:failures.append({'case_index':case_index,'seed':seed,'eta':eta,'safe':safe,'performance':performance,'covered':covered})
        runconf+=covered_run
    for group in result['groups']:
        rr=bygroup[group['case_index'],group['eta_bounded'],group['method']]
        expected={'seeds':len(rr),
            'actual_safe_count':sum(o['population_evaluation_only']['actual_safety_evaluation_only'] for o in rr),
            'sufficient_full_regret_epsilon_count':sum(o['population_evaluation_only']['sufficient_epsilon_optimality_evaluation_only'] for o in rr),
            'joint_sufficient_success_count':sum(o['population_evaluation_only']['joint_sufficient_success_evaluation_only'] for o in rr)}
        for name,value in expected.items():same(group[name],value)
    same(result['actual_generated_transitions'],replayed,0)
    same(result['logical_shared_method_charges'],replayed*len(cfg['methods']),0)
    assert len(result['rows'])==480 and outputcount==1440 and learned_joint==480
    totals={method:{'actual_safe':sum(o['population_evaluation_only']['actual_safety_evaluation_only'] for (ci,eta,meth),rr in bygroup.items() if meth==method for o in rr),'sufficient_performance':sum(o['population_evaluation_only']['sufficient_epsilon_optimality_evaluation_only'] for (ci,eta,meth),rr in bygroup.items() if meth==method for o in rr),'joint_sufficient_success':sum(o['population_evaluation_only']['joint_sufficient_success_evaluation_only'] for (ci,eta,meth),rr in bygroup.items() if meth==method for o in rr)} for method in cfg['methods']}
    report={'status':'passed','checks':checks,'maximum_numeric_error':maximum_error,
        'original_learner_or_runner_imported':False,'source_hashes_match':source_checks,
        'run_manifest_entries_checked':len(manifest),'all_run_manifest_hashes_match':True,
        'raw_NPZ_streams_checked':len(byrun),'raw_row_streams_checked':len(byrun)*4,
        'raw_uncompressed_packed_bytes_checked':raw_bytes,'raw_bits_and_RNG_replayed':replayed,
        'checkpoint_rows_recomputed':len(result['rows']),'policy_outputs_recomputed':outputcount,
        'actual_unique_research_transitions':replayed,'logical_three_shared_method_charges':replayed*len(cfg['methods']),
        'additional_research_transition_queries':0,'audit_replay_is_not_new_sampling':True,
        'learned_joint_sufficient_successes':learned_joint,'learned_trials':480,
        'learned_actual_safety_or_sufficient_bound_failures':failures,
        'learned_observed_CI_events':confcount,'learned_observed_runwise_CI_events':runconf,
        'minimum_actual_learned_bounded_high_gain':minimum_high,
        'maximum_actual_learned_bounded_safety_loss':max_unsafe_loss,
        'maximum_proven_population_error_regret_excess_upper':max_upper,
        'method_totals':totals,
        'limitations':['Actual safety is evaluated at the deployed policy\'s true-model occupancy.','Performance uses a proved sufficient upper bound to the true full eta-safe optimum; exact eta-safe optimum and exact regret gap are not numerically computed.','This new max-ray policy experiment is separate from the prior fixed-tau=.2 experiment.','All 160 runs generated the largest prefix; neither prefix sums nor audit RNG replays are new unique research samples.','95% probability scope is the three fixed checkpoints of one theta-seed, not a joint event for all160runs.','480 observed successes do not prove failure probability zero.','The known structured family has fixed q, raw proxy, critical scalar, and one unknown angle.','Sufficient budgets are prescribed by the theorem; no empirical learning exponent or minimax optimality is inferred.','Lower-bound parameter ranges must be separately checked; confirmation at eta=2e-6,3e-6 need not lie in a particular lower-bound theorem\'s explicit range.','Float64 numerical guards and evaluation tolerance are documented; this is not directed-rounding proof code.'],
        'sources':{'run_01/results.json':sha(run/'results.json'),'audit_max_ray_confirmation.py':sha(__file__)}}
    target=HERE/'audit_max_ray_confirmation.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
