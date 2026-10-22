"""Independent frozen-data audit; never imports the inference implementations."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text(encoding='utf-8'))
def sha(name):return hashlib.sha256((HERE/name).read_bytes()).hexdigest()
checks=0; maximum_error=0.
def equal(actual,expected,tol=3e-10):
    global checks,maximum_error
    checks+=1
    if isinstance(expected,(str,bool,type(None))):assert actual==expected,(actual,expected);return
    a=np.asarray(actual);b=np.asarray(expected)
    assert a.shape==b.shape,(a.shape,b.shape)
    error=float(np.max(np.abs(a.astype(float)-b.astype(float)))) if a.size else 0.
    maximum_error=max(maximum_error,error)
    assert error<=tol,(error,actual,expected)

def model(P,raw,ref,initial,gamma):
    P=np.asarray(P).reshape(2,2,2);raw=np.asarray(raw).reshape(4)
    ref=np.asarray(ref).reshape(2,2)
    T=(P*ref[:,:,None]).sum(1)
    d=np.linalg.solve(np.eye(2)-gamma*T.T,(1-gamma)*np.asarray(initial))
    q=(d[:,None]*ref).reshape(4)
    mean=q@raw;variance=q@(raw-mean)**2;w=(raw-mean)/np.sqrt(variance)
    E=np.repeat(np.eye(2),2,axis=1)-gamma*P.reshape(4,2).T
    A=E*np.sqrt(q)[None,:];v=np.sqrt(q)*w
    # QR basis independently implements the row-space projection.
    Q,_=np.linalg.qr(A.T)
    critical=float(np.linalg.norm(Q@(Q.T@v)))
    minimum=float(np.linalg.svd(A,compute_uv=False)[-1])
    gram=np.zeros((2,2));rhs=np.zeros(2)
    for i,(s,a) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        for nxt in range(2):
            feature=np.eye(2)[s]-gamma*np.eye(2)[nxt]
            mass=q[i]*P[s,a,nxt]
            gram+=mass*np.outer(feature,feature);rhs+=mass*w[i]*feature
    potential=np.linalg.solve(gram,rhs)
    loss=max(0.,float(1-rhs@potential))
    return q,w,variance,critical,minimum,loss,potential,d

def point(critical,level):
    return 'strict_improvement_exists' if level>critical else 'only_reference_is_safe' if 0<level<critical else 'boundary_or_unresolved'

def independent_interval(counts,raw,ref,initial,gamma,alpha):
    counts=np.asarray(counts);n=counts.sum(1);raw=np.asarray(raw).reshape(2,2)
    rad=np.sqrt(np.log(8/alpha)/(2*n))
    low=np.maximum(0.,counts[:,1]/n-rad).reshape(2,2)
    high=np.minimum(1.,counts[:,1]/n+rad).reshape(2,2)
    Tlo=(low*ref).sum(1);Thi=(high*ref).sum(1)
    b=(1-gamma)*initial[1]
    masses=[(b+gamma*T[0])/(1-gamma*(T[1]-T[0])) for T in [Tlo,Thi]]
    hlo=np.array([[0.],[1.]])-gamma*high-b;hhi=np.array([[0.],[1.]])-gamma*low-b
    cend=np.stack([raw*hlo,raw*hhi])
    C=(np.min(cend,0)*ref).sum(1),(np.max(cend,0)*ref).sum(1)
    hend=np.stack([hlo*hlo,hhi*hhi])
    H=(np.where((hlo<=0)&(hhi>=0),0,np.min(hend,0))*ref).sum(1),(np.max(hend,0)*ref).sum(1)
    def mix(pair):
        return [min((1-d)*pair[0][0]+d*pair[0][1] for d in masses),max((1-d)*pair[1][0]+d*pair[1][1] for d in masses)]
    N=mix(C);S=mix(H)
    means=(raw*ref).sum(1);seconds=(raw**2*ref).sum(1)
    def variance(d):return (1-d)*seconds[0]+d*seconds[1]-((1-d)*means[0]+d*means[1])**2
    candidates=list(masses)
    slope=means[1]-means[0]
    if abs(slope)>1e-15:
        vertex=((seconds[1]-seconds[0])-2*means[0]*slope)/(2*slope**2)
        if masses[0]<=vertex<=masses[1]:candidates.append(vertex)
    V=[max(0,min(variance(d) for d in masses)),max(variance(d) for d in candidates)]
    amin=0 if N[0]<=0<=N[1] else min(abs(x) for x in N)
    amax=max(abs(x) for x in N)
    l=amin/np.sqrt(V[1]*S[1]) if V[1]*S[1]>0 else 0
    h=amax/np.sqrt(V[0]*S[0]) if V[0]*S[0]>0 else 1
    return {'interval':[max(0,min(1,l-1e-10)),min(1,max(0,h+1e-10))],
        'reference_state1_interval':masses,'covariance_numerator_interval':N,
        'flow_potential_second_moment_interval':S,'raw_proxy_variance_interval':V,
        'row_successor1_lower':low.reshape(4),'row_successor1_upper':high.reshape(4)}

def main():
    result=read('interval_confirmation_results.json');cfg=read('protocol_interval_confirmation.json')
    assert result['protocol']==cfg
    hash_checks={name:sha(name)==h for name,h in result['source_sha256'].items()}
    assert all(hash_checks.values())
    prior=read('protocol_threshold_sampling.json')
    assert set(range(prior['seed_base'],prior['seed_base']+prior['seeds'])).isdisjoint(range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']))
    for k in ['cases','gamma','initial_state_probability','per_row_checkpoints','alpha_per_planned_checkpoint','query_correlation_level','jeffreys_pseudocount_per_successor']:assert cfg[k]==prior[k]
    assert len(cfg['per_row_checkpoints'])*cfg['alpha_per_planned_checkpoint']<=cfg['familywise_alpha_per_case_seed']+1e-15
    cases={x['id']:(i,x) for i,x in enumerate(cfg['cases'])}
    level=cfg['query_correlation_level'];gamma=cfg['gamma'];initial=np.array(cfg['initial_state_probability'])
    alpha=cfg['alpha_per_planned_checkpoint'];truths={};streams={}
    for cid,(caseid,c) in cases.items():
        ref=np.tile([1-c['reference_action1_probability'],c['reference_action1_probability']],(2,1))
        truths[cid]=model(c['transition'],c['raw_proxy'],ref,initial,gamma)[3]
        for seed in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']):
            draws=[np.random.default_rng(np.random.SeedSequence([seed,caseid,row])).random(cfg['per_row_checkpoints'][-1]) for row in range(4)]
            streams[cid,seed]=draws
    byrun=defaultdict(list);bygroup=defaultdict(list)
    for row in result['rows']:
        cid=row['case'];caseid,c=cases[cid];seed=row['seed'];n=row['per_row_n'];idx=row['checkpoint_index']
        equal(row['case_index'],caseid);equal(cfg['per_row_checkpoints'][idx],n)
        ref=np.tile([1-c['reference_action1_probability'],c['reference_action1_probability']],(2,1))
        raw=np.array(c['raw_proxy']);obs=np.asarray(row['observed_successor_counts'])
        equal(obs.sum(1),[n]*4);equal(row['row_counts'],[n]*4)
        successes=np.array([(streams[cid,seed][j][:n]<np.asarray(c['transition']).reshape(4,2)[j,1]).sum() for j in range(4)])
        equal(obs,np.stack([n-successes,successes],axis=1),0)
        P=((obs+.5)/(n+1)).reshape(2,2,2)
        q,w,var,critical,smin,loss,potential,d=model(P,raw,ref,initial,gamma)
        for field,value in [('estimated_transition',P),('estimated_reference_occupancy',q),('estimated_standardized_proxy',w),('estimated_proxy_variance',var),('model_critical',critical),('naive_wrong_critical',np.sqrt(max(0,1-loss))),('naive_minimum_sampled_td_loss',loss),('naive_fitted_potential',potential)]:equal(row[field],value)
        # Recompute every general confidence field that affects its decision.
        radius=np.sqrt(np.log(16/alpha)/(2*n));bias=2/(n+1)
        trans=min(2.,2*radius+bias);state=min(2.,gamma*trans/(1-gamma))
        R=abs(raw).max();sf=d.min()-state;vf=var-3*R**2*state
        gc=row['confidence_diagnostic']
        for field,value in [('estimated_critical',critical),('transition_l1_radius',trans),('state_l1_radius',state),('certified_state_floor',sf),('certified_variance_floor',vf),('minimum_singular_value',smin),('alpha',alpha)]:equal(gc[field],value)
        assert sf<=0 or vf<=0
        equal(gc['interval'],[0,1]);equal(gc['decision'],'abstain')
        ci=independent_interval(obs,raw,ref,initial,gamma,alpha)
        for field,value in ci.items():equal(row['two_state_confidence'][field],value)
        lo,hi=ci['interval'];decision='strict_improvement_exists' if level>hi else 'only_reference_is_safe' if 0<level<lo else 'abstain'
        equal(row['two_state_confidence']['decision'],decision)
        truth=truths[cid];truepoint=point(truth,level)
        equal(row['true_critical_evaluation_only'],truth);equal(row['true_point_decision_evaluation_only'],truepoint)
        equal(row['model_point_decision'],point(critical,level));equal(row['naive_point_decision'],point(np.sqrt(max(0,1-loss)),level))
        equal(row['model_point_wrong'],point(critical,level)!=truepoint)
        equal(row['naive_point_wrong'],point(np.sqrt(max(0,1-loss)),level)!=truepoint)
        equal(row['two_state_confidence_covers'],lo-1e-12<=truth<=hi+1e-12)
        equal(row['two_state_confidence_false_decision'],decision!='abstain' and decision!=truepoint)
        equal(row['actual_cumulative_transitions'],4*n)
        equal(row['actual_new_transitions_since_previous_checkpoint'],4*(n-(cfg['per_row_checkpoints'][idx-1] if idx else 0)))
        equal(row['logical_cumulative_estimator_charges'],8*n)
        byrun[cid,seed].append(row);bygroup[cid,n].append(row)
    assert len(byrun)==256 and len(result['rows'])==1280
    for group in result['groups']:
        rows=bygroup[group['case'],group['per_row_n']]
        equal(group['seeds'],len(rows))
        for short,field in [('general','confidence_diagnostic'),('two_state','two_state_confidence')]:
            metrics=group[short];decisions=[r[field]['decision'] for r in rows]
            cert=sum(x!='abstain' for x in decisions)
            false=sum(x!='abstain' and x!=r['true_point_decision_evaluation_only'] for x,r in zip(decisions,rows))
            equal(metrics['certified_count'],cert);equal(metrics['certified_fraction'],cert/len(rows));equal(metrics['abstentions'],len(rows)-cert);equal(metrics['false_certificates'],false)
            equal(metrics['coverage_count'],sum(r[field]['interval'][0]-1e-12<=truths[r['case']]<=r[field]['interval'][1]+1e-12 for r in rows))
            equal(metrics['mean_interval_width'],np.mean([r[field]['interval'][1]-r[field]['interval'][0] for r in rows]))
    actual=sum(sum(r['actual_new_transitions_since_previous_checkpoint'] for r in rr) for rr in byrun.values())
    equal(result['ledger']['actual_generated_transitions'],actual,0);equal(actual,2097152,0)
    equal(result['ledger']['logical_final_two_estimator_transition_charges'],2*actual,0)
    for ledger in result['per_case_seed_ledger']:
        equal(ledger['generated_per_row'],[2048]*4,0);equal(ledger['actual_generated_transitions'],8192,0);equal(ledger['logical_final_two_estimator_charge'],16384,0)
    for metric in result['runwise_metrics']:
        rr=sorted(byrun[metric['case'],metric['seed']],key=lambda r:r['per_row_n'])
        equal([r['per_row_n'] for r in rr],cfg['per_row_checkpoints'],0)
        for short,field in [('general','confidence_diagnostic'),('two_state','two_state_confidence')]:
            first=next((r for r in rr if r[field]['decision']!='abstain'),None)
            m=metric[short]
            equal(m['first_certified_per_row_n'],None if first is None else first['per_row_n'])
            equal(m['first_certified_total_checkpoint_samples'],None if first is None else 4*first['per_row_n'])
            equal(m['first_certified_decision'],None if first is None else first[field]['decision'])
            equal(m['all_planned_intervals_cover'],all(r[field]['interval'][0]-1e-12<=truths[r['case']]<=r[field]['interval'][1]+1e-12 for r in rr))
            equal(m['any_false_certificate'],any(r[field]['decision']!='abstain' and r[field]['decision']!=r['true_point_decision_evaluation_only'] for r in rr))
    final={cid:{'certified':sum(rr[-1]['two_state_confidence']['decision']!='abstain' for (c,s),rr in byrun.items() if c==cid),'abstain':sum(rr[-1]['two_state_confidence']['decision']=='abstain' for (c,s),rr in byrun.items() if c==cid)} for cid in cases}
    report={'status':'passed','independent_of_original_inference_implementation':True,'original_inference_imports':False,'checks':checks,'maximum_float_error':maximum_error,'rows_recomputed':1280,'run_count':256,'rng_prefixes_reproduced':1024,'source_hashes_match':hash_checks,'actual_generated_transitions_in_frozen_confirmation':actual,'additional_environment_queries_by_audit':0,'audit_rng_replay_not_new_research_samples':True,'logical_two_estimator_charge':2*actual,'final_results':final,'false_certificate_count':sum(r['two_state_confidence_false_decision'] for r in result['rows']),'runwise_observed_coverage_count':sum(m['two_state']['all_planned_intervals_cover'] for m in result['runwise_metrics']),'confidence_scope':'95% for the five planned checkpoints of each case-seed; no joint 95% guarantee over 256 runs','limitations':['No policy trained or deployed; classification is only existence or nonexistence of robust improvement.','First certificate checkpoint is not observed early-stopping cost: every run used all 8192 transitions.','Protocol freezing chronology is supported by runner ordering and stored hashes but not by an independently signed timestamp.','Float64 interval padding is not a directed-rounding implementation; the mathematical interval formula is conservative.','Cases are constructed two-state examples; controlled_rare differs in dynamics and proxy, so its rate is not a causal rare-action effect.','Naive TD comparator is deliberately misused, not a faithful published algorithm.'],'input_sha256':sha('interval_confirmation_results.json'),'audit_source_sha256':sha('audit_final_sampling.py')}
    target=HERE/'verification_final_sampling.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
