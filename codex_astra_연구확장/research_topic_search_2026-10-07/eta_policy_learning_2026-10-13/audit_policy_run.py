"""Independent raw-data audit; imports no root learner or run implementation."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
checks=0;maximum_error=0.

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def same(actual,expected,tol=3e-10):
    global checks,maximum_error
    checks+=1
    if isinstance(expected,(str,bool,type(None))):
        assert actual==expected,(actual,expected)
        return
    a=np.asarray(actual);b=np.asarray(expected)
    assert a.shape==b.shape,(a.shape,b.shape)
    gap=float(np.max(np.abs(a.astype(float)-b.astype(float)))) if a.size else 0.
    maximum_error=max(maximum_error,gap)
    assert gap<=tol,(gap,actual,expected)

def independent_coefficients(p):
    gamma=.8
    q=np.array([1-gamma,gamma*p/2,gamma*p/2,gamma*(1-p)])
    raw=np.array([0.,-1.,1.,1.]);mean=q@raw
    w=(raw-mean)/np.sqrt(q@((raw-mean)**2))
    change=np.array([0.,-gamma*p/2,gamma*p/2,0.])
    x=w@change
    whitened=change/np.sqrt(q);residue=whitened-x*np.sqrt(q)*w
    y=np.linalg.norm(residue)
    return tuple(.2*(r*x-np.sqrt(1-r*r)*y) for r in [np.sqrt(3/8),.9])

def independent_regret(p,u):
    low,high=independent_coefficients(p)
    return max(max(low,0)-low*u,high*(1-u))

def independent_optimum(p,eta):
    low,high=independent_coefficients(p)
    if low>=0:u=1.
    else:u=min(high/(high-low),eta/(-low))
    return u,independent_regret(p,u)

def independent_choice(method,successes,n,eta,alpha):
    point=successes/n;radius=np.sqrt(np.log(2/alpha)/(2*n))
    lo=max(.4,point-radius);hi=min(.6,point+radius)
    estimate=min(.6,max(.4,point))
    if method=='reference' or lo>hi:u=0.
    elif method=='plugin_uncertified':u=independent_optimum(estimate,eta)[0]
    elif method in ['point_tightening_global','point_tightening_sharp']:
        lip=1.04 if method=='point_tightening_global' else .208
        allowance=eta-lip*radius
        u=0. if allowance<=0 else independent_optimum(estimate,allowance)[0]
    elif method in ['ci_safe_point_objective','ci_minimax']:
        d=max(0,-independent_coefficients(lo)[0]);B=independent_coefficients(hi)[1]
        cap=1. if d==0 else min(1.,eta/d)
        if method=='ci_safe_point_objective':u=min(independent_optimum(estimate,eta)[0],cap)
        else:u=min(B/(B+d),cap)
    else:raise ValueError(method)
    u=min(1.,max(0.,float(u)))
    if method!='plugin_uncertified':u=max(0.,u-1e-12)
    worst=0. if lo>hi else independent_coefficients(lo)[0]*u
    return {'u':u,'p_point':point,'p_clipped':estimate,'radius':radius,
            'p_interval':[lo,hi],'ci_empty':bool(lo>hi),
            'worst_improvement_on_ci':worst,
            'ci_safety_constraint_satisfied':bool(worst>=-eta-1e-12),
            'inference_uses_true_p_or_q':False}


def main():
    run=HERE/'run_01'
    assert read(run/'status.json')['status']=='completed'
    result=read(run/'results.json');cfg=read(HERE/'protocol_eta_learning.json')
    assert result['status']=='completed' and result['protocol']==cfg
    hash_checks={name:sha(HERE/name)==h for name,h in result['source_sha256'].items()}
    assert all(hash_checks.values())
    manifest=read(run/'artifact_manifest.json')['sha256']
    manifest_checks={name:sha(run/name)==h for name,h in manifest.items()}
    assert all(manifest_checks.values())
    provenance=read(run/'provenance.json')
    assert provenance['source_sha256_before_first_draw']==result['source_sha256']
    checkpoints=cfg['checkpoints'];maxn=checkpoints[-1]
    assert all(n%8==0 for n in checkpoints)
    assert len(checkpoints)*cfg['alpha_per_checkpoint']<=.05+1e-15
    cases={case['id']:(i,case) for i,case in enumerate(cfg['cases'])}
    byrun=defaultdict(list);bygroup=defaultdict(list)
    for row in result['rows']:byrun[row['case'],row['seed']].append(row)
    ledger_bykey={(x['case'],x['seed']):x for x in result['ledgers']}
    assert len(byrun)==len(cases)*cfg['seeds']==576
    replayed=0;raw_bytes=0;method_outputs=0;unsafe=[];noncoverage=[]
    certified_methods=[x for x in cfg['methods'] if x!='plugin_uncertified']
    for (cid,seed),rr in byrun.items():
        caseid,case=cases[cid];eta=case['eta_bounded'];p=case['p_simulator_and_evaluation']
        rr=sorted(rr,key=lambda r:r['n']);same([r['n'] for r in rr],checkpoints,0)
        ledger=ledger_bykey[cid,seed]
        raw=run/ledger['observed_data_path'];payload=raw.read_bytes()
        same(len(payload),maxn//8,0);same(ledger['packed_bytes'],len(payload),0)
        same(sha(raw),ledger['packed_raw_sha256'])
        bits=np.unpackbits(np.frombuffer(payload,dtype=np.uint8),bitorder='little')
        same(len(bits),maxn,0)
        rng=np.random.default_rng(np.random.SeedSequence([seed,caseid]))
        generated=rng.random(maxn)<p
        assert np.array_equal(bits,generated)
        assert np.packbits(generated,bitorder='little').tobytes()==payload
        replayed+=maxn;raw_bytes+=len(payload)
        true_a,true_b=independent_coefficients(p)
        oracle_u,oracle_regret=independent_optimum(p,eta)
        if case['kind']=='active_cap_half':same(oracle_u,.5)
        for row in rr:
            n=row['n'];successes=int(bits[:n].sum())
            same(row['root_successor_counts'],[n-successes,successes],0)
            same(row['case_index'],caseid,0);same(row['eta_bounded'],eta)
            same(row['point'],successes/n)
            rad=np.sqrt(np.log(2/cfg['alpha_per_checkpoint'])/(2*n))
            same(row['radius'],rad)
            covered=max(.4,successes/n-rad)<=p<=min(.6,successes/n+rad)
            same(row['interval_covers_true_p_evaluation_only'],bool(covered))
            if not covered:noncoverage.append({'case':cid,'seed':seed,'n':n})
            assert [m['method'] for m in row['methods']]==cfg['methods']
            for output in row['methods']:
                method=output['method'];expected=independent_choice(method,successes,n,eta,cfg['alpha_per_checkpoint'])
                for field,value in expected.items():same(output[field],value)
                u=expected['u'];improvement=true_a*u;value=independent_regret(p,u)
                excess=value-oracle_regret
                safe=bool(improvement>=-eta-cfg['evaluation_tolerance'])
                performance=bool(excess<=cfg['epsilon_perf_bounded']+cfg['evaluation_tolerance'])
                fields={'true_worst_improvement_evaluation_only':improvement,
                        'true_robust_regret_evaluation_only':value,
                        'true_eta_safe_optimum_evaluation_only':oracle_regret,
                        'true_optimal_u_evaluation_only':oracle_u,
                        'regret_excess_evaluation_only':excess,
                        'eta_safety_satisfied_evaluation_only':safe,
                        'epsilon_performance_satisfied_evaluation_only':performance,
                        'joint_success_evaluation_only':safe and performance}
                for field,value in fields.items():same(output[field],value)
                if method in certified_methods:
                    assert output['ci_safety_constraint_satisfied']
                    if covered:assert safe,(cid,seed,n,method)
                if not safe:unsafe.append({'case':cid,'seed':seed,'n':n,'method':method,'improvement':improvement,'eta':eta,'interval_covered':bool(covered)})
                bygroup[cid,n,method].append(output);method_outputs+=1
        same(ledger['actual_generated_root_transitions'],maxn,0)
        same(ledger['logical_charges_for_six_shared_methods'],maxn*len(cfg['methods']),0)
    assert len(result['rows'])==4032 and method_outputs==24192
    final=[]
    for group in result['groups']:
        selected=bygroup[group['case'],group['n'],group['method']]
        expected={'seeds':len(selected),
            'safe_count':sum(m['eta_safety_satisfied_evaluation_only'] for m in selected),
            'performance_count':sum(m['epsilon_performance_satisfied_evaluation_only'] for m in selected),
            'joint_success_count':sum(m['joint_success_evaluation_only'] for m in selected),
            'ci_constraint_failure_count':sum(not m['ci_safety_constraint_satisfied'] for m in selected),
            'mean_u':np.mean([m['u'] for m in selected]),
            'mean_regret_excess':np.mean([m['regret_excess_evaluation_only'] for m in selected]),
            'max_safety_loss':max(-m['true_worst_improvement_evaluation_only'] for m in selected)}
        for field,value in expected.items():same(group[field],value)
        if group['n']==maxn:final.append(group)
    same(result['actual_generated_root_transitions'],replayed,0)
    same(result['logical_shared_method_charges'],replayed*len(cfg['methods']),0)
    runwise_coverage=0;runwise_safety={method:0 for method in cfg['methods']}
    for metric in result['runwise']:
        rr=byrun[metric['case'],metric['seed']]
        covered=all(r['interval_covers_true_p_evaluation_only'] for r in rr)
        same(metric['all_planned_intervals_cover'],covered)
        runwise_coverage+=covered
        for method in cfg['methods']:
            safe=all(next(m for m in r['methods'] if m['method']==method)['eta_safety_satisfied_evaluation_only'] for r in rr)
            same(metric['all_checkpoints_safe_by_method'][method],safe)
            runwise_safety[method]+=safe
    certified_unsafe=[r for r in unsafe if r['method'] in certified_methods]
    interval_unsafe=[r for r in certified_unsafe if r['method']=='ci_minimax']
    assert interval_unsafe==[{'case':'active_cap_half_eta0.001','seed':27413028,'n':1024,'method':'ci_minimax','improvement':interval_unsafe[0]['improvement'],'eta':.001,'interval_covered':False}]
    assert len([r for r in certified_unsafe if r['method']=='ci_safe_point_objective'])==1
    assert all(r['method'] in ['ci_minimax','ci_safe_point_objective'] for r in certified_unsafe)
    same(runwise_coverage,571,0)
    paired_difference=[]
    for row in result['rows']:
        outputs={m['method']:m for m in row['methods']}
        difference=abs(outputs['ci_minimax']['u']-outputs['ci_safe_point_objective']['u'])
        if difference>1e-12:paired_difference.append({'case':row['case'],'seed':row['seed'],'n':row['n'],'u_difference':difference})
    report={'status':'passed','checks':checks,'maximum_numeric_error':maximum_error,
        'learner_or_runner_source_imported':False,'source_hashes_match':hash_checks,
        'run_manifest_entries_checked':len(manifest_checks),'all_run_manifest_hashes_match':True,
        'raw_streams_checked':len(byrun),'raw_packed_bytes_checked':raw_bytes,
        'raw_successor_bits_and_rng_replayed':replayed,'checkpoint_rows_recomputed':len(result['rows']),
        'method_outputs_recomputed':method_outputs,'additional_research_environment_queries':0,
        'rng_replay_is_audit_not_new_experiment':True,'actual_unique_research_root_observations':replayed,
        'logical_shared_method_charges':replayed*len(cfg['methods']),
        'runwise_observed_planned_CI_coverage':runwise_coverage,'total_case_seed_runs':len(byrun),
        'runwise_all_checkpoint_safety_by_method':runwise_safety,
        'noncoverage_checkpoints':noncoverage,'certified_method_actual_unsafe_checkpoints':certified_unsafe,
        'all_certified_method_actual_violations_occur_outside_CI_event':all(not x['interval_covered'] for x in certified_unsafe),
        'CI_method_paired_policy_differing_checkpoints':len(paired_difference),
        'CI_method_maximum_paired_policy_difference':max((r['u_difference'] for r in paired_difference),default=0),
        'final_groups':final,'limitations':['All 576 runs generated the complete budget; first successful checkpoint is not observed early-stopping cost.','This is scalar policy learning with known MDP structure and one unknown Bernoulli transition, not full neural RL training.','CI coverage and safety are 95% across seven planned checkpoints per case-seed, not a joint 95% event for all 576 runs.','One actual safety violation by each CI method is preserved; final-budget safety 0 violations must not be described as 0 across all checkpoints.','Plugin performance can look better while unsafe; report joint safety-performance and retain all unsafe outputs.','The strong CI-safe point baseline matches CI minimax in active-cap cases; no general algorithm superiority follows.','Protocol freezing is supported by runner ordering and stored provenance but not an independently signed timestamp.','Numerical constraints use float64 guards and explicit evaluation tolerance, not directed-rounding proof code.'],
        'sources':{'run_01/results.json':sha(run/'results.json'),'audit_policy_run.py':sha(__file__)}}
    target=HERE/'audit_results.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['final_groups','noncoverage_checkpoints']},indent=2))

if __name__=='__main__':main()

