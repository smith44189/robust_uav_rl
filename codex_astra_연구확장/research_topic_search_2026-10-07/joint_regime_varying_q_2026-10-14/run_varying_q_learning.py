"""Fresh one-row observations and actual continuous-model certificate stopping."""
from pathlib import Path
import concurrent.futures
import gzip
import hashlib,json,time,os
import numpy as np
import varying_q_core as c
from finite_learning_core import true_comparator

HERE=Path(__file__).resolve().parent;OUT=HERE/'run_01'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def reference_job(t):return str(t),true_comparator(c.context(t),c.ELL,c.HIGH,.003,129)


def score(ctx,pi,ref,public):
    mu=c.occupancy(ctx['P'],pi,c.RHO,c.GAMMA)
    worst,r=c.minimum_utility(ctx,mu,c.ELL,c.HIGH)
    f=c.utilities(ctx,mu,np.array(ref['grid']))[0]
    lo=float(max(np.array(ref['V_lower'])-f))-ref['optimum_upper']
    hi=float(max(np.array(ref['V_upper'])-f))+ref['angle_grid_continuum_allowance']-ref['optimum_lower']
    safe=bool(worst>=-public['eta']-2e-8)
    return {'actual_occupancy':mu.tolist(),'actual_worst_utility':worst,'minimum_r':r,
            'actual_safe':safe,'regret_excess_lower':lo,'regret_excess_upper':hi,
            'population_joint_sufficient_success':bool(safe and hi<=public['performance_epsilon']),
            'definite_performance_failure':bool(lo>public['performance_epsilon']),
            'population_optima_are_enclosures':True}


def job(payload):
    cfg,t,index,seed,ref=payload;public=cfg['learner'];begin=time.perf_counter()
    rng=np.random.default_rng(np.random.SeedSequence([seed,index,0]));observed=np.empty(0,dtype=np.uint8)
    old=0;checkpoints=[];rows=[];ctx=c.context(t)
    for m in cfg['row_budgets']:
        extra=(rng.random(m-old)<.2+t).astype(np.uint8);observed=np.concatenate([observed,extra])
        n=int(observed.sum());counts=[m-n,n]
        methods,info=c.infer(counts,public)
        selected=info['bank'][info['selected_index']]
        # Neither true model nor population comparator participates in stopping.
        stop=bool(selected['certificate']['joint_certified'])
        lo,hi=info['confidence']['interval'];covered=bool(lo<=t<=hi)
        names={'reference':'reference','nominal_max_ray':'max_ray','nominal_half':'budget_0.5',
               'nominal_full':'budget_1','scenario_robust':'scenario_robust','certified_selection':selected['name']}
        for method in cfg['methods']:
            item=next(x for x in info['bank'] if x['name']==names[method]);cert=item['certificate']
            rows.append({'t_evaluation_only':t,'case_index':index,'seed':seed,'row_budget':m,'method':method,
                         'policy':methods[method].tolist(),'selected_candidate':item['name'],
                         'finite_safety_certified':cert['safety_certified'],
                         'finite_joint_certified':cert['joint_certified'],
                         'certificate_safety_lower':cert['safety_lower'],
                         'certificate_regret_excess_upper':cert['regret_excess_upper'],
                         'observed_model_confidence_covered':covered,**score(ctx,methods[method],ref,public)})
        for item in info['bank']:item['evaluation_only_score']=score(ctx,np.array(item['policy']),ref,public)
        checkpoints.append({'row_budget':m,'observed_counts':counts,'info':info,
                            'joint_certificate_stop':stop,'evaluation_only_confidence_covered':covered})
        old=m
        if stop:break
    np.savez_compressed(OUT/'observations'/f'case_{index}_seed_{seed}.npz',
                        packed_bits=np.packbits(observed,bitorder='little'),valid_bits=np.array(old))
    result={'rows':rows,'checkpoints':checkpoints,'actual_generated_transitions':old,
            'final_row_budget':old,'stopped_from_joint_certificate':stop,'case_index':index,
            't':t,'seed':seed,'elapsed_seconds':time.perf_counter()-begin}
    with gzip.open(OUT/'cases'/f'case_{index}_seed_{seed}.json.gz','wt',encoding='utf-8') as stream:
        json.dump(result,stream,separators=(',',':'),allow_nan=False)
    return {k:v for k,v in result.items() if k!='checkpoints'}


def main():
    cfg=read(HERE/'protocol_varying_q_learning.json')
    names=['varying_q_core.py','interval_utilities.py','protocol_varying_q_learning.json',
           'run_varying_q_learning.py','model_confidence_varying_q.md','population_preflight.py',
           '../geometry_certification_2026-10-14/structured_certificate.py',
           '../eta_policy_learning_2026-10-13/orientation_policy_core.py',
           '../nearcritical_validation_2026-10-14/finite_learning_core.py',
           '../nearcritical_validation_2026-10-14/numerical_certificate.py']
    hashes={p:sha(HERE/p) for p in names}
    OUT.mkdir(exist_ok=False);(OUT/'cases').mkdir();(OUT/'observations').mkdir()
    write(OUT/'provenance.json',{'date':cfg['date'],'source_sha256_before_first_draw':hashes,
                              'population_preflight_sha256':sha(HERE/'population_preflight.json'),
                              'actual_q_not_given_to_inference':True,'known_rows_not_charged_as_sampled':True})
    begin=time.perf_counter();results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8,os.cpu_count() or 4)) as pool:
        refs=dict(pool.map(reference_job,cfg['private_parameters_sampling_evaluation_only']))
        write(OUT/'population_comparator_enclosures.json',refs)
        jobs=[pool.submit(job,(cfg,t,i,cfg['seed_base']+s,refs[str(t)]))
              for i,t in enumerate(cfg['private_parameters_sampling_evaluation_only']) for s in range(cfg['seeds'])]
        for f in concurrent.futures.as_completed(jobs):
            results.append(f.result())
            status={'status':'running','completed':len(results),'total':len(jobs),'seconds':time.perf_counter()-begin}
            write(OUT/'status.json',status);print(json.dumps(status),flush=True)
    assert all(sha(HERE/p)==h for p,h in hashes.items())
    rows=sorted([r for x in results for r in x['rows']],key=lambda r:(r['case_index'],r['seed'],r['row_budget'],r['method']))
    stops=sorted([{k:v for k,v in x.items() if k!='rows'} for x in results],key=lambda x:(x['case_index'],x['seed']))
    budgets={(x['case_index'],x['seed']):x['final_row_budget'] for x in stops}
    finalrows=[r for r in rows if r['row_budget']==budgets[r['case_index'],r['seed']]]
    groups=[]
    for method in cfg['methods']:
        rr=[r for r in finalrows if r['method']==method]
        groups.append({'method':method,'runs':len(rr),'actual_safe':sum(r['actual_safe'] for r in rr),
                       'finite_joint_certified':sum(r['finite_joint_certified'] for r in rr),
                       'population_joint_sufficient_success':sum(r['population_joint_sufficient_success'] for r in rr),
                       'definite_performance_failure':sum(r['definite_performance_failure'] for r in rr)})
    result={'date':cfg['date'],'status':'completed','protocol':cfg,'rows':rows,'final_rows':finalrows,
            'stops':stops,'final_groups':groups,'source_sha256':hashes,'source_hashes_unchanged':True,
            'actual_unique_transitions':sum(x['actual_generated_transitions'] for x in results),
            'full_maximum_budget_counterfactual_transitions':max(cfg['row_budgets'])*len(results),
            'seconds':time.perf_counter()-begin,'true_q_evaluation_only':{str(t):c.context(t)['q'].tolist() for t in cfg['private_parameters_sampling_evaluation_only']},
            'additional_population_queries':0,'q_is_not_fixed':True,'neural_or_GPU_training':False,
            'scenario_baseline_not_exact_global_oracle':True,'not_joint95percent_over_all_runs':True}
    write(OUT/'results.json',result);write(OUT/'status.json',{'status':'completed','completed':len(results),'total':len(jobs)})
    write(OUT/'artifact_manifest.json',{'sha256':{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}})
    print(json.dumps({'status':'completed','groups':groups,'queries':result['actual_unique_transitions'],'seconds':result['seconds']},indent=2),flush=True)


if __name__=='__main__':main()
