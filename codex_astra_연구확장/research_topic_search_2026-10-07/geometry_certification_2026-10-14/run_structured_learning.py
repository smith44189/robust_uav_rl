"""Actual certificate-driven stopping with raw generative observations."""
from __future__ import annotations
import concurrent.futures
import gzip
import hashlib,json,time
from pathlib import Path
import numpy as np
from structured_certificate import infer,model,context,occupancy
from finite_learning_core import true_comparator,utilities,minimum_utility

HERE=Path(__file__).resolve().parent;OUT=HERE/'run_01'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def reference_job(theta):
    ctx=context(theta)
    return theta,true_comparator(ctx,1/np.sqrt(2),.9,.003,129)


def evaluate(ctx,pi,ref,eta,eps):
    mu=occupancy(ctx['P'],pi,ctx['rho'],ctx['gamma'])
    value,r=minimum_utility(ctx,mu,1/np.sqrt(2),.9)
    f=utilities(ctx,mu,np.array(ref['grid']))[0]
    lo=float(max(np.array(ref['V_lower'])-f));hi=float(max(np.array(ref['V_upper'])-f))+ref['angle_grid_continuum_allowance']
    gaplo=lo-ref['optimum_upper'];gaphi=hi-ref['optimum_lower']
    safe=bool(value>=-eta-2e-8);success=bool(safe and gaphi<=eps)
    return {'actual_occupancy':mu.tolist(),'actual_worst_utility':value,'minimum_r':r,
            'regret_excess_lower':gaplo,'regret_excess_upper':gaphi,'actual_safe':safe,
            'population_joint_sufficient_success':success,'definite_performance_failure':bool(gaplo>eps),
            'population_values_not_exact_optimal_gaps':True}


def job(payload):
    cfg,theta,index,seed,ref=payload;public=cfg['learner'];begin=time.perf_counter()
    P=model(theta).reshape(4,2);rng=[np.random.default_rng(np.random.SeedSequence([seed,index,row])) for row in range(4)]
    observed=[np.empty(0,dtype=np.uint8) for _ in range(4)];old=0;checkpoints=[];rows=[]
    for m in cfg['row_budgets']:
        for row in range(4):
            extra=(rng[row].random(m-old)<P[row,1]).astype(np.uint8)
            observed[row]=np.concatenate([observed[row],extra])
        counts=np.array([[m-int(x.sum()),int(x.sum())] for x in observed])
        methods,info=infer(counts,public)
        # Everything affecting stopping has been computed without theta/ref.
        selected=info['bank'][info['selected_index']]
        stop=bool(selected['certificate']['joint_certified'])
        covered=bool(info['confidence']['lower']<=theta<=info['confidence']['upper'])
        info['evaluation_only_true_theta_covered']=covered
        ctx=context(theta)
        for candidate in info['bank']:
            candidate['evaluation_only_score']=evaluate(ctx,np.array(candidate['policy']),ref,public['eta'],public['performance_epsilon'])
        checkpoints.append({'row_budget':m,'observed_counts':counts.tolist(),'info':info,'joint_certificate_stop':stop})
        names={'reference':'reference','nominal_max_ray':'max_ray','nominal_half':'budget_0.5','nominal_full':'budget_1',
               'geometry_certified':selected['name']}
        for method in cfg['methods']:
            item=next(x for x in info['bank'] if x['name']==names[method])
            rows.append({'true_theta_evaluation_only':theta,'seed':seed,'row_budget':m,'method':method,
                         'policy':methods[method].tolist(),'selected_candidate_name':item['name'],
                         'finite_safety_certified':item['certificate']['safety_certified'],
                         'finite_joint_certified':item['certificate']['joint_certified'],
                         'certificate_safety_lower':item['certificate']['safety_lower'],
                         'certificate_regret_excess_upper':item['certificate']['regret_excess_upper'],
                         'model_confidence_observed_covered':covered,
                         'logical_prefix_method_charge':4*m if method!='reference' else 0,
                         **item['evaluation_only_score']})
        old=m
        if stop:break
    packed=np.stack([np.packbits(x,bitorder='little') for x in observed])
    np.savez_compressed(OUT/'observations'/f'case_{index}_seed_{seed}.npz',packed_bits=packed,valid_bits_per_row=np.array(old))
    final={'rows':rows,'checkpoints':checkpoints,'actual_generated_transitions':4*old,
           'final_row_budget':old,'stopped_from_joint_certificate':stop,'elapsed_seconds':time.perf_counter()-begin}
    with gzip.open(OUT/'cases'/f'case_{index}_seed_{seed}.json.gz','wt',encoding='utf-8') as stream:
        json.dump(final,stream,separators=(',',':'),allow_nan=False)
    return {'rows':rows,'actual_generated_transitions':4*old,'final_row_budget':old,'stopped':stop,
            'theta':theta,'seed':seed,'elapsed_seconds':final['elapsed_seconds']}


def main():
    cfg=read(HERE/'protocol_structured_learning.json')
    names=['structured_certificate.py','geometry_validation_helpers.py','model_set_certificate.md',
           'run_structured_learning.py','protocol_structured_learning.json',
           '../eta_policy_learning_2026-10-13/orientation_policy_core.py',
           '../nearcritical_validation_2026-10-14/finite_learning_core.py',
           '../nearcritical_validation_2026-10-14/numerical_certificate.py']
    hashes={name:sha(HERE/name) for name in names}
    OUT.mkdir(exist_ok=False);(OUT/'cases').mkdir();(OUT/'observations').mkdir()
    write(OUT/'provenance.json',{'date':'2026-10-14','source_sha256_before_first_draw':hashes,
                              'stopping_uses_only_model_set_certificates':True,'no_gaussian_approximation':True})
    begin=time.perf_counter();completed=0;results=[];refs={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for theta,ref in pool.map(reference_job,cfg['true_thetas_sampling_evaluation_only']):refs[str(theta)]=ref
        write(OUT/'population_comparator_enclosures.json',refs)
        futures=[pool.submit(job,(cfg,theta,i,cfg['seed_base']+j,refs[str(theta)]))
                 for i,theta in enumerate(cfg['true_thetas_sampling_evaluation_only']) for j in range(cfg['seeds'])]
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result());completed+=1
            if completed%5==0:
                status={'status':'running','completed':completed,'total':len(futures),'seconds':time.perf_counter()-begin}
                write(OUT/'status.json',status);print(json.dumps(status),flush=True)
    assert all(sha(HERE/name)==h for name,h in hashes.items())
    rows=sorted([r for result in results for r in result['rows']],key=lambda r:(r['true_theta_evaluation_only'],r['seed'],r['row_budget'],r['method']))
    stops=sorted([{k:v for k,v in r.items() if k!='rows'} for r in results],key=lambda r:(r['theta'],r['seed']))
    finalrows=[r for r in rows if r['row_budget']==next(x['final_row_budget'] for x in stops if x['theta']==r['true_theta_evaluation_only'] and x['seed']==r['seed'])]
    groups=[]
    for method in cfg['methods']:
        rr=[r for r in finalrows if r['method']==method]
        groups.append({'method':method,'runs':len(rr),'actual_safe':sum(r['actual_safe'] for r in rr),
                       'finite_joint_certified':sum(r['finite_joint_certified'] for r in rr),
                       'population_joint_sufficient_success':sum(r['population_joint_sufficient_success'] for r in rr),
                       'definite_performance_failure':sum(r['definite_performance_failure'] for r in rr)})
    result={'status':'completed','protocol':cfg,'rows':rows,'final_rows':finalrows,'final_groups':groups,'stops':stops,
            'actual_unique_transitions':sum(r['actual_generated_transitions'] for r in results),
            'full_maximum_budget_counterfactual_transitions':4*max(cfg['row_budgets'])*len(results),
            'logical_prefix_method_charges':sum(r['logical_prefix_method_charge'] for r in rows),
            'source_sha256':hashes,'source_hashes_unchanged':True,'wall_seconds':time.perf_counter()-begin,
            'additional_queries_in_population_evaluation':0,'neural_or_GPU_training':False,
            'not_joint95percent_over_all40runs':True}
    write(OUT/'results.json',result);write(OUT/'status.json',{'status':'completed','completed':completed})
    write(OUT/'artifact_manifest.json',{'sha256':{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}})
    print(json.dumps({'status':'completed','groups':groups,'actual_queries':result['actual_unique_transitions'],
                      'stopping_counts':{str(m):sum(r['final_row_budget']==m for r in stops) for m in cfg['row_budgets']},
                      'seconds':result['wall_seconds']}),flush=True)

if __name__=='__main__':main()
