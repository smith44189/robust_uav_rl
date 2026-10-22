"""Frozen fresh two-row sampling, with distinct first certificate times."""
from pathlib import Path
import concurrent.futures
import gzip
import hashlib
import json
import os
import time
import numpy as np
import multidim_core as c
from finite_learning_core import true_comparator

HERE=Path(__file__).resolve().parent
OUT=HERE/'run_01'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
def key(t):return ','.join(f'{x:g}' for x in t)


def reference_job(t):return key(t),true_comparator(c.context(t),c.ELL,c.HIGH,.003,129)


def score(ctx,pi,ref,cfg):
    mu=c.occupancy(ctx['P'],pi,c.RHO,c.GAMMA)
    worst,r=c.minimum_utility(ctx,mu,c.ELL,c.HIGH)
    f=c.utilities(ctx,mu,np.array(ref['grid']))[0]
    lower=float(max(np.array(ref['V_lower'])-f))-ref['optimum_upper']
    upper=float(max(np.array(ref['V_upper'])-f))+ref['angle_grid_continuum_allowance']-ref['optimum_lower']
    safe=bool(worst>=-cfg['eta']-2e-8)
    return {'actual_occupancy':mu.tolist(),'actual_worst_utility':worst,'minimum_r':r,
            'actual_safe':safe,'regret_excess_lower':lower,'regret_excess_upper':upper,
            'population_joint_sufficient_success':bool(safe and upper<=cfg['performance_epsilon']),
            'definite_performance_failure':bool(lower>cfg['performance_epsilon']),
            'population_optima_are_enclosures':True}


def job(payload):
    cfg,t,index,seed,ref=payload;public=cfg['learner'];started=time.perf_counter()
    rngs=[np.random.default_rng(np.random.SeedSequence([seed,index,row])) for row in range(2)]
    observed=[np.empty(0,dtype=np.uint8) for _ in range(2)]
    checkpoints=[];rows=[];first_stops={};old=0;ctx=c.context(t)
    for m in cfg['per_unknown_row_budgets']:
        for row,(base,parameter) in enumerate(zip([.2,.8],t)):
            extra=(rngs[row].random(m-old)<base+parameter).astype(np.uint8)
            observed[row]=np.concatenate([observed[row],extra])
        counts=[]
        for data in observed:
            n=int(data.sum());counts.append([m-n,n])
        methods,info=c.infer(counts,public)
        selected=info['bank'][info['selected_index']]
        covered=bool(all(lo<=actual<=hi for actual,(lo,hi) in zip(t,info['confidence']['box'])))
        names={'reference':'reference','nominal_max_ray':'max_ray','nominal_half':'budget_0.5',
               'nominal_full':'budget_1','scenario_robust':'scenario_robust','certified_selection':selected['name']}
        current={}
        for method in cfg['methods']:
            item=next(item for item in info['bank'] if item['name']==names[method]);certificate=item['certificate']
            record={'parameters_evaluation_only':t,'case_index':index,'seed':seed,'per_row_budget':m,
                    'total_row_observation_cost':2*m,'method':method,'policy':methods[method].tolist(),
                    'selected_candidate':item['name'],'finite_safety_certified':certificate['safety_certified'],
                    'finite_joint_certified':certificate['joint_certified'],
                    'certificate_safety_lower':certificate['safety_lower'],
                    'certificate_regret_excess_upper':certificate['regret_excess_upper'],
                    'observed_model_confidence_covered':covered,**score(ctx,methods[method],ref,public)}
            rows.append(record);current[method]=record
        for method in ['scenario_robust','certified_selection']:
            if method not in first_stops and current[method]['finite_joint_certified']:
                first_stops[method]={'certified':True,'censored':False,'output':current[method]}
        checkpoints.append({'per_row_budget':m,'observed_counts':counts,'info':info,
                            'first_stopped_methods':sorted(first_stops),
                            'evaluation_only_joint_confidence_covered':covered})
        old=m
        if len(first_stops)==2:break
    for method in ['scenario_robust','certified_selection']:
        if method not in first_stops:
            first_stops[method]={'certified':False,'censored':True,'output':current[method]}
    assert first_stops['certified_selection']['output']['per_row_budget']<=first_stops['scenario_robust']['output']['per_row_budget']
    np.savez_compressed(OUT/'observations'/f'case_{index}_seed_{seed}.npz',
                        packed_bits=np.stack([np.packbits(data,bitorder='little') for data in observed]),valid_bits_per_row=np.array(old))
    result={'rows':rows,'checkpoints':checkpoints,'first_stops':first_stops,
            'actual_generated_row_observations':2*old,'generated_observations_per_row':old,
            'case_index':index,'parameters':t,'seed':seed,'seconds':time.perf_counter()-started}
    with gzip.open(OUT/'cases'/f'case_{index}_seed_{seed}.json.gz','wt',encoding='utf-8') as stream:
        json.dump(result,stream,separators=(',',':'),allow_nan=False)
    return {k:v for k,v in result.items() if k!='checkpoints'}


def main():
    cfg=read(HERE/'protocol_multidim_learning.json')
    assert cfg['status']=='frozen_before_first_fresh_draw'
    names=['multidim_core.py','multidim_interval.py','protocol_multidim_learning.json',
           'run_multidim_learning.py','multidim_certificate.md','population_preflight.py',
           '../geometry_certification_2026-10-14/structured_certificate.py',
           '../eta_policy_learning_2026-10-13/orientation_policy_core.py',
           '../nearcritical_validation_2026-10-14/finite_learning_core.py',
           '../nearcritical_validation_2026-10-14/numerical_certificate.py']
    hashes={name:sha(HERE/name) for name in names}
    OUT.mkdir(exist_ok=False);(OUT/'cases').mkdir();(OUT/'observations').mkdir()
    write(OUT/'provenance.json',{'date':cfg['date'],'source_sha256_before_first_draw':hashes,
                              'population_preflight_sha256':sha(HERE/'population_preflight.json'),
                              'sampling_seed_mechanism':'SeedSequence([seed,case_index,row_index]); independent row RNGs',
                              'separate_first_stops_on_common_streams':True,
                              'actual_truth_not_passed_to_inference':True})
    started=time.perf_counter();results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8,os.cpu_count() or 4)) as pool:
        refs=dict(pool.map(reference_job,cfg['private_parameters_sampling_evaluation_only']))
        write(OUT/'population_comparator_enclosures.json',refs)
        jobs=[pool.submit(job,(cfg,t,i,cfg['seed_base']+s,refs[key(t)]))
              for i,t in enumerate(cfg['private_parameters_sampling_evaluation_only']) for s in range(cfg['seeds'])]
        for future in concurrent.futures.as_completed(jobs):
            results.append(future.result())
            status={'status':'running','completed':len(results),'total':len(jobs),'seconds':time.perf_counter()-started}
            write(OUT/'status.json',status);print(json.dumps(status),flush=True)
    assert all(sha(HERE/name)==expected for name,expected in hashes.items())
    results.sort(key=lambda item:(item['case_index'],item['seed']))
    rows=sorted([row for result in results for row in result['rows']],key=lambda row:(row['case_index'],row['seed'],row['per_row_budget'],row['method']))
    stops=[{k:v for k,v in result.items() if k!='rows'} for result in results]
    final_budgets={(item['case_index'],item['seed']):item['generated_observations_per_row'] for item in stops}
    final=[row for row in rows if row['per_row_budget']==final_budgets[row['case_index'],row['seed']]]
    groups=[]
    for method in cfg['methods']:
        rr=[row for row in final if row['method']==method]
        groups.append({'method':method,'runs':len(rr),'actual_safe':sum(row['actual_safe'] for row in rr),
                       'finite_joint_certified':sum(row['finite_joint_certified'] for row in rr),
                       'population_joint_sufficient_success':sum(row['population_joint_sufficient_success'] for row in rr),
                       'definite_performance_failure':sum(row['definite_performance_failure'] for row in rr)})
    own_stops={}
    for method in ['scenario_robust','certified_selection']:
        records=[result['first_stops'][method] for result in results]
        own_stops[method]={'certified':sum(record['certified'] for record in records),
                           'censored':sum(record['censored'] for record in records),
                           'charged_total_row_observations':sum(record['output']['total_row_observation_cost'] for record in records),
                           'population_joint_sufficient_success':sum(record['output']['population_joint_sufficient_success'] for record in records)}
    result={'date':cfg['date'],'status':'completed','protocol':cfg,'rows':rows,'final_rows_common_physical_prefix':final,
            'stops':stops,'groups_common_physical_prefix':groups,'method_own_first_stops':own_stops,
            'actual_unique_row_observations':sum(item['actual_generated_row_observations'] for item in results),
            'source_sha256':hashes,'source_hashes_unchanged':True,'seconds':time.perf_counter()-started,
            'true_q_evaluation_only':{key(t):c.context(t)['q'].tolist() for t in cfg['private_parameters_sampling_evaluation_only']},
            'selection_includes_scenario_baseline_so_earlier_certificate_is_structural':True,
            'additional_population_queries':0,'not_joint95percent_over_all_runs':True,
            'no_neural_GPU_UAV_training':True}
    write(OUT/'results.json',result);write(OUT/'status.json',{'status':'completed','completed':len(results),'total':len(jobs)})
    write(OUT/'artifact_manifest.json',{'sha256':{path.relative_to(OUT).as_posix():sha(path) for path in OUT.rglob('*') if path.is_file()}})
    print(json.dumps({'groups':groups,'own_stops':own_stops,'actual_observations':result['actual_unique_row_observations'],'seconds':result['seconds']},indent=2),flush=True)


if __name__=='__main__':main()
