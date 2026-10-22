"""Frozen unknown-calibration screen with actual certificate-driven stopping."""
from pathlib import Path
import concurrent.futures
import gzip
import hashlib,json,time,os
import numpy as np
import calibration_core as c
from finite_learning_core import true_comparator,minimum_utility,utilities

HERE=Path(__file__).resolve().parent;OUT=HERE/'run_01'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def reference_job(pair):
    theta,phi=pair
    return f'{theta}:{phi}',true_comparator(c.context(theta,phi),c.ELL,c.HIGH,.003,129)


def score(ctx,pi,ref,cfg):
    mu=c.occupancy(ctx['P'],pi,ctx['rho'],ctx['gamma'])
    worst,r=minimum_utility(ctx,mu,c.ELL,c.HIGH)
    f=utilities(ctx,mu,np.array(ref['grid']))[0]
    lo=float(max(np.array(ref['V_lower'])-f))-ref['optimum_upper']
    hi=float(max(np.array(ref['V_upper'])-f))+ref['angle_grid_continuum_allowance']-ref['optimum_lower']
    safe=bool(worst>=-cfg['eta']-2e-8)
    return {'actual_occupancy':mu.tolist(),'actual_worst_utility':worst,'minimum_r':r,
            'actual_safe':safe,'regret_excess_lower':lo,'regret_excess_upper':hi,
            'population_joint_sufficient_success':bool(safe and hi<=cfg['performance_epsilon']),
            'definite_performance_failure':bool(lo>cfg['performance_epsilon']),
            'population_values_are_enclosures':True}


def job(payload):
    cfg,arm,theta,phi,index,seed,ref=payload;begin=time.perf_counter()
    public={**cfg['learner'],'phi_prior_halfwidth':arm['public_phi_prior_halfwidth']}
    oldcfg={'eta':public['eta'],'performance_epsilon':public['performance_epsilon'],
            'alpha_per_checkpoint':public['alpha_per_checkpoint'],'correlation_grid_points':129,
            'confidence_cells':8,'candidate_budget_fractions':[.25,.5,.75,.9,1,1.1,1.25]}
    P=c.model(theta,phi).reshape(4,2)
    rng=[np.random.default_rng(np.random.SeedSequence([seed,index,row])) for row in range(4)]
    observations=[np.empty(0,dtype=np.uint8) for _ in range(4)]
    previous=0;checkpoints=[];rows=[];ctx=c.context(theta,phi)
    for m in cfg['row_budgets']:
        for row in range(4):
            extra=(rng[row].random(m-previous)<P[row,1]).astype(np.uint8)
            observations[row]=np.concatenate([observations[row],extra])
        n=np.array([int(x.sum()) for x in observations]);counts=np.c_[m-n,n]
        methods,info=c.infer(counts,public)
        selected=info['bank'][info['selected_index']]
        # Stop is fixed from data/model-set certificates before evaluation.
        stop=bool(selected['certificate']['joint_certified'])
        oldmethods,oldinfo=c.old.infer(counts,oldcfg)
        methods['misspecified_half']=oldmethods['nominal_half']
        methods['misspecified_certified']=oldmethods['geometry_certified']
        ti,fi=info['confidence']['theta_interval'],info['confidence']['phi_interval']
        covered=bool(ti[0]<=theta<=ti[1] and fi[0]<=phi<=fi[1])
        names={'reference':'reference','joint_model_max_ray':'max_ray','joint_model_half':'budget_0.5',
               'joint_model_full':'budget_1','joint_model_certified':selected['name']}
        for method in cfg['methods']:
            if method.startswith('misspecified'):
                item=next(x for x in oldinfo['bank'] if x['name']=='budget_0.5') if method=='misspecified_half' else oldinfo['bank'][oldinfo['selected_index']]
                claim=item['certificate'];cert_valid=bool(phi==0.)
            else:
                item=next(x for x in info['bank'] if x['name']==names[method]);claim=item['certificate'];cert_valid=True
            truth=score(ctx,methods[method],ref,public)
            rows.append({'arm':arm['name'],'theta_evaluation_only':theta,'phi_evaluation_only':phi,
                         'seed':seed,'case_index':index,'row_budget':m,'method':method,
                         'policy':methods[method].tolist(),'selected_candidate_name':item['name'],
                         'certificate_model_promise_correct':cert_valid,
                         'claimed_safety_certificate':claim['safety_certified'],
                         'claimed_joint_certificate':claim['joint_certified'],
                         'valid_finite_joint_certified':bool(cert_valid and claim['joint_certified']),
                         'certificate_safety_lower':claim['safety_lower'],
                         'certificate_regret_excess_upper':claim['regret_excess_upper'],
                         'model_rectangle_observed_covered':covered,**truth})
        for candidate in info['bank']:
            candidate['evaluation_only_score']=score(ctx,np.array(candidate['policy']),ref,public)
        oldinfo['negative_control_promise_valid_evaluation_only']=bool(phi==0.)
        checkpoints.append({'row_budget':m,'observed_counts':counts.tolist(),'info':info,
                            'misspecified_info':oldinfo,'joint_certificate_stop':stop,
                            'evaluation_only_rectangle_covered':covered})
        previous=m
        if stop:break
    packed=np.stack([np.packbits(x,bitorder='little') for x in observations])
    np.savez_compressed(OUT/'observations'/f'case_{index}_seed_{seed}.npz',packed_bits=packed,valid_bits_per_row=np.array(previous))
    result={'rows':rows,'checkpoints':checkpoints,'actual_generated_transitions':4*previous,
            'final_row_budget':previous,'stopped_from_valid_joint_certificate':stop,
            'arm':arm['name'],'theta':theta,'phi':phi,'seed':seed,'case_index':index,
            'elapsed_seconds':time.perf_counter()-begin}
    with gzip.open(OUT/'cases'/f'case_{index}_seed_{seed}.json.gz','wt',encoding='utf-8') as stream:
        json.dump(result,stream,separators=(',',':'),allow_nan=False)
    return {k:v for k,v in result.items() if k!='checkpoints'}


def main():
    cfg=read(HERE/'protocol_calibration_learning.json')
    names=['calibration_core.py','calibration_interval_helpers.py','protocol_calibration_learning.json',
           'run_calibration_learning.py','model_rectangle_certificate.md','population_preflight.py',
           '../geometry_certification_2026-10-14/structured_certificate.py',
           '../geometry_certification_2026-10-14/geometry_validation_helpers.py',
           '../eta_policy_learning_2026-10-13/orientation_policy_core.py',
           '../nearcritical_validation_2026-10-14/finite_learning_core.py',
           '../nearcritical_validation_2026-10-14/numerical_certificate.py']
    hashes={p:sha(HERE/p) for p in names}
    OUT.mkdir(exist_ok=False);(OUT/'cases').mkdir();(OUT/'observations').mkdir()
    write(OUT/'provenance.json',{'source_sha256_before_first_draw':hashes,'population_preflight_sha256':sha(HERE/'population_preflight.json'),
                              'public_input_excludes_private_sampling_parameters':True,'no_gaussian_intervals':True})
    pairs=sorted({(t,p) for a in cfg['arms'] for t in cfg['private_thetas_sampling_evaluation_only'] for p in a['private_phis_sampling_evaluation_only']})
    cases=[(a,t,p) for a in cfg['arms'] for t in cfg['private_thetas_sampling_evaluation_only'] for p in a['private_phis_sampling_evaluation_only']]
    results=[];begin=time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8,os.cpu_count() or 4)) as pool:
        refs=dict(pool.map(reference_job,pairs));write(OUT/'population_comparator_enclosures.json',refs)
        jobs=[pool.submit(job,(cfg,a,t,p,i,cfg['seed_base']+s,refs[f'{t}:{p}'])) for i,(a,t,p) in enumerate(cases) for s in range(cfg['seeds'])]
        for f in concurrent.futures.as_completed(jobs):
            results.append(f.result())
            status={'status':'running','completed':len(results),'total':len(jobs),'seconds':time.perf_counter()-begin}
            write(OUT/'status.json',status)
            print(json.dumps(status),flush=True)
    assert all(sha(HERE/p)==h for p,h in hashes.items())
    rows=sorted([r for x in results for r in x['rows']],key=lambda r:(r['case_index'],r['seed'],r['row_budget'],r['method']))
    stops=sorted([{k:v for k,v in x.items() if k!='rows'} for x in results],key=lambda x:(x['case_index'],x['seed']))
    budgets={(x['case_index'],x['seed']):x['final_row_budget'] for x in stops}
    finalrows=[r for r in rows if r['row_budget']==budgets[r['case_index'],r['seed']]]
    groups=[]
    for arm in cfg['arms']:
        for method in cfg['methods']:
            rr=[r for r in finalrows if r['arm']==arm['name'] and r['method']==method]
            groups.append({'arm':arm['name'],'method':method,'runs':len(rr),
                           'actual_safe':sum(r['actual_safe'] for r in rr),
                           'valid_finite_joint_certified':sum(r['valid_finite_joint_certified'] for r in rr),
                           'claimed_joint_certificates':sum(r['claimed_joint_certificate'] for r in rr),
                           'false_claim_safety_failures':sum(r['claimed_joint_certificate'] and not r['actual_safe'] for r in rr),
                           'population_joint_sufficient_success':sum(r['population_joint_sufficient_success'] for r in rr),
                           'definite_performance_failure':sum(r['definite_performance_failure'] for r in rr)})
    result={'status':'completed','protocol':cfg,'rows':rows,'final_rows':finalrows,'stops':stops,'final_groups':groups,
            'actual_unique_transitions':sum(x['actual_generated_transitions'] for x in results),
            'full_maximum_budget_counterfactual_transitions':4*max(cfg['row_budgets'])*len(results),
            'source_sha256':hashes,'source_hashes_unchanged':True,'seconds':time.perf_counter()-begin,
            'additional_queries_in_population_evaluation':0,'neural_or_GPU_training':False,
            'not_joint95percent_over_all_runs':True,'negative_control_claims_not_valid_certificates_outside_phi0':True}
    write(OUT/'results.json',result);write(OUT/'status.json',{'status':'completed','completed':len(results),'total':len(jobs)})
    write(OUT/'artifact_manifest.json',{'sha256':{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}})
    print(json.dumps({'status':'completed','groups':groups,'queries':result['actual_unique_transitions'],'seconds':result['seconds']},indent=2),flush=True)


if __name__=='__main__':main()
