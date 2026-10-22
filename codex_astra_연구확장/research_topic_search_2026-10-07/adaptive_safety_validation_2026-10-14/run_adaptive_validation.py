"""Fresh fixed-budget train/validation comparison; preserve all raw queries."""
from __future__ import annotations
import concurrent.futures
from pathlib import Path
import hashlib,json,time
import numpy as np
from adaptive_core import infer,geometry,occupancy,utilities,minimum_utility

HERE=Path(__file__).resolve().parent;OUT=HERE/'run_01'
PRIOR=HERE.parent/'nearcritical_validation_2026-10-14'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def evaluate(ctx,pi,ref,cfg):
    mu=occupancy(ctx['P'],pi,ctx['rho'],ctx['gamma'])
    utility,rmin=minimum_utility(ctx,mu,cfg['ell'],cfg['high'])
    f=utilities(ctx,mu,np.asarray(ref['grid']))[0]
    regret_lower=float(max(np.asarray(ref['V_lower'])-f))
    regret_upper=float(max(np.asarray(ref['V_upper'])-f))+ref['angle_grid_continuum_allowance']
    gap_lower=regret_lower-ref['optimum_upper'];gap_upper=regret_upper-ref['optimum_lower']
    safe=bool(utility>=-cfg['eta']-2e-8);performance=bool(gap_upper<=cfg['performance_epsilon'])
    return {'actual_occupancy':mu.tolist(),'actual_full_interval_worst_utility':utility,
            'minimum_correlation':rmin,'full_regret_lower':regret_lower,'full_regret_upper':regret_upper,
            'regret_excess_lower':gap_lower,'regret_excess_upper':gap_upper,
            'actual_safe':safe,'sufficient_performance':performance,'joint_sufficient_success':safe and performance,
            'definite_performance_failure':bool(gap_lower>cfg['performance_epsilon']),
            'exact_optimum_gap_claimed':False}


def job(payload):
    cfg,case,public,reference,index,seed=payload
    started=time.perf_counter();P=np.asarray(case['transition']);S,A,_=P.shape;n=S*A
    raw=np.empty((n,max(cfg['row_budgets'])),dtype=np.uint8)
    for row,transition in enumerate(P.reshape(n,S)):
        rng=np.random.default_rng(np.random.SeedSequence([seed,index,row]))
        draw=rng.random(raw.shape[1]);raw[row]=(draw[:,None]>np.cumsum(transition)[None,:]).sum(1)
    np.savez_compressed(OUT/'observations'/f'case_{index}_seed_{seed}.npz',next_states=raw)
    ctx=geometry(P,np.asarray(public['raw_proxy']),np.asarray(public['reference_policy']),np.asarray(public['initial_distribution']),cfg['gamma'])
    rows=[];checkpoints=[]
    for m in cfg['row_budgets']:
        half=m//2
        train=np.asarray([np.bincount(x[:half],minlength=S) for x in raw])
        validation=np.asarray([np.bincount(x[half:m],minlength=S) for x in raw])
        methods,info=infer(train,validation,public,cfg)
        for candidate in info['bank']:
            score=evaluate(ctx,np.asarray(candidate['policy']),reference,cfg)
            candidate['evaluation_only_true_score']=score
            lower=candidate['validation']['lower']
            candidate['evaluation_only_LCB_covered']=bool(lower is None or score['actual_full_interval_worst_utility']>=lower-2e-8)
        simultaneous=all(i['evaluation_only_LCB_covered'] for i in info['bank'])
        info['evaluation_only_all_candidate_LCB_covered']=simultaneous
        checkpoints.append({'row_budget':m,'training_counts':train.tolist(),'validation_counts':validation.tolist(),'info':info})
        for name in cfg['methods']:
            score=evaluate(ctx,methods[name],reference,cfg)
            row={'case':case['case'],'critical_defect_target':case['critical_defect_target'],'seed':seed,
                 'row_budget':m,'method':name,'policy':methods[name].tolist(),
                 'logical_total_query_charge':n*m if name!='reference' else 0,**score}
            if name.startswith('heldout_'):
                chosen=info['bank'][info['selected_indices'][name]]
                row['selected_candidate_name']=chosen['name'];row['selected_budget_fraction']=chosen['fraction']
                row['validation_statistics']=chosen['validation'];row['all_candidate_LCB_covered']=simultaneous
            rows.append(row)
    write(OUT/'cases'/f'case_{index}_seed_{seed}.json',{'rows':rows,'checkpoints':checkpoints,
          'actual_unique_transitions':raw.size,'elapsed_seconds':time.perf_counter()-started})
    return rows


def main():
    cfg=read(HERE/'protocol_adaptive_validation.json');fixtures=read(HERE/cfg['models_source'])
    references=read(HERE/cfg['evaluation_source']);contexts={c['name']:c for c in fixtures['contexts']}
    files=['adaptive_core.py','run_adaptive_validation.py','protocol_adaptive_validation.json',
           '../nearcritical_validation_2026-10-14/finite_learning_core.py',
           '../nearcritical_validation_2026-10-14/numerical_certificate.py',
           cfg['models_source'],cfg['evaluation_source']]
    hashes={p:sha(HERE/p) for p in files}
    OUT.mkdir(exist_ok=False);(OUT/'cases').mkdir();(OUT/'observations').mkdir()
    write(OUT/'provenance.json',{'date':'2026-10-14','source_sha256_before_first_draw':hashes,
                              'generic_delta_is_asymptotic':True,'all_true_evaluation_inputs_excluded_from_infer':True})
    begin=time.perf_counter();rows=[];completed=0;total=len(fixtures['cases'])*cfg['seeds']
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(job,(cfg,c,contexts[c['context']],references[c['case']],i,cfg['seed_base']+j))
                 for i,c in enumerate(fixtures['cases']) for j in range(cfg['seeds'])]
        for f in concurrent.futures.as_completed(futures):
            rows.extend(f.result());completed+=1
            if completed%16==0:
                status={'status':'running','completed':completed,'total':total,'seconds':time.perf_counter()-begin}
                write(OUT/'status.json',status);print(json.dumps(status),flush=True)
    assert all(sha(HERE/p)==h for p,h in hashes.items())
    rows.sort(key=lambda r:(r['case'],r['seed'],r['row_budget'],r['method']))
    groups=[]
    for regime in ['small_defect','large_positive_defect']:
        for m in cfg['row_budgets']:
            for method in cfg['methods']:
                rr=[r for r in rows if r['row_budget']==m and r['method']==method and
                    ((abs(r['critical_defect_target'])<.001)==(regime=='small_defect'))]
                groups.append({'regime':regime,'row_budget':m,'method':method,'checkpoints':len(rr),
                               'actual_safe':sum(r['actual_safe'] for r in rr),
                               'joint_sufficient_success':sum(r['joint_sufficient_success'] for r in rr),
                               'definite_performance_failure':sum(r['definite_performance_failure'] for r in rr),
                               'performance_unresolved':sum(not r['sufficient_performance'] and not r['definite_performance_failure'] for r in rr),
                               'median_regret_excess_upper':float(np.median([r['regret_excess_upper'] for r in rr]))})
    unique=sum(len(c['transition'])*len(c['transition'][0])*max(cfg['row_budgets'])*cfg['seeds'] for c in fixtures['cases'])
    result={'status':'completed','protocol':cfg,'groups':groups,'rows':rows,'source_sha256':hashes,
            'source_hashes_unchanged':True,'actual_unique_transitions':unique,
            'logical_prefix_method_charges':sum(r['logical_total_query_charge'] for r in rows),
            'every_run_generates_maximum_prefix':True,'population_evaluation_queries':0,'neural_training_updates':0,
            'asymptotic_CI_is_not_finite_sample_PAC':True,'wall_seconds':time.perf_counter()-begin}
    write(OUT/'results.json',result);write(OUT/'status.json',{'status':'completed','completed':completed,'total':total})
    write(OUT/'artifact_manifest.json',{'sha256':{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}})
    print(json.dumps({'status':'completed','policy_rows':len(rows),'actual_unique_transitions':unique,'seconds':result['wall_seconds']}),flush=True)

if __name__=='__main__':main()
