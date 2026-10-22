"""Frozen broad finite-MDP learning screen; raw categorical queries saved."""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import scipy
from finite_learning_core import geometry, occupancy, utilities, minimum_utility, true_comparator, learn

HERE = Path(__file__).resolve().parent
OUT = HERE/'run_01'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,data): Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def reference_job(payload):
    cfg, case, public = payload
    ctx = geometry(np.asarray(case['transition']),np.asarray(public['raw_proxy']),
                   np.asarray(public['reference_policy']),np.asarray(public['initial_distribution']),cfg['gamma'])
    result = true_comparator(ctx,cfg['ell'],cfg['high'],cfg['eta'],cfg['evaluation_grid_points'])
    result['case'] = case['case']
    return result


def job(payload):
    cfg,case,public,reference,case_index,seed = payload
    begin = time.perf_counter()
    P = np.asarray(case['transition']); S,A,_ = P.shape; n=S*A
    raw = np.empty((n,max(cfg['row_budgets'])),dtype=np.uint8)
    for row, transition in enumerate(P.reshape(n,S)):
        rng = np.random.default_rng(np.random.SeedSequence([seed,case_index,row]))
        draws = rng.random(raw.shape[1])
        raw[row] = (draws[:,None]>np.cumsum(transition)[None,:]).sum(1)
    np.savez_compressed(OUT/'observations'/f'case_{case_index}_seed_{seed}.npz',next_states=raw)
    # Ground truth is used here only by sampling and population evaluation.
    ctx = geometry(P,np.asarray(public['raw_proxy']),np.asarray(public['reference_policy']),
                   np.asarray(public['initial_distribution']),cfg['gamma'])
    rows, learner_inputs = [], []
    for m in cfg['row_budgets']:
        counts = np.asarray([np.bincount(x[:m],minlength=S) for x in raw])
        empirical = (counts/m).reshape(S,A,S)
        policies,diagnostics = learn(empirical,public,cfg)
        policies['reference'] = np.asarray(public['reference_policy'])
        policies['fixed_nominal_ray'] = np.asarray(public['nominal_ray_policy'])
        learner_inputs.append({'row_budget':m,'counts':counts.tolist(),'diagnostics':diagnostics})
        for method in cfg['methods']:
            pi = policies[method]
            mu = occupancy(P,pi,np.asarray(public['initial_distribution']),cfg['gamma'])
            utility,rminimum = minimum_utility(ctx,mu,cfg['ell'],cfg['high'])
            f = utilities(ctx,mu,np.asarray(reference['grid']))[0]
            regret_lower = float(max(np.asarray(reference['V_lower'])-f))
            regret_upper = float(max(np.asarray(reference['V_upper'])-f))+reference['angle_grid_continuum_allowance']
            gap_upper = regret_upper-reference['optimum_lower']
            gap_lower = regret_lower-reference['optimum_upper']
            actual_safe = bool(utility>=-cfg['eta']-2e-8)
            sufficient_performance = bool(gap_upper<=cfg['performance_epsilon'])
            rows.append({'case':case['case'],'critical_defect_target':case['critical_defect_target'],
                         'seed':seed,'row_budget':m,'method':method,'policy':pi.tolist(),
                         'actual_occupancy':mu.tolist(),'actual_full_interval_worst_utility':utility,
                         'minimum_utility_correlation':rminimum,'actual_high_utility':float(utilities(ctx,mu,[cfg['high']])[0][0]),
                         'actual_safe':actual_safe,'full_regret_lower':regret_lower,'full_regret_upper':regret_upper,
                         'regret_excess_lower':gap_lower,'regret_excess_upper':gap_upper,
                         'sufficient_performance':sufficient_performance,'joint_sufficient_success':actual_safe and sufficient_performance,
                         'proven_numerical_suboptimality':bool(gap_lower>cfg['performance_epsilon']),
                         'logical_transition_charge':int(n*m) if method.startswith('estimated_') else 0,
                         'exact_optimal_gap_claimed':False})
    write(OUT/'cases'/f'case_{case_index}_seed_{seed}.json',{'rows':rows,'learner_inputs':learner_inputs,
          'actual_unique_transitions':int(raw.size),'elapsed_seconds':time.perf_counter()-begin})
    return rows


def main():
    cfg = read(HERE/'protocol_generic_learning.json'); fixture=read(HERE/'generic_models.json')
    contexts = {c['name']:c for c in fixture['contexts']}
    sources = ['finite_learning_core.py','numerical_certificate.py','run_generic_learning.py',
               'protocol_generic_learning.json','generic_models.json']
    hashes = {name:sha(HERE/name) for name in sources}
    OUT.mkdir(exist_ok=False); (OUT/'cases').mkdir(); (OUT/'observations').mkdir()
    write(OUT/'provenance.json',{'source_sha256_before_first_draw':hashes,'client_date':'2026-10-14',
                               'numpy_version':np.__version__,'scipy_version':scipy.__version__})
    begin=time.perf_counter()
    references={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        ref_jobs=[pool.submit(reference_job,(cfg,case,contexts[case['context']])) for case in fixture['cases']]
        for f in concurrent.futures.as_completed(ref_jobs):
            ref=f.result();references[ref['case']]=ref
        write(OUT/'true_comparator_enclosures.json',references)
        print(json.dumps({'stage':'comparators_completed','cases':len(references),
                          'max_value_width':max(r['maximum_V_bracket_width'] for r in references.values()),
                          'max_optimum_width':max(r['optimum_upper']-r['optimum_lower'] for r in references.values())}),flush=True)
        total=len(fixture['cases'])*cfg['seeds']; rows=[]; completed=0
        futures=[pool.submit(job,(cfg,case,contexts[case['context']],references[case['case']],i,cfg['seed_base']+j))
                 for i,case in enumerate(fixture['cases']) for j in range(cfg['seeds'])]
        for f in concurrent.futures.as_completed(futures):
            rows.extend(f.result());completed+=1
            if completed%16==0:
                status={'status':'running','completed':completed,'total':total,'elapsed_seconds':time.perf_counter()-begin}
                write(OUT/'status.json',status);print(json.dumps(status),flush=True)
    assert all(sha(HERE/name)==value for name,value in hashes.items())
    rows.sort(key=lambda r:(r['case'],r['seed'],r['row_budget'],r['method']))
    groups=[]
    for defect in cfg['critical_defect_targets']:
        for m in cfg['row_budgets']:
            for method in cfg['methods']:
                rr=[r for r in rows if r['critical_defect_target']==defect and r['row_budget']==m and r['method']==method]
                groups.append({'defect':defect,'row_budget':m,'method':method,'runs':len(rr),
                               'actual_safe':sum(r['actual_safe'] for r in rr),
                               'joint_sufficient_success':sum(r['joint_sufficient_success'] for r in rr),
                               'proven_numerical_suboptimality':sum(r['proven_numerical_suboptimality'] for r in rr),
                               'median_regret_excess_upper':float(np.median([r['regret_excess_upper'] for r in rr]))})
    unique=sum(len(c['transition'])*len(c['transition'][0])*max(cfg['row_budgets'])*cfg['seeds'] for c in fixture['cases'])
    result={'status':'completed','protocol':cfg,'rows':rows,'groups':groups,'actual_unique_transitions':unique,
            'logical_prefix_method_charges':sum(r['logical_transition_charge'] for r in rows),
            'every_run_generates_maximum_prefix':True,'source_sha256':hashes,'source_hashes_unchanged':True,
            'wall_seconds':time.perf_counter()-begin,'environment_queries_in_population_evaluation':0,
            'neural_training_updates':0,'numerical_values_are_guarded_enclosures_not_formal_interval_proofs':True}
    write(OUT/'results.json',result);write(OUT/'status.json',{'status':'completed','completed':completed,'total':total})
    write(OUT/'artifact_manifest.json',{'sha256':{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}})
    print(json.dumps({'status':'completed','rows':len(rows),'unique_transitions':unique,'seconds':result['wall_seconds']}),flush=True)


if __name__=='__main__':main()
