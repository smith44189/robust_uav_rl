"""Frozen shared-observation policy learning experiment for a scalar MDP.

Generates actual Bernoulli root transitions, retains packed raw observations.
True p is used only by sampling and population evaluation, never by choose.
"""
from pathlib import Path
import hashlib
import json
import time
from datetime import datetime, timezone
import numpy as np
from eta_core import choose, coefficients, optimum, regret

HERE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def main():
    protocol_path=HERE/'protocol_eta_learning.json'
    cfg=json.loads(protocol_path.read_text(encoding='utf8'))
    sources=[HERE/'eta_core.py',Path(__file__),protocol_path]
    hashes={p.name:sha(p) for p in sources}
    assert hashes['eta_core.py']==cfg['fixed_core_sha256']
    out=HERE/'run_01';out.mkdir(exist_ok=False)
    (out/'observations').mkdir()
    start=time.perf_counter();rows=[];ledgers=[]
    write(out/'provenance.json',{'source_sha256_before_first_draw':hashes,
                               'started_at_utc':datetime.now(timezone.utc).isoformat(),
                               'sampling':'IID uniform draws converted to actual root successors; no binomial count shortcut',
                               'raw_format':'Concatenated np.packbits(successor1,bitorder=little), checkpoint increments divisible by 8'})
    jobs=len(cfg['cases'])*cfg['seeds'];completed=0
    for case_index,case in enumerate(cfg['cases']):
        p=case['p_simulator_and_evaluation'];eta=case['eta_bounded']
        a,b=coefficients(p);oracle_u,oracle_regret=optimum(p,eta)
        for j in range(cfg['seeds']):
            seed=cfg['seed_base']+j
            rng=np.random.default_rng(np.random.SeedSequence([seed,case_index]))
            raw=out/'observations'/f'{case["id"]}_seed_{seed}.bin'
            generated=0;successes=0;checksum=hashlib.sha256()
            with raw.open('xb') as file:
                for n in cfg['checkpoints']:
                    successor1=(rng.random(n-generated)<p)
                    packed=np.packbits(successor1,bitorder='little').tobytes()
                    file.write(packed);checksum.update(packed)
                    successes+=int(successor1.sum());generated=n
                    point=successes/n
                    rad=float(np.sqrt(np.log(2/cfg['alpha_per_checkpoint'])/(2*n)))
                    lo=max(.4,point-rad);hi=min(.6,point+rad)
                    coverage=bool(lo<=p<=hi)
                    methods=[]
                    for method in cfg['methods']:
                        learned=choose(method,successes,n,eta,cfg['alpha_per_checkpoint'])
                        u=learned['u'];improvement=float(a*u)
                        value=float(regret(p,u));excess=value-float(oracle_regret)
                        safe=bool(improvement>=-eta-cfg['evaluation_tolerance'])
                        performance=bool(excess<=cfg['epsilon_perf_bounded']+cfg['evaluation_tolerance'])
                        methods.append({'method':method,**learned,
                                        'true_worst_improvement_evaluation_only':improvement,
                                        'true_robust_regret_evaluation_only':value,
                                        'true_eta_safe_optimum_evaluation_only':float(oracle_regret),
                                        'true_optimal_u_evaluation_only':float(oracle_u),
                                        'regret_excess_evaluation_only':excess,
                                        'eta_safety_satisfied_evaluation_only':safe,
                                        'epsilon_performance_satisfied_evaluation_only':performance,
                                        'joint_success_evaluation_only':bool(safe and performance)})
                    rows.append({'case':case['id'],'case_index':case_index,'seed':seed,'n':n,
                                 'root_successor_counts':[n-successes,successes],
                                 'eta_bounded':eta,'point':point,'radius':rad,
                                 'interval_covers_true_p_evaluation_only':coverage,
                                 'methods':methods})
            ledgers.append({'case':case['id'],'seed':seed,'actual_generated_root_transitions':generated,
                            'logical_charges_for_six_shared_methods':generated*len(cfg['methods']),
                            'observed_data_path':raw.relative_to(out).as_posix(),
                            'packed_raw_sha256':checksum.hexdigest(),'packed_bytes':raw.stat().st_size})
            completed+=1
            if completed%32==0:
                status={'status':'running','completed_case_seed_runs':completed,'total':jobs,
                        'elapsed_seconds':time.perf_counter()-start}
                write(out/'status.json',status);print(json.dumps(status),flush=True)
    groups=[]
    for case in cfg['cases']:
        for n in cfg['checkpoints']:
            for method in cfg['methods']:
                selected=[next(m for m in r['methods'] if m['method']==method) for r in rows
                          if r['case']==case['id'] and r['n']==n]
                groups.append({'case':case['id'],'n':n,'method':method,'seeds':len(selected),
                               'safe_count':sum(m['eta_safety_satisfied_evaluation_only'] for m in selected),
                               'performance_count':sum(m['epsilon_performance_satisfied_evaluation_only'] for m in selected),
                               'joint_success_count':sum(m['joint_success_evaluation_only'] for m in selected),
                               'ci_constraint_failure_count':sum(not m['ci_safety_constraint_satisfied'] for m in selected),
                               'mean_u':float(np.mean([m['u'] for m in selected])),
                               'mean_regret_excess':float(np.mean([m['regret_excess_evaluation_only'] for m in selected])),
                               'max_safety_loss':float(max(-m['true_worst_improvement_evaluation_only'] for m in selected))})
    runwise=[]
    for case in cfg['cases']:
        for seed in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']):
            rr=[r for r in rows if r['case']==case['id'] and r['seed']==seed]
            runwise.append({'case':case['id'],'seed':seed,
                            'all_planned_intervals_cover':all(r['interval_covers_true_p_evaluation_only'] for r in rr),
                            'all_checkpoints_safe_by_method':{
                                method:all(next(m for m in r['methods'] if m['method']==method)
                                           ['eta_safety_satisfied_evaluation_only'] for r in rr)
                                for method in cfg['methods']}})
    assert all(sha(p)==hashes[p.name] for p in sources)
    result={'status':'completed','protocol':cfg,'source_sha256':hashes,'source_hashes_unchanged':True,
            'rows':rows,'groups':groups,'runwise':runwise,'ledgers':ledgers,
            'actual_generated_root_transitions':sum(r['actual_generated_root_transitions'] for r in ledgers),
            'logical_shared_method_charges':sum(r['logical_charges_for_six_shared_methods'] for r in ledgers),
            'evaluation_population_queries':0,'neural_policy_updates':0,
            'policy_selection_uses_observed_transitions':True,
            'all_runs_generate_the_full_budget':True,
            'wall_seconds':time.perf_counter()-start,
            'scope':'Finite known-structure unknown-p policy learning; not a new general RL algorithm or empirical exponent identification.'}
    write(out/'results.json',result)
    write(out/'status.json',{'status':'completed','completed_case_seed_runs':completed,'total':jobs,
                            'actual_generated_root_transitions':result['actual_generated_root_transitions'],
                            'elapsed_seconds':result['wall_seconds']})
    write(out/'artifact_manifest.json',{'sha256':{p.relative_to(out).as_posix():sha(p)
                                              for p in out.rglob('*') if p.is_file()}})
    print(json.dumps({'status':'completed','actual_generated_root_transitions':result['actual_generated_root_transitions'],
                      'wall_seconds':result['wall_seconds'],
                      'final_groups':[g for g in groups if g['n']==cfg['checkpoints'][-1]]},indent=2),flush=True)


if __name__=='__main__':main()
