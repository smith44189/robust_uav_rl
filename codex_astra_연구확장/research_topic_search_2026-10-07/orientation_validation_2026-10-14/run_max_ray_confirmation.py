"""New-seed confirmation of the max-ray full-regret sufficient theorem.

Performance is assessed with its proven sufficient bound, not an unverified
numerical value of the eta-safe optimum. Raw successors are retained.
"""
from pathlib import Path
import json
import hashlib
import time
from datetime import datetime,timezone
import numpy as np
from max_ray_core import (PRIOR,model,select,angle_radius,SCALE,
                          sufficient_regret_excess,evaluate_output)

HERE=Path(__file__).resolve().parent


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')


def main():
    protocol=HERE/'protocol_max_ray_confirmation.json'
    cfg=json.loads(protocol.read_text(encoding='utf8'))
    sources=[protocol,HERE/'max_ray_core.py',Path(__file__),PRIOR/'orientation_policy_core.py',
             PRIOR/'orientation_regret_extension.md']
    hashes={str(p.relative_to(HERE)) if p.is_relative_to(HERE) else '../eta_policy_learning_2026-10-13/'+p.name:sha(p)
            for p in sources}
    assert hashes['max_ray_core.py']==cfg['fixed_core_sha256']
    out=HERE/'run_01';out.mkdir(exist_ok=False);(out/'observations').mkdir()
    write(out/'provenance.json',{'source_sha256_before_first_draw':hashes,
                               'client_date':'2026-10-14',
                               'started_at_utc':datetime.now(timezone.utc).isoformat(),
                               'goal':'eta-safe and true full eta-safe optimum regret within epsilon via sufficient theorem',
                               'raw':'NPZ four rows of np.packbits(successor1,bitorder=little), valid bit length retained'})
    started=time.perf_counter();rows=[];ledgers=[]
    maximum=max(c['per_row_m'] for c in cfg['checkpoints'])
    for case_index,theta in enumerate(cfg['theta_simulator_and_evaluation']):
        P,_=model(theta)
        for j in range(cfg['seeds']):
            seed=cfg['seed_base']+j;packed=[]
            counts=np.zeros((len(cfg['checkpoints']),4,2),dtype=int)
            for i in range(4):
                rng=np.random.default_rng(np.random.SeedSequence([seed,case_index,i]))
                observed=(rng.random(maximum)<P[1,i]);cumulative=np.cumsum(observed)
                packed.append(np.packbits(observed,bitorder='little'))
                for k,c in enumerate(cfg['checkpoints']):
                    n=c['per_row_m'];ones=int(cumulative[n-1]);counts[k,i]=[n-ones,ones]
            path=out/'observations'/f'case_{case_index}_seed_{seed}.npz'
            np.savez_compressed(path,packed=np.asarray(packed),valid_bits_per_row=maximum)
            ledgers.append({'case_index':case_index,'seed':seed,'actual_transitions':4*maximum,
                            'path':path.relative_to(out).as_posix(),'sha256':sha(path)})
            for k,c in enumerate(cfg['checkpoints']):
                eta=c['eta_bounded'];n=c['per_row_m'];radius=angle_radius(n,cfg['alpha_per_checkpoint'])
                outputs=[]
                for method in cfg['methods']:
                    pi,estimate,t=select(method,counts[k])
                    output=evaluate_output(theta,method,pi,estimate,eta,cfg['epsilon_bounded'])
                    outputs.append({'method':method,'policy':pi.tolist(),'estimated_theta':estimate,
                                    'nominal_ray_length':t,'population_evaluation_only':output,
                                    'estimator_CI_contains_true_theta_evaluation_only':
                                        bool(abs(estimate-theta)<=radius+1e-12) if method=='estimated_max_ray' else None})
                rows.append({'case_index':case_index,'seed':seed,'eta_bounded':eta,'per_row_m':n,
                             'state_action_successor_counts':counts[k].tolist(),
                             'angle_radius':radius,'theorem_known_loss_upper':SCALE*radius*radius,
                             'theorem_known_full_regret_excess_upper':sufficient_regret_excess(eta,radius),
                             'outputs':outputs})
            if (j+1)%16==0:
                status={'status':'running','case_index':case_index,'completed_seeds_in_case':j+1,
                        'elapsed_seconds':time.perf_counter()-started}
                write(out/'status.json',status);print(json.dumps(status),flush=True)
    groups=[]
    for case_index,theta in enumerate(cfg['theta_simulator_and_evaluation']):
        for c in cfg['checkpoints']:
            for method in cfg['methods']:
                selected=[next(o for o in r['outputs'] if o['method']==method) for r in rows
                          if r['case_index']==case_index and r['eta_bounded']==c['eta_bounded']]
                groups.append({'case_index':case_index,'theta_evaluation_only':theta,'eta_bounded':c['eta_bounded'],
                               'method':method,'seeds':len(selected),
                               'actual_safe_count':sum(o['population_evaluation_only']['actual_safety_evaluation_only'] for o in selected),
                               'sufficient_full_regret_epsilon_count':sum(o['population_evaluation_only']['sufficient_epsilon_optimality_evaluation_only'] for o in selected),
                               'joint_sufficient_success_count':sum(o['population_evaluation_only']['joint_sufficient_success_evaluation_only'] for o in selected)})
    assert all(sha(p)==hashes[str(p.relative_to(HERE)) if p.is_relative_to(HERE)
                            else '../eta_policy_learning_2026-10-13/'+p.name] for p in sources)
    result={'status':'completed','client_date':'2026-10-14','protocol':cfg,'source_sha256':hashes,
            'source_hashes_unchanged':True,'rows':rows,'groups':groups,'ledgers':ledgers,
            'actual_generated_transitions':sum(l['actual_transitions'] for l in ledgers),
            'logical_shared_method_charges':sum(l['actual_transitions'] for l in ledgers)*len(cfg['methods']),
            'population_evaluation_queries':0,'neural_training_updates':0,
            'wall_seconds':time.perf_counter()-started,
            'scope':'Structured known-family unknown-theta max-ray learning; full-regret sufficient bound, not exact measured optimum.',
            'every_run_generates_the_maximum_prefix':True}
    write(out/'results.json',result)
    write(out/'status.json',{'status':'completed','case_seed_runs':len(ledgers),
                            'actual_generated_transitions':result['actual_generated_transitions']})
    write(out/'artifact_manifest.json',{'sha256':{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}})
    print(json.dumps({'status':'completed','actual_generated_transitions':result['actual_generated_transitions'],
                      'wall_seconds':result['wall_seconds'],'groups':groups},indent=2))


if __name__=='__main__':main()
