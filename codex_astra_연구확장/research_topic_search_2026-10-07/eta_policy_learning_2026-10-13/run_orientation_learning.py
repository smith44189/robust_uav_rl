"""Fresh observations test of the predeclared fixed-gain sufficient theorem."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from orientation_policy_core import model,infer,evaluate,CONTRAST_INVERSE,TAU,SCALE

HERE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')


def main():
    protocol=HERE/'protocol_orientation_learning.json'
    cfg=json.loads(protocol.read_text(encoding='utf8'))
    sources=[protocol,HERE/'orientation_policy_core.py',Path(__file__),HERE/'orientation_geometry_exploration.md']
    hashes={p.name:sha(p) for p in sources}
    assert hashes['orientation_policy_core.py']==cfg['fixed_core_sha256']
    out=HERE/'orientation_run_01';out.mkdir(exist_ok=False);(out/'observations').mkdir()
    write(out/'provenance.json',{'source_sha256_before_first_draw':hashes,
                               'sampling':'Actual IID state-action successor draws, no binomial shortcut',
                               'goal':'eta-safety and fixed F_h>=.01, not eta-safe-optimal regret'})
    start=time.perf_counter();rows=[];ledgers=[]
    maxm=max(c['per_row_m'] for c in cfg['checkpoints'])
    for case_index,theta in enumerate(cfg['theta_simulator_and_evaluation']):
        P,_=model(theta)
        for j in range(cfg['seeds']):
            seed=cfg['seed_base']+j
            packed=[];prefix_counts=np.zeros((len(cfg['checkpoints']),4,2),dtype=int)
            for row in range(4):
                rng=np.random.default_rng(np.random.SeedSequence([seed,case_index,row]))
                successor=(rng.random(maxm)<P[1,row])
                cumulative=np.cumsum(successor)
                packed.append(np.packbits(successor,bitorder='little'))
                for i,checkpoint in enumerate(cfg['checkpoints']):
                    m=checkpoint['per_row_m'];ones=int(cumulative[m-1])
                    prefix_counts[i,row]=[m-ones,ones]
            raw=out/'observations'/f'case_{case_index}_seed_{seed}.npz'
            np.savez_compressed(raw,packed=np.asarray(packed),valid_bits_per_row=maxm)
            ledgers.append({'case_index':case_index,'seed':seed,'actual_generated_transitions':4*maxm,
                            'raw_path':raw.relative_to(out).as_posix(),'raw_sha256':sha(raw)})
            for i,checkpoint in enumerate(cfg['checkpoints']):
                eta=checkpoint['eta_bounded'];m=checkpoint['per_row_m'];counts=prefix_counts[i]
                radius=float(CONTRAST_INVERSE/np.cos(.1)*np.sqrt(np.log(2/cfg['alpha_per_checkpoint'])/(2*m)))
                outputs=[]
                for method in cfg['methods']:
                    policy,estimate=infer(counts,method)
                    evaluated=evaluate(theta,policy)
                    safe=evaluated['worst_low_improvement']>=-eta-cfg['evaluation_tolerance']
                    gain=evaluated['worst_high_improvement']>=cfg['fixed_high_gain']-cfg['evaluation_tolerance']
                    outputs.append({'method':method,'theta_estimate':estimate,'policy':policy.tolist(),
                                    'deployed_population_evaluation_only':evaluated,
                                    'safe_evaluation_only':bool(safe),'fixed_gain_evaluation_only':bool(gain),
                                    'joint_evaluation_only':bool(safe and gain),
                                    'confidence_event_evaluation_only':bool(abs(theta-estimate)<=radius+1e-12) if method=='estimated_axis' else None})
                rows.append({'case_index':case_index,'seed':seed,'eta_bounded':eta,'per_row_m':m,
                             'root_row_counts':counts.tolist(),'theta_radius':radius,
                             'theoretical_loss_upper_bound':SCALE*TAU*radius**2,
                             'outputs':outputs})
    groups=[]
    for case_index,theta in enumerate(cfg['theta_simulator_and_evaluation']):
        for checkpoint in cfg['checkpoints']:
            for method in cfg['methods']:
                rr=[next(o for o in r['outputs'] if o['method']==method) for r in rows
                    if r['case_index']==case_index and r['eta_bounded']==checkpoint['eta_bounded']]
                groups.append({'case_index':case_index,'theta_evaluation_only':theta,
                               'eta_bounded':checkpoint['eta_bounded'],'per_row_m':checkpoint['per_row_m'],
                               'method':method,'seeds':len(rr),'safe_count':sum(o['safe_evaluation_only'] for o in rr),
                               'gain_count':sum(o['fixed_gain_evaluation_only'] for o in rr),
                               'joint_count':sum(o['joint_evaluation_only'] for o in rr)})
    assert all(sha(p)==hashes[p.name] for p in sources)
    result={'status':'completed','protocol':cfg,'source_sha256':hashes,'source_hashes_unchanged':True,
            'rows':rows,'groups':groups,'ledgers':ledgers,
            'actual_generated_transitions':sum(l['actual_generated_transitions'] for l in ledgers),
            'logical_method_charges':sum(l['actual_generated_transitions'] for l in ledgers)*len(cfg['methods']),
            'all_runs_generate_maximum_prefix':True,'population_evaluation_queries':0,
            'neural_training_updates':0,'wall_seconds':time.perf_counter()-start,
            'goal_is_different_from_run_01_regret_goal':True,
            'no_rate_optimality_or_new_general_algorithm_claim':True}
    write(out/'results.json',result)
    write(out/'artifact_manifest.json',{'sha256':{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}})
    print(json.dumps({'status':'completed','actual_generated_transitions':result['actual_generated_transitions'],
                      'wall_seconds':result['wall_seconds'],'groups':groups},indent=2))


if __name__=='__main__':main()
