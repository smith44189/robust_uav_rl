"""Run the frozen known-model certificate protocol; no data collection."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

from certificate_core import (KnownModel,certificate_level,all_vertices_for_audit,
                              audit_regret,safety_loss,repair_safety)

ROOT=Path(__file__).resolve().parent
SEARCH=ROOT.parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def load_models():
    k=np.array([1.,-1.,0.])/np.sqrt(2)
    u=np.array([.5,.5,-1/np.sqrt(2)])
    q=np.array([.25,.25,.5])
    bandit=KnownModel('existing_bandit',np.array([[1,0],[1,0],[0,1]]),np.array([0,0,1]),
                      np.array([.5,.5]),.5,(.6*k+.8*u)/np.sqrt(q),np.array([.5,.5,1.]))
    models=[bandit]
    cfg=json.loads((SEARCH/'reward_regret_learning_screen_2026-10-13'/'protocol_learning.json').read_text(encoding='utf-8'))
    base=np.array(cfg['base_transitions'])
    for case in cfg['cases']:
        kind=case['transitions']
        if isinstance(kind,str):
            if kind=='base':P=base.copy()
            elif kind=='within_state_action_contrast_quarter':
                mid=base.mean(axis=1,keepdims=True);P=mid+.25*(base-mid)
            else:raise ValueError(kind)
        else:P=np.array(kind)
        models.append(KnownModel(case['name'],P.reshape(6,3),np.repeat(np.arange(3),2),
                                 np.array(cfg['initial_state_probability']),case['discount'],
                                 np.array(cfg['raw_proxy_reward']).ravel(),np.full(6,.5)))
    return models


def main():
    output=ROOT/'results.json'
    if output.exists():raise FileExistsError('Preserve recorded run; use a separate output for a revised protocol')
    cfg=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    sources=[ROOT/'protocol.json',ROOT/'certificate_core.py',Path(__file__).resolve(),
             SEARCH/'reward_regret_learning_screen_2026-10-13'/'protocol_learning.json',
             SEARCH/'decision_criterion_validation_2026-10-15'/'artifact_manifest.json']
    hashes={str(p.relative_to(SEARCH)):sha(p) for p in sources}
    results=[]
    for model in load_models():
        interval=cfg['bandit_correlation_interval'] if model.name=='existing_bandit' else cfg['other_correlation_interval']
        ell,h=interval
        levels=[]
        for refinement in cfg['refinements']:
            row=certificate_level(model,ell,h,cfg['eta'],refinement['cube_resolution'],refinement['correlation_segments'])
            levels.append(row)
            print(json.dumps(dict(case=model.name,scenarios=row['cover']['scenarios'],
                                  lower=row['lower'],upper=row['upper'],gap=row['certified_gap']),ensure_ascii=False),flush=True)
            if row['certified_gap']<=cfg['target_optimization_gap']:break
        # Audit AFTER optimizer, not an input into the computed bracket.
        vertices=all_vertices_for_audit(model)
        for level in levels:
            mu=np.array(level['occupancy'])
            exact=audit_regret(model,mu,vertices,ell,h)
            assert exact['regret']<=level['upper']+1e-8
            assert exact['regret']>=level['lower']-1e-8
            level['independent_full_vertex_audit']=exact
        entry=dict(name=model.name,interval=interval,eta=cfg['eta'],q=model.q.tolist(),
                   effective_residual_rank=model.rank,subspace_residual=model.subspace_residual,
                   levels=levels,met_target=levels[-1]['certified_gap']<=cfg['target_optimization_gap'],
                   audit_vertex_count=len(vertices),algorithm_used_comparator_vertices=False)
        results.append(entry)
    bandit=load_models()[0]
    ell,h=cfg['bandit_correlation_interval']
    mu=np.array([0.,.5,.5])
    full=safety_loss(bandit,mu,ell,h)
    endpoint=max(safety_loss(bandit,mu,r,r)['loss'] for r in [ell,h])
    assert endpoint<.70<full['loss']
    repaired,_,info=repair_safety(bandit,mu,ell,h,.70)
    assert info['after']['loss']<.70
    regression=dict(endpoint_loss=endpoint,full_interval_loss=full['loss'],
                    worst_correlation=full['worst_correlation'],eta=.70,
                    endpoint_only_false_pass=True,repaired_loss=info['after']['loss'])
    # Same-eta exact bandit optimizer from the previous analytic formula.
    eta=cfg['eta'];L=1/np.sqrt(2);M=33/65
    t=min(16/49,eta/(L*M));opt=L*max(1-t,M*(1+t))
    for level in results[0]['levels']:
        assert level['lower']-1e-8<=opt<=level['upper']+1e-8
    for p in sources:assert sha(p)==hashes[str(p.relative_to(SEARCH))]
    result=dict(status='passed',protocol=cfg,source_hashes=hashes,cases=results,
                safety_regression=regression,bandit_exact_same_eta_optimum=opt,
                target_met=sum(r['met_target'] for r in results),total_cases=len(results),
                environment_observations=0,neural_training=False,
                scope='Known-model float64 numerical certificates; exact-arithmetic guarantee proved separately. No formal directed rounding, learned-model guarantee, or efficiency superiority claim.')
    output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status=result['status'],target_met=result['target_met'],
                          total_cases=len(results),bandit_exact=opt)),flush=True)


if __name__=='__main__':main()
