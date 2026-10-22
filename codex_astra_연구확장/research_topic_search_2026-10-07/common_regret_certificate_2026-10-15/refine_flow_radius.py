"""Tighten the saved-policy certificate with the SAME full occupancy geometry.

No policy changes, reward-net changes, new environment observations, or new
policy-optimization runs. One full-MDP linear support per radius replaces a simplex
upper bound. Also includes a numerical residual-subspace omission allowance.
"""
import json
from pathlib import Path
import numpy as np

from run_certificate import load_models,sha

ROOT=Path(__file__).resolve().parent


def main():
    saved=json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
    entries=[]
    models={m.name:m for m in load_models()}
    for case in saved['cases']:
        model=models[case['name']]
        ell,h=case['interval']
        levels=[]
        for row in case['levels']:
            mu=np.array(row['occupancy'])
            p=model.B@mu
            residual_cost=np.linalg.norm(model.B-p[:,None],axis=0)
            _,flow_radius,diag=model.support(residual_cost)
            assert flow_radius<=row['residual_radius_upper']+1e-8
            # Independent whitening radius for any small omitted subspace.
            W=np.diag(1/model.m)
            white_cost=np.linalg.norm(W-(mu/model.m)[:,None],axis=0)
            _,white_radius,_=model.support(white_cost)
            U=model.residual_basis
            omission=float(np.linalg.norm((np.eye(model.n)-U@U.T)@model.T@model.K,ord=2))
            subspace_addend=np.sqrt(1-ell*ell)*omission*white_radius
            angular=row['cover']['angular_factor']*row['sampled_regret_upper']
            direction=np.sqrt(1-ell*ell)*row['cover']['residual_loss']*flow_radius
            upper=float(angular+direction+subspace_addend+2e-10)
            audit=row['independent_full_vertex_audit']['regret']
            assert audit<=upper+1e-8
            lower=row['lower']
            levels.append(dict(scenarios=row['cover']['scenarios'],lower=lower,upper=upper,
                               gap=upper-lower,simplex_upper=row['upper'],
                               simplex_gap=row['certified_gap'],
                               residual_flow_radius=flow_radius,
                               residual_simplex_radius=row['residual_radius_upper'],
                               subspace_omission_operator=omission,
                               whitening_flow_radius=white_radius,
                               subspace_addend=subspace_addend,
                               independent_full_vertex_regret=audit,
                               actual_safety_loss=row['repair']['after']['loss'],
                               radius_support_primal_dual_gap=diag['primal_dual_gap']))
        final=levels[-1]
        entries.append(dict(name=case['name'],levels=levels,final=final,
                            met_target=final['gap']<=saved['protocol']['target_optimization_gap']))
        print(json.dumps(dict(name=case['name'],**final)),flush=True)
    result=dict(status='passed',base_result_sha256=sha(ROOT/'results.json'),
                policy_or_reward_cover_changed=False,
                reason='Convex norm Jensen bound maximized over full occupancy polytope, instead of unconstrained simplex coordinates.',
                cases=entries,target_met=sum(x['met_target'] for x in entries),
                total_cases=len(entries),environment_observations=0,
                scope='Numerical LP dual-residual certificates, not formal outward rounding.')
    (ROOT/'flow_radius_results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status=result['status'],target_met=result['target_met'],total_cases=len(entries))))


if __name__=='__main__':main()
