"""Population geometry probe and full-occupancy safety witnesses."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'reward_regret_learning_screen_2026-10-13'
sys.path.insert(0,str(PRIOR))
import reference_solver as oracle
import run_learning_screen as previous
import viability_core as v


def oracle_benchmark(P,initial,raw,gamma,r):
    model=oracle.build_model(P,initial,raw,gamma)
    mu,logs=oracle.primal_endpoint(model,r)
    dual,dlogs=oracle.optimize_dual(model,np.asarray([r]),np.asarray([0.]),fixed_alpha=[1.])
    lo=oracle.payoff(mu,model,r);hi=-dual['lower_bound_convex_objective']
    assert hi>=lo-1e-9
    return {'lower':lo,'upper':hi,'gap':hi-lo,'optimizer_calls':len(logs)+len(dlogs)}


def main():
    out=HERE/'viability_probe_results.json'
    if out.exists():raise FileExistsError('Preserve prior probe output')
    cfg=json.loads((HERE/'protocol_viability_probe.json').read_text(encoding='utf-8'))
    input_paths=[Path(__file__),HERE/'protocol_viability_probe.json',HERE/'viability_core.py',
                 PRIOR/'reference_solver.py',PRIOR/'protocol_learning.json',PRIOR/'full_reference_all_cases.json']
    hashes={str(p):v.sha(p) for p in input_paths}
    priorcfg=json.loads((PRIOR/'protocol_learning.json').read_text(encoding='utf-8'))
    refs=json.loads((PRIOR/'full_reference_all_cases.json').read_text(encoding='utf-8'))['cases']
    source_cases=[]
    for public,P,truth in previous.create_cases(priorcfg):
        ref=np.full((len(public['initial']),2),.5)
        model=v.geometry(P,public['initial'],public['raw'],public['gamma'],ref)
        full=next(r for r in refs if r['case']==public['name'])
        mu=np.asarray(full['minimax']['occupancy']);r=float(public['ends'][0]);s=np.sqrt(1-r*r)
        z=(mu-model['q'])/np.sqrt(model['q']);x=float(z@model['v']);residual=z-x*model['v'];y=np.linalg.norm(residual)
        witness=r*model['reward']-s*residual/(y*np.sqrt(model['q']))
        assert abs(model['q']@witness)<1e-10
        assert abs(model['q']@(witness*witness)-1)<1e-10
        assert abs(model['q']@(witness*model['reward'])-r)<1e-10
        realized=float(mu@witness);assert abs(realized-v.utility(mu,model,r))<1e-10 and realized<0
        assert 0<r<model['critical']
        Vhlo=full['endpoint_benchmarks'][1]['value_lower'];Vhhi=full['endpoint_benchmarks'][1]['value_upper']
        tlo=full['minimax']['regret_lower'];thi=full['minimax']['regret_upper']
        source_cases.append({'case':public['name'],'critical_correlation':model['critical'],'controllable_norm':model['c'],
                             'given_lower_correlation':r,'safe_set_is_only_reference':True,
                             'unrestricted_regret_bounds':[tlo,thi],'safe_regret_bounds':[Vhlo,Vhhi],
                             'price_of_safety_bounds':[Vhlo-thi,Vhhi-tlo],
                             'unrestricted_policy_worst_true_return_at_lower_r':realized,
                             'reference_true_return':float(model['q']@witness),'valid_true_reward_witness':witness.tolist(),
                             'witness_not_supplied_to_learning':True})
    rng=np.random.default_rng(cfg['random_model_seed']);random_cases=[];calls=0;maxgap=0.
    for ns in cfg['states']:
        for gamma in cfg['discounts']:
            for desired_c in cfg['controlled_tangent_reward_norms']:
                for seed in range(cfg['models_per_shape_discount_norm']):
                    P=rng.dirichlet(np.full(ns,cfg['transition_dirichlet_concentration']),size=(ns,2))
                    initial=rng.dirichlet(np.ones(ns));ref=np.full((ns,2),.5)
                    preliminary=v.geometry(P,initial,rng.normal(size=ns*2),gamma,ref)
                    A=preliminary['A'];normal=A.T@np.linalg.solve(A@A.T,A)
                    e=np.sqrt(preliminary['q'])
                    tv=(np.eye(ns*2)-normal)@rng.normal(size=ns*2);tv/=np.linalg.norm(tv)
                    nv=(normal-np.outer(e,e))@rng.normal(size=ns*2);nv/=np.linalg.norm(nv)
                    proxy_vector=desired_c*tv+np.sqrt(1-desired_c**2)*nv
                    raw=proxy_vector/np.sqrt(preliminary['q'])
                    model=v.geometry(P,initial,raw,gamma,ref)
                    assert abs(model['c']-desired_c)<1e-10
                    ray,tmax=v.projected_ray(model);length=cfg['projected_ray_fraction_for_trust_region']*tmax
                    mu=model['q']+length*np.sqrt(model['q'])*ray
                    assert mu.min()>0 and abs(mu.sum()-1)<1e-10
                    assert np.max(abs(model['E']@mu-(1-gamma)*initial))<1e-10
                    policy=mu.reshape(ns,2)/mu.reshape(ns,2).sum(1)[:,None]
                    assert np.max(abs(mu-v.occupancy(P,policy,initial,gamma)))<1e-10
                    benchmarks=[]
                    for offset in cfg['critical_offsets']:
                        r=float(model['critical']+offset)
                        coefficient=r*model['c']-np.sqrt(1-r*r)*model['critical']
                        exact_tr=max(0.,length*coefficient)
                        feasible_tr=max(0.,v.utility(mu,model,r))
                        assert abs(exact_tr-feasible_tr)<1e-10
                        oracle_value=oracle_benchmark(P,initial,raw,gamma,r)
                        calls+=oracle_value['optimizer_calls'];maxgap=max(maxgap,oracle_value['gap'])
                        assert oracle_value['gap']<cfg['oracle_gap_tolerance']
                        if offset<0:
                            assert abs(oracle_value['lower'])<1e-8 and abs(oracle_value['upper'])<cfg['oracle_gap_tolerance']
                        if offset>0:assert oracle_value['lower']>=length*coefficient-1e-9
                        benchmarks.append({'r':r,'relation_to_critical':offset,'exact_tr_optimum':exact_tr,
                                           'feasible_ray_true_utility':float(v.utility(mu,model,r)),
                                           'full_occupancy_oracle':oracle_value})
                    random_cases.append({'states':ns,'actions':2,'gamma':gamma,'seed_index':seed,
                                         'desired_controllable_norm':desired_c,'critical_correlation':model['critical'],
                                         'transition':P.tolist(),'initial':initial.tolist(),'raw_proxy':raw.tolist(),
                                         'q':model['q'].tolist(),'trust_region_radius_squared':length*length,
                                         'ray_feasibility_limit':tmax,'benchmarks':benchmarks})
    assert all(v.sha(Path(p))==digest for p,digest in hashes.items())
    result={'status':'passed','date':'2026-10-13','source_cases':source_cases,'random_models':random_cases,
            'random_model_count':len(random_cases),'full_convex_benchmark_count':3*len(random_cases),
            'optimizer_calls':calls,'maximum_global_oracle_gap':maxgap,'source_hashes':hashes,
            'actual_generated_environment_transitions':0,'neural_training_updates':0,
            'scope':'Known-model population test; proof and oracle checks, not evidence of a new learned optimizer. Moment-normalized reward ambiguity without an additional pointwise true-reward bound.'}
    v.write(out,result)
    print(json.dumps({'source_cases':source_cases,'random_model_count':len(random_cases),'maximum_global_oracle_gap':maxgap,'optimizer_calls':calls},indent=2),flush=True)


if __name__=='__main__':main()
