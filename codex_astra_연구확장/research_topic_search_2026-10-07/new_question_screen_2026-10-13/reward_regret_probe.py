"""Known-MDP finite-policy menu, with strong shared-statistic grid comparison."""
from __future__ import annotations
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def occupancy(action1,P,initial,gamma):
    policy=np.c_[1-np.asarray(action1),action1]
    transition=np.einsum('sa,san->sn',policy,P)
    state=np.linalg.solve(np.eye(len(initial))-gamma*transition.T,(1-gamma)*initial)
    return (state[:,None]*policy).ravel()


def main():
    cfg=json.loads((HERE/'protocol_regret_probe.json').read_text(encoding='utf-8'))
    hashes={name:sha(HERE/name) for name in ['reward_regret_probe.py','protocol_regret_probe.json']}
    output=HERE/'reward_regret_probe_results.json'
    if output.exists():raise FileExistsError('existing probe result is preserved')
    P=np.asarray(cfg['transitions']);initial=np.asarray(cfg['initial_state_probability']);raw=np.asarray(cfg['raw_proxy_reward']).ravel()
    menu=np.asarray(list(itertools.product(cfg['policy_action1_probabilities'],repeat=3)))
    cases=[];checks=0
    for gamma in cfg['discounts']:
        ref=occupancy([.5]*3,P,initial,gamma)
        reward=(raw-ref@raw)/np.sqrt(ref@((raw-ref@raw)**2))
        assert np.all(ref>0) and abs(ref@reward)<1e-12 and abs(ref@(reward*reward)-1)<1e-12
        mus=np.asarray([occupancy(p,P,initial,gamma) for p in menu])
        assert np.max(np.abs(mus.sum(1)-1))<1e-12 and mus.min()>-1e-12
        x=mus@reward;v=np.sqrt(ref)*reward;z=(mus-ref)/np.sqrt(ref)
        residual=z-(z@v)[:,None]*v
        y=np.linalg.norm(residual,axis=1)
        assert np.max(np.abs(y*y-((z*z).sum(1)-x*x)))<1e-11
        checks+=5
        for low,high in cfg['correlation_intervals']:
            rs=np.linspace(low,high,cfg['correlation_grid_points'])
            F=x[:,None]*rs-y[:,None]*np.sqrt(1-rs*rs)
            optimal_values=F.max(0)
            regrets=optimal_values[None,:]-F
            endpoint_regret=regrets[:,[0,-1]].max(1)
            dense_regret=regrets.max(1)
            best=float(endpoint_regret.min());selected=int(np.argmin(endpoint_regret))
            kappa=1/np.cos((np.arccos(low)-np.arccos(high))/2)
            # Dense-grid checks support the analytic theorem; a finite grid
            # alone is not a proof of the continuum identity.
            assert abs(dense_regret.min()-best)<2e-12
            assert abs(dense_regret[selected]-best)<2e-12
            assert np.all(dense_regret<=best+kappa*(endpoint_regret-best)+2e-12)
            checks+=len(menu)+2
            middle=cfg['correlation_grid_points']//2
            midpoint_policy=int(np.argmax(F[:,middle]))
            low_policy=int(np.argmax(F[:,0]))
            cases.append({'gamma':gamma,'interval':[low,high],'policy_menu_size':len(menu),'kappa':float(kappa),
                'selected_action1_probabilities':menu[selected].tolist(),'endpoint_optimum_regret':best,
                'dense_grid_optimum_regret':float(dense_regret.min()),'selected_dense_grid_regret':float(dense_regret[selected]),
                'midpoint_tuned_policy':menu[midpoint_policy].tolist(),'midpoint_policy_worst_regret':float(dense_regret[midpoint_policy]),
                'lower_r_tuned_policy':menu[low_policy].tolist(),'lower_r_policy_worst_regret':float(dense_regret[low_policy]),
                'max_approximation_bound_violation':float(np.max(dense_regret-best-kappa*(endpoint_regret-best))),
                'shared_occupancy_estimates_both_methods':len(menu),'curves':{'r':rs[::16].tolist(),
                    'endpoint_selected_regret':regrets[selected,::16].tolist(),
                    'midpoint_policy_regret':regrets[midpoint_policy,::16].tolist(),
                    'lower_r_policy_regret':regrets[low_policy,::16].tolist()}})
    # A dominated policy does not inherit pointwise endpoint equality.
    # These three policies are valid distributions over three bandit actions.
    ref=np.full(3,1/3);q=np.asarray([-1.,0.,1.]);q/=np.sqrt(ref@(q*q))
    v=np.sqrt(ref)*q;u=np.asarray([1.,-2.,1.])/np.sqrt(6.)
    bad=ref+np.sqrt(ref)*(.4*u);good=ref+np.sqrt(ref)*(.5*v)
    assert bad.min()>0 and good.min()>0
    xs=np.asarray([bad@q,good@q,ref@q]);ys=np.asarray([.4,0.,0.])
    rs=np.linspace(0,1,4097);F=xs[:,None]*rs-ys[:,None]*np.sqrt(1-rs*rs)
    bad_regret=F.max(0)-F[0]
    counterexample={'scope':'Pointwise endpoint identity is false for arbitrary dominated policies',
       'policy_distributions':[bad.tolist(),good.tolist(),ref.tolist()],
       'endpoint_only_regret':float(max(bad_regret[0],bad_regret[-1])),
       'interior_worst_regret_exact':float(np.sqrt(.5**2+.4**2)),
       'interior_correlation_exact':float(.5/np.sqrt(.5**2+.4**2))}
    assert counterexample['interior_worst_regret_exact']>counterexample['endpoint_only_regret']+.1
    checks+=3
    assert all(sha(HERE/name)==digest for name,digest in hashes.items())
    result={'status':'passed','date':'2026-10-13','protocol':cfg,'cases':cases,'checks':checks,
            'dominated_policy_counterexample':counterexample,'source_hashes':hashes,
            'actual_policy_responses_generated':0,'training_performed':False,'novelty_established':False,
            'finite_menu_not_full_MDP_optimization':True}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'checks':checks,'cases':len(cases),'maximum_difference':max(abs(c['selected_dense_grid_regret']-c['endpoint_optimum_regret']) for c in cases),
                     'example':{key:cases[5][key] for key in ['gamma','interval','endpoint_optimum_regret','midpoint_policy_worst_regret','lower_r_policy_worst_regret']},
                     'counterexample':counterexample},indent=2))


if __name__=='__main__':main()
