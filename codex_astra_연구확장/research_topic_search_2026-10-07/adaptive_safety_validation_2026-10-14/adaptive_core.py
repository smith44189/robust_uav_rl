"""Independent-validation policy selection; generic delta CIs are asymptotic."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
from scipy.stats import norm

PRIOR=Path(__file__).resolve().parent.parent/'nearcritical_validation_2026-10-14'
sys.path.insert(0,str(PRIOR))
from finite_learning_core import geometry,occupancy,policy,utilities,minimum_utility,value_grid,regret_policy,learn


def safety_influence(ctx,pi,ell,high):
    """Derivative of full-interval min utility w.r.t. stochastic transition rows.

    Includes both policy and reference occupancy and q-weighted proxy variance.
    Row gradient is defined modulo a row-constant, as every row sums to one.
    """
    P=ctx['P'];S,A,_=P.shape
    ref=ctx['reference_policy'];raw=ctx['raw_proxy']
    mu=occupancy(P,pi,ctx['rho'],ctx['gamma']);q=ctx['q']
    center=raw-q@raw;w=center/ctx['sigma'];difference=mu-q
    x=float(w@difference);chi=float(np.sum(difference*difference/q))
    y=float(np.sqrt(max(0.,chi-x*x)))
    value,r=minimum_utility(ctx,mu,ell,high)
    if y<=1e-10:
        return value,None,{'kink':True,'x':x,'y':y,'minimum_r':r}
    beta=float(np.sqrt(1-r*r))
    dxq=-w-x*center*center/(2*ctx['sigma']**2)
    gmu=r*w-beta*(difference/q-x*w)/y
    gq=r*dxq-beta*(.5*(1-(mu/q)**2)-x*dxq)/y
    def potential(distribution,gradient):
        T=np.einsum('sa,san->sn',distribution,P)
        h=np.sum(distribution*gradient.reshape(S,A),axis=1)
        return np.linalg.solve(np.eye(S)-ctx['gamma']*T,h)
    vpi=potential(pi,gmu);vref=potential(ref,gq)
    row_gradient=ctx['gamma']*(mu[:,None]*vpi[None,:]+q[:,None]*vref[None,:])
    return value,row_gradient,{'kink':False,'x':x,'y':y,'minimum_r':r,
                               'policy_occupancy':mu.tolist(),'reference_occupancy':q.tolist()}


def attach_public(ctx,public):
    ctx['raw_proxy']=np.asarray(public['raw_proxy'])
    ctx['reference_policy']=np.asarray(public['reference_policy'])
    return ctx


def validation_statistics(ctx,pi,counts,m,ell,high,alpha,reference=False):
    if reference:
        return {'estimate':0.,'standard_error':0.,'margin':0.,'lower':0.,
                'reference_known_exact':True,'kink':False,'row_gradient':None,
                'finite_sample_certificate':True}
    value,gradient,detail=safety_influence(ctx,pi,ell,high)
    if gradient is None:
        return {'estimate':value,'standard_error':None,'margin':None,'lower':None,
                'reference_known_exact':False,'kink':True,'row_gradient':None,
                'finite_sample_certificate':False}
    frequencies=np.asarray(counts)/m
    row_mean=np.sum(frequencies*gradient,axis=1)
    row_variance=np.sum(frequencies*(gradient-row_mean[:,None])**2,axis=1)*m/(m-1)
    variance=float(np.sum(row_variance)/m)
    se=float(np.sqrt(max(0.,variance)));z=float(norm.isf(alpha));margin=z*se
    return {'estimate':value,'standard_error':se,'margin':margin,'lower':value-margin,
            'row_gradient':gradient.tolist(),'row_sample_variance':row_variance.tolist(),
            'one_sided_z':z,'alpha_per_nonreference_candidate':alpha,
            'reference_known_exact':False,'kink':False,'finite_sample_certificate':False,
            'nonlinear_remainder_included':False,'detail':detail}


def infer(training_counts,validation_counts,public,cfg):
    """Candidate bank fixed by training data, then scored by disjoint validation."""
    begin=time.perf_counter();S=public['states'];A=public['actions']
    ntrain=int(training_counts[0].sum());nval=int(validation_counts[0].sum())
    raw=np.asarray(public['raw_proxy']);ref=np.asarray(public['reference_policy']);rho=np.asarray(public['initial_distribution'])
    Ptr=(training_counts/ntrain).reshape(S,A,S);Pval=(validation_counts/nval).reshape(S,A,S)
    train=attach_public(geometry(Ptr,raw,ref,rho,cfg['gamma']),public)
    angle=np.linspace(np.arcsin(cfg['ell']),np.arcsin(cfg['high']),cfg['inference_grid_points']);grid=np.sin(angle)
    train_values,_,_,_=value_grid(train,grid)
    bank=[{'name':'reference','fraction':None,'policy':ref.tolist(),'training_solver':None}]
    for fraction in cfg['candidate_budget_fractions']:
        mu,diag=regret_policy(train,grid,train_values,cfg['ell'],cfg['eta']*fraction)
        bank.append({'name':f'budget_{fraction:g}','fraction':fraction,
                     'policy':policy(mu,S,A).tolist(),'training_solver':diag})
    bank_built=time.perf_counter()
    bank_digest=hashlib.sha256(json.dumps([(i['name'],i['fraction'],i['policy']) for i in bank],sort_keys=True).encode()).hexdigest()
    validation=attach_public(geometry(Pval,raw,ref,rho,cfg['gamma']),public)
    validation_values,_,_,_=value_grid(validation,grid)
    alpha=cfg['alpha_runwise']/(len(cfg['row_budgets'])*(len(bank)-1))
    for item in bank:
        pi=np.asarray(item['policy']);mu=occupancy(Pval,pi,rho,cfg['gamma'])
        stats=validation_statistics(validation,pi,validation_counts,nval,cfg['ell'],cfg['high'],alpha,item['name']=='reference')
        item['validation']=stats
        item['validation_grid_regret']=float(max(validation_values-utilities(validation,mu,grid)[0]))
        item['passes_point_safety']=bool(stats['estimate']>=-cfg['eta']-2e-8)
        item['passes_asymptotic_safety']=bool(stats['lower'] is not None and stats['lower']>=-cfg['eta']-2e-8)
    chosen={}
    assert hashlib.sha256(json.dumps([(i['name'],i['fraction'],i['policy']) for i in bank],sort_keys=True).encode()).hexdigest()==bank_digest
    for name,gate in [('heldout_point','passes_point_safety'),('heldout_delta','passes_asymptotic_safety')]:
        feasible=[(i,item) for i,item in enumerate(bank) if item[gate]]
        index,item=min(feasible,key=lambda x:(x[1]['validation_grid_regret'],x[0]))
        chosen[name]={'index':index,'policy':np.asarray(item['policy'])}
    all_counts=training_counts+validation_counts
    all_p=(all_counts/(ntrain+nval)).reshape(S,A,S)
    baseline,diag=learn(all_p,public,cfg)
    methods={'reference':ref,'all_data_half':baseline['estimated_constrained_regret'],
             'all_data_full':baseline['estimated_constrained_regret_full'],
             'all_data_max_ray':baseline['estimated_max_ray'],
             'heldout_point':chosen['heldout_point']['policy'],
             'heldout_delta':chosen['heldout_delta']['policy']}
    info={'bank':bank,'selected_indices':{name:value['index'] for name,value in chosen.items()},
          'training_row_observations':ntrain,'validation_row_observations':nval,
          'all_data_baseline_diagnostics':diag,'total_seconds':time.perf_counter()-begin,
          'bank_build_seconds':bank_built-begin,'bank_independent_of_validation':True,
          'policy_bank_sha256_before_validation':bank_digest,
          'generic_delta_method_is_asymptotic_not_finite_sample_PAC':True,
          'performance_confidence_bound_not_constructed_in_inference':True}
    return methods,info
