"""Deterministic actual-policy and all-simplex normalization checks."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from interval_utilities import utility_bounds,normalization_remainder,critical_bounds

HERE=Path(__file__).resolve().parent


def fixture():
    g=np.asarray([1.,1.,-1.,-1.])/2;b=np.asarray([1.,-1.,1.,-1.])/2
    n=(-17*g+4*b)/np.sqrt(305);m=(4*g+17*b)/np.sqrt(305)
    raw=2*(n+m)/np.sqrt(2)
    C=np.zeros((2,2,2,2));C[0,:,:,1]=np.asarray([[.2,.4],[.6,.8]])
    C[0,:,:,0]=1-C[0,:,:,1];C[1,0,0,1]=1;C[1,0,0,0]=-1
    return C,raw,np.full((2,2),.5),np.full(2,.5),.8


def occupancy(P,pi,rho,gamma):
    T=np.sum(P*pi[None,:,:,None],axis=2)
    rhs=np.broadcast_to((1-gamma)*rho[:,None],(len(P),2,1))
    d=np.linalg.solve(np.eye(2)[None]-gamma*np.swapaxes(T,1,2),rhs)[:,:,0]
    return (d[:,:,None]*pi).reshape(len(P),4)


def utility(q,mu,raw,rs):
    mean=q@raw;sigma=np.sqrt(np.sum(q*(raw[None,:]-mean[:,None])**2,axis=1))
    v=np.sqrt(q)*(raw[None,:]-mean[:,None])/sigma[:,None]
    z=(mu-q)/np.sqrt(q);x=np.sum(v*z,axis=1);y=np.linalg.norm(z-x[:,None]*v,axis=1)
    f=x[:,None]*rs-y[:,None]*np.sqrt(1-rs*rs)
    r=np.full(len(q),rs.min());mask=x<0
    r[mask]=np.clip(-x[mask]/np.hypot(x[mask],y[mask]),rs.min(),rs.max())
    full=r*x-np.sqrt(1-r*r)*y
    return f,full,x,y,sigma


def main():
    started=time.perf_counter();C,raw,ref,rho,gamma=fixture()
    intervals=[(-.03,.03),(-.001,.001),(-.028,-.02),(.02,.027),(0.,0.),(.01,.0100001)]
    rs=np.sin(np.linspace(np.arcsin(1/np.sqrt(2)),np.arcsin(.9),65))
    policies=[np.asarray([[a,1-a],[b,1-b]]) for a in np.linspace(0,1,9) for b in np.linspace(0,1,9)]
    checks=pairs=deployments=uniform_checks=0
    max_utility_violation=max_safety_violation=max_normalization_violation=max_sigma_violation=max_critical_violation=0.
    rng=np.random.default_rng(3152026)
    arbitrary=np.vstack([np.eye(4),rng.dirichlet(np.ones(4),128)])
    q_ranges=[]
    for interval in intervals:
        ts=np.linspace(*interval,201);P=C[0]+ts[:,None,None,None]*C[1]
        q=occupancy(P,ref,rho,gamma)
        crit=critical_bounds(C,raw,ref,rho,gamma,interval)
        mean=q@raw;sigma=np.sqrt(np.sum(q*(raw[None,:]-mean[:,None])**2,axis=1))
        v=np.sqrt(q)*(raw[None,:]-mean[:,None])/sigma[:,None]
        flow=np.repeat(np.eye(2),2,axis=1)[None]-gamma*np.swapaxes(P.reshape(len(ts),4,2),1,2)
        row=np.linalg.qr(np.swapaxes(flow*np.sqrt(q)[:,None,:],1,2))[0]
        projected=np.einsum('tis,ts->ti',row,np.einsum('tis,ti->ts',row,v))
        actual_s=np.linalg.norm(projected,axis=1);actual_c=np.sqrt(np.maximum(0.,1-actual_s**2))
        violation=max(0.,crit['s_lower']-float(actual_s.min()),float(actual_s.max())-crit['s_upper'],
                      crit['c_lower']-float(actual_c.min()),float(actual_c.max())-crit['c_upper'])
        max_critical_violation=max(max_critical_violation,violation);assert violation<2e-10
        checks+=2
        for pi in policies:
            bounds=utility_bounds(C,raw,ref,rho,gamma,pi,interval,rs)
            mu=occupancy(P,pi,rho,gamma)
            f,full,x,y,sigma=utility(q,mu,raw,rs)
            lower,upper=np.asarray(bounds['utility_lower']),np.asarray(bounds['utility_upper'])
            violation=max(0.,float(np.max(lower-f)),float(np.max(f-upper)))
            max_utility_violation=max(max_utility_violation,violation);assert violation<2e-10
            violation=max(0.,bounds['full_safety_lower']-float(full.min()),float(full.max())-bounds['full_safety_upper'])
            max_safety_violation=max(max_safety_violation,violation);assert violation<2e-10
            assert x.min()>=bounds['x_lower']-2e-10 and x.max()<=bounds['x_upper']+2e-10
            assert y.min()>=bounds['y_lower']-2e-10 and y.max()<=bounds['y_upper']+2e-10
            violation=max(0.,bounds['sigma_lower']-float(sigma.min()),float(sigma.max())-bounds['sigma_upper'])
            max_sigma_violation=max(max_sigma_violation,violation);assert violation<2e-10
            assert np.all(q>=np.asarray(bounds['q_lower'])-2e-10) and np.all(q<=np.asarray(bounds['q_upper'])+2e-10)
            norm=np.linalg.norm((mu-q)/np.sqrt(q),axis=1)
            assert norm.max()<=bounds['candidate_norm_upper']+2e-10
            if np.array_equal(pi,ref):assert bounds['reference_structurally_exact'] and not np.any(lower) and not np.any(upper)
            checks+=8;pairs+=1;deployments+=len(ts)
        rem=normalization_remainder(C,raw,ref,rho,gamma,interval,rs)
        q0=np.asarray(rem['nominal_q']);r=np.asarray(rem['remainder'])
        repeated_q=np.repeat(q,len(arbitrary),axis=0);mus=np.tile(arbitrary,(len(q),1))
        f,*_=utility(repeated_q,mus,raw,rs)
        f0,*_=utility(np.tile(q0,(len(mus),1)),mus,raw,rs)
        violation=max(0.,float(np.max(abs(f-f0)-r)))
        max_normalization_violation=max(max_normalization_violation,violation);assert violation<2e-10
        checks+=1;uniform_checks+=len(mus)*len(rs)
        q_ranges.append(dict(interval=list(interval),q_min=float(q.min()),q_max=float(q.max()),
                             largest_normalization_remainder=float(r.max())))
    # Reference occupancy and normalization really change in the public family.
    assert abs(q_ranges[0]['q_max']-q_ranges[0]['q_min'])>.008;checks+=1
    bad=[lambda:utility_bounds(C,raw,np.asarray([[1.,0.],[.5,.5]]),rho,gamma,ref,(-.03,.03),rs),
         lambda:utility_bounds(C,np.ones(4),ref,rho,gamma,ref,(-.03,.03),rs),
         lambda:utility_bounds(C,raw,ref,rho,gamma,ref,(.04,-.04),rs),
         lambda:normalization_remainder(C,raw,ref,rho,gamma,(-.03,.03),rs,nominal_t=.1)]
    for call in bad:
        try:call()
        except ValueError:checks+=1
        else:raise AssertionError('invalid input accepted')
    paths=[HERE/'interval_utilities.py',Path(__file__),HERE/'interval_utilities_proof.md']
    output=dict(status='passed',deterministic_checks=checks,policy_parameter_intervals=pairs,
        actual_policy_deployments=deployments,all_simplex_occupancy_r_node_checks=uniform_checks,
        maximum_utility_enclosure_violation=max_utility_violation,maximum_full_safety_enclosure_violation=max_safety_violation,
        maximum_normalization_remainder_violation=max_normalization_violation,maximum_sigma_enclosure_violation=max_sigma_violation,
        maximum_critical_projection_enclosure_violation=max_critical_violation,
        critical_normal_scalar_independently_checked_against_weighted_flow_QR=True,
        q_and_normalization_vary_in_tested_family=True,parameter_intervals=q_ranges,
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        additional_environment_queries=0,analytic_bounds_not_dense_grid_are_the_basis=True,
        float64_guards_not_formal_directed_rounding=True,elapsed_seconds=time.perf_counter()-started)
    (HERE/'interval_utilities_selftest.json').write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(output,indent=2),flush=True)


if __name__=='__main__':main()
