"""Full-policy, class-uniform transfer using relative transition envelopes.

All radii use nominal full occupancy LPs, not a sampled comparator bank.
The supplied envelope is assumed public. It is not a learned confidence
interval unless a separate valid statistical construction establishes it.
"""
from __future__ import annotations
import itertools
import math
import sys
from pathlib import Path
import numpy as np

PREVIOUS=Path(__file__).resolve().parent.parent/'common_regret_certificate_2026-10-15'
sys.path.insert(0,str(PREVIOUS))
from certificate_core import (arc_support,make_scenarios,master_lower,
                              repair_safety,safety_loss)

GUARD=1e-9


def nominal_radii(model):
    """Compute all-policy occupancy, residual, and proxy radii via full LPs."""
    coordinate=[]
    for i in range(model.n):
        cost=np.zeros(model.n); cost[i]=1.
        _,upper,_=model.support(cost)
        coordinate.append(max(0.,upper))
    coordinate=np.array(coordinate)
    _,square_upper,_=model.support(coordinate/model.q)
    J=math.sqrt(max(1.,square_upper))+GUARD
    _,jensen,_=model.support(1/model.m)
    J=min(J,jensen+GUARD)
    _,residual_flow,_=model.support(np.linalg.norm(model.B,axis=0))
    F=min(max(0.,residual_flow)+GUARD,math.sqrt(max(0.,J*J-1))+GUARD)
    diameter=min(2*F,math.sqrt(2)*J)+GUARD
    _,proxy_hi,_=model.support(model.w)
    _,proxy_neg_hi,_=model.support(-model.w)
    return dict(whitened_occupancy_radius=J,
                residual_reference_radius=F,residual_diameter=diameter,
                proxy_span=max(0.,proxy_hi+proxy_neg_hi)+GUARD,
                proxy_reference_radius=max(0.,proxy_hi,proxy_neg_hi)+GUARD,
                occupancy_coordinate_upper=coordinate.tolist(),
                whitening_square_support_upper=float(square_upper),
                whitening_jensen_upper=float(jensen),
                residual_flow_upper=float(residual_flow),
                support_lp_calls_after_radii=model.support_lp_calls)


def tree_envelope(model, lower, upper):
    """Whole stochastic box class -> all stationary policy occupancy ratios."""
    Q=model.transitions; lower=np.asarray(lower); upper=np.asarray(upper)
    if (lower.shape!=Q.shape or upper.shape!=Q.shape or np.any(lower<0)
        or np.any(upper>1) or np.any(lower>Q) or np.any(Q>upper)
        or np.any(lower.sum(axis=1)>1) or np.any(upper.sum(axis=1)<1)):
        raise ValueError('Invalid stochastic envelope around nominal model')
    reset=(1-model.gamma)*model.initial[None,:]
    center=reset+model.gamma*Q
    low=reset+model.gamma*lower; high=reset+model.gamma*upper
    if np.any((center==0)&(high>0)):
        raise ValueError('A nominal-zero reset edge may appear; relative tree bound unavailable')
    at=center>0
    lr=float(np.min(low[at]/center[at])); ur=float(np.max(high[at]/center[at]))
    if lr<=0: raise ValueError('No positive common reset-edge lower ratio')
    lr=min(1.,lr); ur=max(1.,ur)
    logR=(model.ns-1)*(math.log(ur)-math.log(lr))
    R=math.exp(logR)
    # Exact maximum row L1 distance over box intersect simplex.
    max_l1=0.
    for i in range(len(Q)):
        for bits in itertools.product([False,True],repeat=model.ns):
            subset=np.array(bits,dtype=bool)
            positive=float(np.sum((upper[i]-Q[i])[subset]))
            negative=float(np.sum((Q[i]-lower[i])[~subset]))
            max_l1=max(max_l1,2*min(positive,negative))
    return dict(reset_edge_lower_ratio=lr,reset_edge_upper_ratio=ur,
                log_occupancy_ratio=logR,occupancy_lower_ratio=1/R,
                occupancy_upper_ratio=R,max_row_l1=max_l1,
                model_class='All stochastic kernels inside the coordinate envelope',
                shared_reset_support=True)


def relative_transfer(model, envelope, radii, ell, h):
    t=envelope['log_occupancy_ratio']
    sqrtR=math.exp(t/2); excess=math.expm1(t)
    k=math.expm1(t/2); rotation=2*math.sinh(t/2)
    J=radii['whitened_occupancy_radius']; F=radii['residual_reference_radius']
    A=radii['proxy_span']; As=radii['proxy_reference_radius']
    H=radii['residual_diameter']
    eg=2*excess*J; es=excess*(J+1)
    ag=sqrtR*eg+k*A
    bg=sqrtR*eg+k*H+rotation*A
    ac=sqrtR*es+k*As
    bc=sqrtR*es+k*F+rotation*As
    g,_=arc_support(ag,bg,ell,h); c,_=arc_support(ac,bc,ell,h)
    return dict(common_regret_error=g+GUARD,safety_error=c+GUARD,
                common_proxy_feature_error=ag+GUARD,common_residual_feature_error=bg+GUARD,
                safety_proxy_feature_error=ac+GUARD,safety_residual_feature_error=bc+GUARD,
                weighted_pair_displacement_error=eg,
                weighted_safety_displacement_error=es,
                log_occupancy_ratio=t,
                scope='Uniform over every stationary policy and every stochastic kernel in the supplied envelope')


def prepare_cover(model,ell,h,N,segments):
    Z,meta=make_scenarios(model,ell,h,N,segments)
    entries=[model.support(z) for z in Z]
    return Z,np.array([lo for lo,_,_ in entries]),np.array([hi for _,hi,_ in entries]),meta


def two_tolerance_certificate(model,cover,ell,h,eta,errors):
    """Actually execute loose lower and tight upper optimizations."""
    ag=errors['common_regret_error']; ac=errors['safety_error']
    tight=eta-ac; loose=eta+ac
    if tight<=2e-9:
        return dict(certified_safe=False,reason='Transfer exceeds available safety reserve')
    Z,Hlo,Hhi,meta=cover
    _,lower,loose_diag=master_lower(model,Z,Hlo,loose)
    mu,_,tight_diag=master_lower(model,Z,Hlo,tight)
    deployed,pi,repair=repair_safety(model,mu,ell,h,tight)
    nominal_safe=safety_loss(model,deployed,ell,h)['loss']
    sampled=max(0.,float(np.max(Hhi-Z@deployed)))
    costs=np.linalg.norm(model.B-(model.B@deployed)[:,None],axis=0)
    _,flow_radius,_=model.support(costs)
    white=np.diag(1/model.m)
    white_cost=np.linalg.norm(white-(deployed/model.m)[:,None],axis=0)
    _,white_radius,_=model.support(white_cost)
    U=model.residual_basis
    tau=float(np.linalg.norm((np.eye(model.n)-U@U.T)@model.T@model.K,ord=2))
    upper=(meta['angular_factor']*sampled+math.sqrt(1-ell*ell)*
           (meta['residual_loss']*flow_radius+tau*white_radius)+GUARD)
    true_lower=max(0.,lower-ag); true_upper=upper+ag
    actual_safe_upper=nominal_safe+ac
    assert actual_safe_upper<=eta+1e-12
    return dict(certified_safe=True,eta=eta,nominal_tight_tolerance=tight,
                nominal_loose_tolerance=loose,common_regret_transfer=ag,safety_transfer=ac,
                nominal_loose_lower=lower,nominal_returned_regret_upper=upper,
                true_same_eta_optimum_lower=true_lower,
                true_policy_regret_upper=true_upper,certified_excess=true_upper-true_lower,
                policy=pi.tolist(),nominal_deployed_occupancy=deployed.tolist(),
                nominal_safety_loss=nominal_safe,true_policy_safety_upper=actual_safe_upper,
                cover=meta,loose_master=loose_diag,tight_master=tight_diag,
                nominal_repair=repair,residual_flow_radius=flow_radius,
                numerical_subspace_omission=tau)
