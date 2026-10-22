"""Policy inference for one unknown-transition, bounded-reward MDP family.

Only observed root counts enter learners. Known family geometry is public.
Raw reward mean .5 and standard deviation .2 under the true reference q.
"""
from __future__ import annotations
import numpy as np

GAMMA=.8
LOW=np.sqrt(3/8)
HIGH=.9
SCALE=.2
P_MIN=.4
P_MAX=.6


def coefficients(p):
    p=np.asarray(p)
    D=1-GAMMA*(1-p)**2
    x=np.sqrt(GAMMA)*p/np.sqrt(D)
    y=np.sqrt(np.maximum(0.,GAMMA*p-x*x))
    low=SCALE*(LOW*x-np.sqrt(1-LOW*LOW)*y)
    high=SCALE*(HIGH*x-np.sqrt(1-HIGH*HIGH)*y)
    return low,high


def regret(p,u):
    a,b=coefficients(p)
    return np.maximum(np.maximum(a,0.)-a*u,b*(1-u))


def optimum(p,eta):
    a,b=coefficients(p);d=np.maximum(-a,0.)
    if np.ndim(p)==0:
        u=1. if d==0. else min(float(b/(b+d)),float(eta/d))
    else:
        u=np.minimum(b/(b+d),np.divide(eta,d,out=np.ones_like(d),where=d>0))
    return u,regret(p,u)


def confidence(successes,n,alpha):
    point=float(successes/n)
    radius=float(np.sqrt(np.log(2/alpha)/(2*n)))
    lo=max(P_MIN,point-radius);hi=min(P_MAX,point+radius)
    return point,radius,lo,hi


def choose(method,successes,n,eta,alpha,sharp_lipschitz=.208):
    """sharp_lipschitz=.208 is bounded reward L=1.04*.2, proved separately.

    A policy candidate and its worst-case safety value on the confidence set
    are returned. There is no true p, q or reward argument.
    """
    point,radius,lo,hi=confidence(successes,n,alpha)
    estimated=float(np.clip(point,P_MIN,P_MAX))
    if method=='reference' or lo>hi:
        u=0.
    elif method=='plugin_uncertified':
        u=float(optimum(estimated,eta)[0])
    elif method in ['point_tightening_global','point_tightening_sharp']:
        lip=1.04 if method=='point_tightening_global' else sharp_lipschitz
        allowance=eta-lip*radius
        u=0. if allowance<=0 else float(optimum(estimated,allowance)[0])
    elif method in ['ci_safe_point_objective','ci_minimax']:
        a_lo,b_hi=coefficients(np.asarray([lo,hi]))
        d=max(0.,-float(a_lo[0]))
        cap=1. if d==0 else min(1.,eta/d)
        if method=='ci_safe_point_objective':
            u=min(float(optimum(estimated,eta)[0]),cap)
        else:
            high=float(b_hi[1])
            u=min(high/(high+d),cap)
    else:
        raise ValueError(method)
    u=float(np.clip(u,0.,1.))
    # A tiny downward guard preserves positive-ray feasibility in float64.
    if method!='plugin_uncertified': u=max(0.,u-1e-12)
    worst=0. if lo>hi else float(coefficients(lo)[0]*u)
    return {'u':u,'p_point':point,'p_clipped':estimated,'radius':radius,
            'p_interval':[lo,hi], 'ci_empty':bool(lo>hi),
            'worst_improvement_on_ci':worst,
            'ci_safety_constraint_satisfied':bool(worst>=-eta-1e-12),
            'inference_uses_true_p_or_q':False}
