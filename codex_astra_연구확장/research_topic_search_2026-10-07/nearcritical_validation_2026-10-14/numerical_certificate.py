"""Guarded LP dual repairs for numerical robust-value enclosures.

These repairs produce explicitly checked dual inequalities for the stored LP.
They use float64 with outward guards, not directed-rounding proof arithmetic.
The minimization repair is specialized to discounted-flow epigraph LPs with
nonnegative variables and nonnegative objective coefficients.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog


def _magnitude_guard(base, *arrays):
    magnitude=1.
    for array in arrays:
        value=np.asarray(array,dtype=float)
        if value.size:magnitude+=float(np.max(np.abs(value)))
    return float(max(base,64*np.finfo(float).eps*magnitude))


def centered_support_plane(v,D,q,mu,r,inward=1e-10):
    """Global upper plane for r*v.z-sqrt(1-r^2)*||(I-vv')z||.

    The ball support vector is pushed inward. Its plane passes through q;
    adding the old tangent intercept after pushing inward would be invalid.
    """
    v=np.asarray(v,float);D=np.asarray(D,float);q=np.asarray(q,float)
    mu=np.asarray(mu,float);r=float(r)
    if np.any(D<=0) or not 0<=r<=1:raise ValueError('positive D and r in [0,1] required')
    H=np.eye(len(v))-np.outer(v,v)
    z=(mu-q)/D;perp=H@z;length=float(np.linalg.norm(perp))
    a=np.zeros_like(perp) if length<=1e-14 else perp/(length*(1+inward))
    anorm=float(np.linalg.norm(a))
    if anorm>1:a=a/(anorm*(1+inward))
    gradient=(r*v-np.sqrt(max(0.,1-r*r))*(H.T@a))/D
    offset=float(-gradient@q)
    return gradient,offset,{'support_norm':float(np.linalg.norm(a)),
                           'anchor_perpendicular_norm':length,
                           'inward_factor':inward,
                           'plane_anchor_gap':float(gradient@mu+offset-
                              (r*(v@z)-np.sqrt(max(0.,1-r*r))*length))}


def linear_max_upper(E,b,coef,guard=2e-8):
    """Upper bound on max coef.mu, E mu=b, mu>=0 via feasible LP dual."""
    E=np.asarray(E,float);b=np.asarray(b,float);coef=np.asarray(coef,float)
    if E.ndim!=2 or E.shape!=(len(b),len(coef)):raise ValueError('shape mismatch')
    load=E.sum(0)
    if np.min(load)<=0:raise ValueError('positive discounted-flow column sums required')
    solve=linprog(-coef,A_eq=E,b_eq=b,bounds=(0,None),method='highs')
    if solve.success and solve.eqlin.marginals is not None:
        dual=-np.asarray(solve.eqlin.marginals,float)
        primal=float(-solve.fun);fallback=False
    else:
        # A nonnegative constant potential always bounds any finite coefficient.
        dual=np.ones(len(b))*max(0.,float(np.max(coef)))/float(np.min(load))
        primal=None;fallback=True
    raw=float(b@dual)
    margin=_magnitude_guard(guard,E,coef,dual)
    before=float(max(0.,np.max(coef-E.T@dual)))
    shift=0.
    for _ in range(3):
        violation=float(max(0.,np.max(coef-E.T@dual)))
        step=(violation+margin)/float(np.min(load))
        dual=dual+step;shift+=step
        if np.max(coef-E.T@dual)<=0:break
    after=float(max(0.,np.max(coef-E.T@dual)))
    if after>margin:raise ArithmeticError('maximization dual repair failed')
    repaired=float(b@dual)
    return {'bound':repaired+margin,'solver_success':bool(solve.success),
            'solver_status':int(solve.status),'solver_message':str(solve.message),
            'fallback_constant_potential':fallback,'lp_primal_objective':primal,
            'raw_dual_objective':raw,'repaired_dual_objective':repaired,
            'dual_feasibility_violation_before':before,'dual_feasibility_violation_after':after,
            'repair_potential_shift':shift,'dual_potential':dual.tolist(),
            'guard':margin,'directed_rounding_or_exact_value_claim':False}


def linear_min_lower(c,A_ub,b_ub,A_eq,b_eq,guard=2e-8):
    """Lower dual bound for nonnegative discounted-flow epigraph variables.

    Flow columns have positive sums. Nonflow columns (e.g. t) have exactly
    zero equality coefficients. Inequality marginals are clipped to <=0;
    scaling makes their nonflow dual constraints feasible, and a downward
    equality-potential shift repairs all flow constraints simultaneously.
    """
    c=np.asarray(c,float);A=np.asarray(A_ub,float);rhs=np.asarray(b_ub,float)
    E=np.asarray(A_eq,float);b=np.asarray(b_eq,float)
    if A.shape!=(len(rhs),len(c)) or E.shape!=(len(b),len(c)):raise ValueError('shape mismatch')
    if np.min(c)<0:raise ValueError('nonnegative objective coefficients required')
    load=E.sum(0);flow=load>1e-14;nonflow=~flow
    if not np.any(flow):raise ValueError('discounted-flow columns required')
    if np.any(E[:,nonflow]!=0):raise ValueError('nonflow equality columns must be exactly zero')
    if np.any(load[flow]<=0):raise ValueError('positive flow column sums required')
    solve=linprog(c,A_ub=A,b_ub=rhs,A_eq=E,b_eq=b,bounds=(0,None),method='highs')
    if solve.success and solve.eqlin.marginals is not None and solve.ineqlin.marginals is not None:
        equality=np.asarray(solve.eqlin.marginals,float)
        inequality=np.minimum(np.asarray(solve.ineqlin.marginals,float),0.)
        primal=float(solve.fun);fallback=False
    else:
        # c>=0 and x>=0 give a universally valid zero lower objective bound.
        equality=np.zeros(len(b));inequality=np.zeros(len(rhs))
        primal=None;fallback=True
    raw=float(b@equality+rhs@inequality)
    margin=_magnitude_guard(guard,E,A,c,equality,inequality)
    scaling=1.
    if np.any(nonflow):
        nonflow_value=A[:,nonflow].T@inequality
        for value,cost in zip(nonflow_value,c[nonflow]):
            if value>cost:
                # With zero-cost auxiliary variables, scale to zero if needed.
                scaling=min(scaling,max(0.,float(cost))/float(value))
        if any(cost==0 and value>=-margin for value,cost in zip(nonflow_value,c[nonflow])):
            scaling=0.
        else:
            scaling=max(0.,scaling*(1-1e-10))
        inequality*=scaling
    before=float(max(0.,np.max(E.T@equality+A.T@inequality-c)))
    shift=0.
    for _ in range(3):
        violation=float(max(0.,np.max((E.T@equality+A.T@inequality-c)[flow])))
        step=(violation+margin)/float(np.min(load[flow]))
        equality=equality-step;shift+=step
        if np.max(E.T@equality+A.T@inequality-c)<=0:break
    residual=E.T@equality+A.T@inequality-c
    after=float(max(0.,np.max(residual)))
    if after>margin:raise ArithmeticError('minimization dual repair failed')
    repaired=float(b@equality+rhs@inequality)
    # Zero is also a valid bound because this LP has c>=0, x>=0.
    lower=max(0.,repaired-margin)
    return {'bound':lower,'solver_success':bool(solve.success),
            'solver_status':int(solve.status),'solver_message':str(solve.message),
            'fallback_zero_certificate':fallback,'lp_primal_objective':primal,
            'raw_dual_objective':raw,'repaired_dual_objective':repaired,
            'dual_feasibility_violation_before':before,'dual_feasibility_violation_after':after,
            'repair_potential_shift':shift,'inequality_dual_scaling':scaling,
            'equality_dual':equality.tolist(),'inequality_dual':inequality.tolist(),
            'guard':margin,'directed_rounding_or_exact_value_claim':False}
