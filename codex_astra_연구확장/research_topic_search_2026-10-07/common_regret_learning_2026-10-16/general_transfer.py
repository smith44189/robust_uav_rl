"""Conservative same-policy transfer for model-dependent raw reward moments.

Exact-arithmetic bounds, evaluated in float64; no outward-rounding claim.
Transition confidence is for fixed, predeclared per-row IID sample counts.
The true model and fitted center must satisfy the stated public class floors.
"""
from __future__ import annotations

import math
import numpy as np


def arc_support(A: float, B: float, ell: float, h: float):
    if not (0 < ell <= h < 1) or B < 0:
        raise ValueError("Require B >= 0 and 0 < ell <= h < 1")
    if B == 0:
        r = h if A >= 0 else ell
    elif A <= 0:
        r = ell
    else:
        r = float(np.clip(A / np.hypot(A, B), ell, h))
    return float(A*r + B*np.sqrt(1-r*r)), float(r)


def occupancy(transitions, states, initial, reference, gamma):
    """Normalized occupancy of a fixed stationary conditional policy."""
    P=np.asarray(transitions, dtype=float)
    states=np.asarray(states, dtype=int)
    initial=np.asarray(initial, dtype=float)
    pi=np.asarray(reference, dtype=float)
    if not 0 <= gamma < 1:
        raise ValueError("Invalid discount")
    if P.shape != (len(states),len(initial)) or pi.shape != states.shape:
        raise ValueError("Inconsistent state-action dimensions")
    if np.any(P < 0) or np.max(abs(P.sum(axis=1)-1)) > 1e-12:
        raise ValueError("Transition rows must be probability distributions")
    if np.any(initial < 0) or abs(initial.sum()-1) > 1e-12:
        raise ValueError("Initial distribution must be normalized")
    if np.any(pi < 0):
        raise ValueError("Policy probabilities must be nonnegative")
    Ppi=np.zeros((len(initial),len(initial)))
    for s in range(len(initial)):
        at=states == s
        if not np.any(at) or abs(pi[at].sum()-1)>1e-12:
            raise ValueError("Every state needs a normalized action distribution")
        Ppi[s]=pi[at] @ P[at]
    d=np.linalg.solve(np.eye(len(initial))-gamma*Ppi.T,(1-gamma)*initial)
    return d[states]*pi


def normalization(q, raw):
    q=np.asarray(q, dtype=float)
    raw=np.asarray(raw, dtype=float)
    if q.shape != raw.shape or np.any(q<=0) or abs(q.sum()-1)>1e-10:
        raise ValueError("Full-support normalized reference occupancy required")
    mean=float(q@raw)
    std=float(np.sqrt(q@((raw-mean)**2)))
    if not np.isfinite(std) or std<=0:
        raise ValueError("Raw proxy variance must be positive")
    w=(raw-mean)/std
    m=np.sqrt(q)
    v=m*w
    T=np.eye(len(q))-np.outer(m,m)-np.outer(v,v)
    return dict(q=q,raw_std=std,w=w,T=T,B=T/m[None,:])


def uniform_transfer_bound(max_row_l1, gamma, q_floor, raw_std_floor,
                           raw_range, ell, h):
    """Public class bound; both models must satisfy the same public floors.

    Initial distribution, gamma, action coordinates, reference policy, raw
    proxy and correlation interval are identical across the two models.
    The fitted model's class membership is an additional required condition.
    """
    numbers=np.array([max_row_l1,gamma,q_floor,raw_std_floor,raw_range,ell,h])
    if not np.all(np.isfinite(numbers)):
        raise ValueError("Finite inputs required")
    if not (0 <= max_row_l1 <= 2 and 0 <= gamma < 1 and 0 < q_floor < 1
            and raw_std_floor>0 and raw_range>0 and 0<ell<=h<1):
        raise ValueError("Invalid model class or transition radius")
    if raw_std_floor>raw_range/2+1e-12*raw_range:
        raise ValueError("Variance floor exceeds the maximum possible raw std")
    W=raw_range; beta=q_floor; sigma0=raw_std_floor
    d=min(2.,gamma*max_row_l1/(1-gamma))
    Lm=1/(2*np.sqrt(beta))
    Lf=W/2*(beta**-.5+1)
    Lv=Lf/sigma0+W*W/(4*sigma0*sigma0)
    LBq=1/(2*beta**1.5)+(Lm+Lv)/np.sqrt(beta)
    LA=W/sigma0+W**3/(4*sigma0**3)
    LB=np.sqrt(2)*(beta**-.5+LBq)
    coefficient,r=arc_support(LA,LB,ell,h)
    error=d*coefficient
    return dict(max_row_l1=float(max_row_l1),occupancy_l1_bound=float(d),
                common_regret_error=float(error),raw_safety_error=float(error),
                clipped_safety_error=float(error),proxy_feature_error=float(d*LA),
                residual_feature_error=float(d*LB),transfer_coefficient=float(coefficient),
                worst_coefficient_correlation=r,
                constants=dict(L_m=float(Lm),L_f=float(Lf),L_v=float(Lv),
                               L_Bq=float(LBq),L_A=float(LA),L_B=float(LB)),
                public_assumptions=dict(discount=float(gamma),q_floor=float(beta),
                                        raw_std_floor=float(sigma0),raw_range=float(W),
                                        correlation_interval=[float(ell),float(h)],
                                        fixed_initial_distribution=True,
                                        fixed_reference_policy=True,fixed_raw_proxy=True,
                                        all_action_coordinates_full_reference_support=True,
                                        true_model_and_estimate_belong_to_public_class=True))


def explicit_pair_bound(transitions_p,transitions_q,states,initial,reference,
                        raw,gamma,ell,h):
    """Sharper computable bound for this explicitly supplied model pair only."""
    P,Q=map(lambda x:np.asarray(x,dtype=float),(transitions_p,transitions_q))
    if P.shape!=Q.shape:
        raise ValueError("Common action coordinates and state dimensions required")
    qp=occupancy(P,states,initial,reference,gamma)
    qq=occupancy(Q,states,initial,reference,gamma)
    p,q=normalization(qp,raw),normalization(qq,raw)
    e=float(np.max(np.sum(abs(P-Q),axis=1)))
    d=min(2.,gamma*e/(1-gamma))
    W=float(np.ptp(raw))
    da=W*d/max(p['raw_std'],q['raw_std'])+W*abs(1/p['raw_std']-1/q['raw_std'])
    bp,bq=p['B'],q['B']
    db=np.sqrt(2)*(d*min(np.linalg.norm(bp,2),np.linalg.norm(bq,2))
                   +np.linalg.norm(bp-bq,2))
    error,r=arc_support(da,db,ell,h)
    return dict(max_row_l1=e,occupancy_l1_bound=float(d),
                reference_l1_distance=float(np.sum(abs(qp-qq))),
                q_min_pair=float(min(qp.min(),qq.min())),
                raw_std_min_pair=float(min(p['raw_std'],q['raw_std'])),
                raw_range=W,proxy_feature_error=float(da),
                residual_feature_error=float(db),common_regret_error=error,
                raw_safety_error=error,clipped_safety_error=error,
                worst_coefficient_correlation=r,
                scope='This explicit pair, not a confidence-set supremum')


def multinomial_l1_radius(row_counts,n_next_states,delta,fit_displacement=0.):
    """Fixed-look simultaneous row-L1 confidence by a subset Hoeffding union.

    For S>=2, P(||p_hat-p||_1>e) <= (2^S-2) exp(-m*e^2/2).
    Union over all action rows; no independence across rows is required.
    Within-row observations must be IID and counts fixed in advance. For K
    predeclared looks use per-look delta/K or another justified allocation.
    fit_displacement bounds the row-L1 distance of fitted Q from p_hat.
    """
    counts=np.atleast_1d(np.asarray(row_counts,dtype=float))
    if (len(counts)==0 or not np.all(np.isfinite(counts)) or np.any(counts<=0)
        or np.any(counts!=np.floor(counts)) or int(n_next_states)!=n_next_states
        or n_next_states<1 or not 0<delta<1 or not 0<=fit_displacement<=2):
        raise ValueError("Positive integer row counts, states and valid probability required")
    if n_next_states==1:
        per_row=np.zeros(len(counts))
    else:
        S=int(n_next_states)
        log_subsets=S*math.log(2)+math.log1p(-2.**(1-S))
        log_factor=math.log(len(counts))+log_subsets-math.log(delta)
        per_row=np.minimum(2.,np.sqrt(2*log_factor/counts))
    empirical=float(per_row.max())
    return dict(confidence=1-float(delta),per_row_sample_counts=counts.astype(int).tolist(),
                per_row_l1_radii=per_row.tolist(),empirical_center_row_l1_radius=empirical,
                fitted_center_displacement=float(fit_displacement),
                true_to_fitted_row_l1_radius=min(2.,empirical+float(fit_displacement)),
                scope='Fixed predeclared sample counts; IID within each row; not anytime',
                additional_condition='Fitted center and true model satisfy public class floors')


def same_eta_bracket(eta,regret_transfer,safety_transfer,loose_lower,
                     tight_upper,tight_safety_upper):
    """Transfer two known-model solves to the true full same-eta optimum.

    loose_lower: valid nominal optimum lower bound at eta+safety_transfer.
    tight_upper: nominal G upper bound for a returned policy whose nominal
      full-interval safety is <= eta-safety_transfer.
    No known-model optimization is performed by this helper.
    """
    vals=np.array([eta,regret_transfer,safety_transfer,loose_lower,tight_upper,
                   tight_safety_upper],dtype=float)
    if not np.all(np.isfinite(vals)) or eta<0 or regret_transfer<0 or safety_transfer<0:
        raise ValueError("Finite bounds and nonnegative tolerances required")
    tight=eta-safety_transfer
    if tight<0:
        raise ValueError("Transfer error exceeds safety budget; use baseline fallback or refine model")
    if tight_safety_upper>tight:
        raise ValueError("Returned nominal policy does not certify the tightened safety budget")
    lower=max(0.,float(loose_lower-regret_transfer))
    upper=float(tight_upper+regret_transfer)
    if upper<lower-1e-12:
        raise ValueError("Inconsistent transferred upper and lower certificates")
    return dict(true_safety_budget=float(eta),nominal_tight_budget=float(tight),
                nominal_loose_budget=float(eta+safety_transfer),
                true_policy_safety_upper=float(tight_safety_upper+safety_transfer),
                true_optimum_lower=lower,true_policy_regret_upper=upper,
                true_optimum_upper=upper,excess_regret_upper=float(upper-lower),
                comparator='Entire true-model eta-safe decision class; unrestricted inner comparator',
                condition='Simultaneous uniform transfer event and valid two nominal certificates')
