"""Unknown-transition common-reward certificates for the declared one-row family.

The learner takes only a Bernoulli count, sample size, and public constants.
True p is used by the simulator and the separate audit, never by the learner.
All stationary randomized policies of this MDP are represented by u in [-1,1].
"""
from __future__ import annotations
import math
import numpy as np

GAMMA = .8
ELL = math.sqrt(3/8)
HIGH = .9
P_MIN, P_MAX = .4, .6
GUARD = 2e-11


def slopes(p):
    p = float(p)
    if not P_MIN-1e-12 <= p <= P_MAX+1e-12:
        raise ValueError('p outside the public model class')
    L = math.sqrt(GAMMA*p)
    D = 1-GAMMA*(1-p)**2
    c = math.sqrt(p/D)
    d = math.sqrt(1-p/D)
    if not ELL < c < HIGH:
        raise ValueError('Interior maximum formula requires ell<c(p)<h')
    minimum = L*(ELL*c-math.sqrt(1-ELL**2)*d)
    return L, max(0., -minimum), minimum, c


def regret(p, u):
    B, A, _, _ = slopes(p)
    return max(B*(1-u), A*(1+u))


def safety(p, u):
    B, _, minimum, _ = slopes(p)
    return max(0., -minimum*u, -B*u)


def two_slope_optimum(B, A, eta):
    """Exact full-policy optimum when B>=A>=0 and safety is A*u for u>=0."""
    if not (B > 0 and 0 <= A <= B and eta >= 0):
        raise ValueError('Invalid two-slope problem')
    u = (B-A)/(B+A)
    if A > 0:
        u = min(u, eta/A)
    u = min(1., max(0., u))
    return u, max(B*(1-u), A*(1+u))


def exact_optimum(p, eta):
    B, A, _, _ = slopes(p)
    return two_slope_optimum(B, A, eta)


def interval_certificate(lo, hi, eta):
    """Endpoint extrema are proved for B increasing and A nonincreasing.

    The lower problem combines optimistic coefficients; these need not occur
    at a single p. It is a relaxation, not a fictitious estimated true model.
    """
    if not (P_MIN <= lo <= hi <= P_MAX and eta > 0):
        raise ValueError('Invalid interval or safety tolerance')
    Blo, Ahi, _, _ = slopes(lo)
    Bhi, Alo, _, _ = slopes(hi)
    # Separate arithmetic guards from the statistical confidence radius.
    B_upper, A_upper = Bhi+GUARD, Ahi+GUARD
    B_lower, A_lower = max(1e-15, Blo-GUARD), max(0., Alo-GUARD)
    u, _ = two_slope_optimum(B_upper, A_upper, max(0., eta-GUARD))
    lower_u, lower_raw = two_slope_optimum(B_lower, A_lower, eta)
    upper = max(B_upper*(1-u), A_upper*(1+u))+GUARD
    lower = max(0., lower_raw-GUARD)
    return dict(policy_u=u, lower=lower, upper=upper,
                certified_gap=upper-lower,
                worst_case_safety_upper=A_upper*u+GUARD,
                coefficient_bounds=dict(B_lower=B_lower,B_upper=B_upper,
                                        A_lower=A_lower,A_upper=A_upper),
                optimistic_policy_u=lower_u)


def learn(count, n, eta, allocation):
    """No true-p, true-q, or realized reward oracle is accepted here."""
    if not (n > 0 and 0 <= count <= n and 0 < allocation < 1):
        raise ValueError('Invalid observation count or confidence allocation')
    empirical = count/n
    radius = math.sqrt(math.log(2/allocation)/(2*n))
    lo, hi = max(P_MIN, empirical-radius), min(P_MAX, empirical+radius)
    if lo > hi:
        # Confidence event can fail. Always return a defined safe fallback;
        # a noncoverage event does not create a theorem about performance.
        return dict(empirical=empirical,radius=radius,interval=None,
                    policy_u=0.,lower=0.,upper=math.sqrt(GAMMA*P_MAX),
                    certified_gap=math.sqrt(GAMMA*P_MAX),
                    worst_case_safety_upper=0.,empty_confidence_intersection=True)
    out = interval_certificate(lo,hi,eta)
    out.update(empirical=empirical,radius=radius,interval=[lo,hi],
               empty_confidence_intersection=False)
    return out


def occupancy(p, u):
    return np.array([1-GAMMA,GAMMA*p*(1-u)/2,
                     GAMMA*p*(1+u)/2,GAMMA*(1-p)])


def independent_geometry(p, u):
    """Four-coordinate raw Pearson computation, separate from scalar slopes."""
    q = occupancy(p,0.)
    raw = np.array([0.,-1.,1.,1.])
    w = (raw-q@raw)/math.sqrt(q@((raw-q@raw)**2))
    m = np.sqrt(q); v = m*w
    T = np.eye(4)-np.outer(m,m)-np.outer(v,v)
    mu = occupancy(p,u)
    def arc(a,b):
        r = ELL if a <= 0 else min(HIGH,max(ELL,a/math.hypot(a,b)))
        return a*r+b*math.sqrt(1-r*r)
    candidates=[]
    for end in [-1.,1.]:
        diff=occupancy(p,end)-mu
        candidates.append(arc(float(w@diff),float(np.linalg.norm(T@(diff/m)))))
    diff=q-mu
    c=max(0.,arc(float(w@diff),float(np.linalg.norm(T@(diff/m)))))
    return max(candidates),c
