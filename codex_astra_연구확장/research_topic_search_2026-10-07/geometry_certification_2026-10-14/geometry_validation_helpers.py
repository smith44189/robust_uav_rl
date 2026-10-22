"""Analytic two-state actual-policy occupancy and transition enclosures.

Public coeffs[k,s,a,next] use k=(constant,cos(theta),sin(theta)).
Analytic extrema are exact in real arithmetic. Declared float64 guards are
numerical safeguards, not a directed-rounding machine proof.
"""
from __future__ import annotations
import math
import numpy as np

BASE_GUARD = 2e-12


def _input(coeffs, lo, hi):
    C = np.asarray(coeffs, dtype=float)
    if C.shape != (3, 2, 2, 2) or not np.isfinite(C).all():
        raise ValueError('finite coeffs shape (3,2,2,2) required')
    lo, hi = float(lo), float(hi)
    if not np.isfinite([lo, hi]).all() or not -.1-1e-14 <= lo <= hi <= .1+1e-14:
        raise ValueError('require -.1 <= lo <= hi <= .1')
    return C, lo, hi


def _periodic_roots(base, period, lo, hi, slack=2e-13):
    first = math.ceil((lo-base-slack)/period)
    last = math.floor((hi-base+slack)/period)
    return [float(np.clip(base+k*period, lo, hi)) for k in range(first, last+1)]


def _distinct(points):
    result = []
    for point in sorted(points):
        if not result or abs(point-result[-1]) > 4e-14:
            result.append(float(point))
    return result


def _trig_extrema(a, b, c, lo, hi):
    points = [lo, hi]
    if abs(b)+abs(c) > 0.:
        points += _periodic_roots(math.atan2(c, b), math.pi, lo, hi)
    points = _distinct(points)
    values = np.asarray([a+b*math.cos(t)+c*math.sin(t) for t in points])
    return float(values.min()), float(values.max()), points


def transition_intervals(coeffs, lo, hi):
    """Componentwise range of P(theta); useful for outer flow constraints."""
    C, lo, hi = _input(coeffs, lo, hi)
    lower, upper = np.zeros((2, 2, 2)), np.zeros((2, 2, 2))
    points = {}
    guard = BASE_GUARD+64*np.finfo(float).eps*max(1., float(np.abs(C).sum(axis=0).max()))
    for index in np.ndindex(2, 2, 2):
        low, high, critical = _trig_extrema(*C[(slice(None),)+index], lo, hi)
        lower[index] = np.nextafter(low-guard, -np.inf)
        upper[index] = np.nextafter(high+guard, np.inf)
        points['_'.join(map(str,index))] = critical
    return dict(lower=lower.tolist(), upper=upper.tolist(), component_critical_points=points,
                numeric_guard=float(guard), interval=[lo,hi],
                extrema_method='endpoints and -b sin(theta)+c cos(theta)=0',
                formal_directed_rounding_proof=False)


def occupancy_interval(coeffs, pi, lo, hi, gamma=.8, rho=(.5,.5)):
    """Range of actual discounted state-1 occupancy and its policy endpoints.

    d1(theta)=( (1-gamma)rho1+gamma T01(theta) ) /
              ( 1-gamma(T11(theta)-T01(theta)) ).
    Quotient derivative roots solve A sin(theta)+B cos(theta)+C=0.
    The endpoints are feasible distributions for this stationary policy, but
    need not each be attained by a theta after outward numerical expansion.
    """
    C, lo, hi = _input(coeffs, lo, hi)
    pi, rho = np.asarray(pi,dtype=float), np.asarray(rho,dtype=float)
    gamma = float(gamma)
    if pi.shape != (2,2) or not np.isfinite(pi).all() or pi.min() < 0. \
            or np.max(abs(pi.sum(1)-1)) > 2e-12:
        raise ValueError('pi must be a stochastic (2,2) policy')
    if rho.shape != (2,) or not np.isfinite(rho).all() or rho.min() < 0. \
            or abs(float(rho.sum())-1) > 2e-12 or not 0. < gamma < 1.:
        raise ValueError('stochastic rho length 2 and 0<gamma<1 required')
    target = np.zeros((3,2,2)); target[0]=1.
    if np.max(abs(C.sum(axis=-1)-target)) > 2e-12:
        raise ValueError('transition coefficient rows must sum to (1,0,0)')
    outer = transition_intervals(C,lo,hi)
    if np.asarray(outer['lower']).min() < -1e-9 or np.asarray(outer['upper']).max() > 1+1e-9:
        raise ValueError('P(theta) must be stochastic throughout the interval')
    # Weighted probability of next-state 1 under the actual fixed policy.
    T = np.einsum('sa,ksa->ks',pi,C[:,:,:,1])
    N = gamma*T[:,0]; N[0] += (1-gamma)*rho[1]
    D = -gamma*(T[:,1]-T[:,0]); D[0] += 1.
    denominator_raw_lower, _, _ = _trig_extrema(*D,lo,hi)
    coefficient_scale = max(1.,float(np.abs(N).sum()+np.abs(D).sum()))
    denom_guard = BASE_GUARD+64*np.finfo(float).eps*coefficient_scale
    denominator_lower = denominator_raw_lower-denom_guard
    if denominator_lower <= 0.:
        raise ValueError('nonpositive outward denominator bound')
    A = N[0]*D[1]-N[1]*D[0]
    B = N[2]*D[0]-N[0]*D[2]
    K = N[2]*D[1]-N[1]*D[2]
    amplitude = float(np.hypot(A,B))
    points = [lo,hi]
    near_degenerate_derivative_allowance = 0.
    if amplitude > 1e-14*coefficient_scale**2:
        ratio = float(-K/amplitude)
        if abs(ratio) <= 1.+64*np.finfo(float).eps:
            angle = math.asin(float(np.clip(ratio,-1.,1.)))
            phase = math.atan2(B,A)
            points += _periodic_roots(angle-phase,2*math.pi,lo,hi)
            points += _periodic_roots(math.pi-angle-phase,2*math.pi,lo,hi)
    else:
        # A near-constant quotient need not have stable root coordinates.
        # Its entire possible variation is safely included in the guard.
        near_degenerate_derivative_allowance = (hi-lo)*(amplitude+abs(K))/denominator_lower**2
    points = _distinct(points)
    def value(theta):
        basis = np.asarray([1.,math.cos(theta),math.sin(theta)])
        return float((N@basis)/(D@basis))
    extrema = [value(theta) for theta in points]
    guard = BASE_GUARD+128*np.finfo(float).eps*coefficient_scale/denominator_lower**2 \
        +near_degenerate_derivative_allowance
    low = max(0.,float(np.nextafter(min(extrema)-guard,-np.inf)))
    high = min(1.,float(np.nextafter(max(extrema)+guard,np.inf)))
    endpoints = [np.r_[(1-d)*pi[0],d*pi[1]].tolist() for d in [low,high]]
    return dict(d1_lower=low,d1_upper=high,occupancy_endpoints=endpoints,
                critical_points=points,unexpanded_extrema=[float(min(extrema)),float(max(extrema))],
                numeric_guard=float(guard),denominator_lower=float(denominator_lower),
                numerator_coefficients=N.tolist(),denominator_coefficients=D.tolist(),
                derivative_numerator_coefficients=[float(A),float(B),float(K)],
                near_degenerate_derivative_allowance=float(near_degenerate_derivative_allowance),
                interval=[lo,hi],actual_stationary_policy_occupancy=True,
                endpoint_occurrences_not_claimed_after_numerical_expansion=True,
                formal_directed_rounding_proof=False)
