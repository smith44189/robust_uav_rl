"""Exact analytic reward oracle, with numerical LP outer optimization.

The comparator occupancies must contain ALL vertices of the occupancy polytope.
This is not a polynomial-size general MDP algorithm. No environment is sampled.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog


def arc_support(A: float, B: float, ell: float, h: float):
    """Maximize A*r+B*sqrt(1-r*r) analytically, B>=0, 0<ell<=h<1."""
    if not (0 < ell <= h < 1) or B < 0:
        raise ValueError("Require B>=0 and 0<ell<=h<1")
    if B == 0:
        r = h if A >= 0 else ell
    elif A <= 0:
        r = ell
    else:
        r = float(np.clip(A / np.hypot(A, B), ell, h))
    return float(A * r + B * np.sqrt(1-r*r)), r


def residual(z, q, w):
    m = np.sqrt(q)
    v = m * w
    return z - m * np.dot(m, z) - v * np.dot(v, z)


def common_oracle(mu, vertices, q, w, ell, h):
    """Full common-reward regret and an attainable reward/comparator witness."""
    mu, vertices, q, w = map(np.asarray, (mu, vertices, q, w))
    m, v = np.sqrt(q), np.sqrt(q)*w
    if np.any(q <= 0) or not np.isclose(q.sum(), 1):
        raise ValueError("q must be a positive probability vector")
    if abs(q@w) > 1e-9 or abs(q@(w*w)-1) > 1e-9:
        raise ValueError("w must have q mean zero and variance one")
    basis = null_space(np.stack([m, v]))
    if basis.shape[1] == 0:
        raise ValueError("Interior-correlation reward set is empty")
    best = None
    for j, nu in enumerate(vertices):
        z = (nu-mu)/m
        A = float(w@(nu-mu))
        d = residual(z, q, w)
        B = float(np.linalg.norm(d))
        value, r = arc_support(A, B, ell, h)
        if best is None or value > best['value']:
            direction = d/B if B > 1e-13 else basis[:, 0]
            reward = (r*v + np.sqrt(1-r*r)*direction)/m
            best = dict(value=value, correlation=r, vertex_index=j,
                        comparator=nu.copy(), reward=reward,
                        A=A, B=B)
    return best


def min_common_by_cuts(E, b, vertices, q, w, ell, h, tolerance=1e-10,
                       max_iterations=100):
    """LP cutting planes, with exact-form analytic separation over all vertices.

    LP objective supplies a floating-point lower bound; the complete oracle
    supplies an upper bound. These are numerical checks, not interval proofs.
    Reference-relative safety is NOT imposed by this routine.
    """
    q = np.asarray(q)
    cuts, history = [], []
    best_mu = q.copy()
    oracle = common_oracle(best_mu, vertices, q, w, ell, h)
    best_upper = oracle['value']
    objective = np.r_[np.zeros(len(q)), 1.0]
    for iteration in range(max_iterations):
        cuts.append((oracle['reward'], oracle['comparator']))
        rows = [np.r_[-Z, -1.] for Z, _ in cuts]
        rhs = [-float(Z@nu) for Z, nu in cuts]
        lp = linprog(objective, A_ub=np.asarray(rows), b_ub=np.asarray(rhs),
                     A_eq=np.column_stack([E, np.zeros(len(b))]), b_eq=b,
                     bounds=[(0, None)]*(len(q)+1), method='highs')
        if not lp.success:
            raise RuntimeError(lp.message)
        mu, lower = lp.x[:-1], float(lp.fun)
        oracle = common_oracle(mu, vertices, q, w, ell, h)
        if oracle['value'] < best_upper:
            best_upper, best_mu = oracle['value'], mu.copy()
        history.append(dict(iteration=iteration+1, lower=lower,
                            upper=float(best_upper), gap=best_upper-lower))
        if best_upper-lower <= tolerance:
            return dict(mu=best_mu, lower=lower, upper=float(best_upper),
                        gap=float(best_upper-lower), history=history)
    raise RuntimeError("No numerical gap closure within iteration cap")


def existing_bandit():
    """The full-policy bandit already used in the submission draft."""
    q = np.array([.25, .25, .5])
    k = np.array([1., -1., 0.])/np.sqrt(2)
    u = np.array([.5, .5, -1/np.sqrt(2)])
    v = .6*k + .8*u
    w = v/np.sqrt(q)
    E = np.array([[1., 1., 0.], [0., 0., 1.]])
    b = np.array([.5, .5])
    vertices = np.array([[.5, 0., .5], [0., .5, .5]])
    return q, w, E, b, vertices
