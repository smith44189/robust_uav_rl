"""Finite model-based policy learning and numerical comparator enclosures."""
from __future__ import annotations
import itertools
import time
import numpy as np
from scipy.optimize import minimize
from numerical_certificate import centered_support_plane, linear_max_upper, linear_min_lower


def occupancy(P, pi, rho, gamma):
    T = np.einsum('sa,san->sn', pi, P)
    d = np.linalg.solve(np.eye(len(rho))-gamma*T.T, (1-gamma)*rho)
    return (d[:, None]*pi).ravel()


def geometry(P, raw, ref, rho, gamma):
    S, A, _ = P.shape
    q = occupancy(P, ref, rho, gamma)
    if q.min() <= 1e-12:
        raise ValueError('reference support')
    D = np.sqrt(q)
    sigma = np.sqrt(q@((raw-q@raw)**2))
    if sigma <= 1e-12:
        raise ValueError('proxy variance')
    v = D*(raw-q@raw)/sigma
    E = np.repeat(np.eye(S), A, axis=1)-gamma*P.reshape(S*A, S).T
    row, _ = np.linalg.qr((E*D[None, :]).T)
    proj = v-row@(row.T@v)
    c = np.linalg.norm(proj)
    if c <= 1e-10:
        raise ValueError('projected axis')
    u = proj/c
    tau = float(np.min(D[u < -1e-14]/(-u[u < -1e-14])))
    return {'P': P, 'q': q, 'D': D, 'sigma': float(sigma), 'v': v,
            'c': float(c), 's': float(np.sqrt(max(0., 1-c*c))), 'u': u,
            'tau': tau, 'E': E, 'b': (1-gamma)*rho, 'S': S, 'A': A,
            'rho': rho, 'gamma': gamma}


def policy(mu, S, A):
    x = np.maximum(mu, 0.).reshape(S, A)
    total = x.sum(1)
    result = np.ones((S, A))/A
    np.divide(x, total[:, None], out=result, where=total[:, None] > 1e-14)
    return result


def feasible_mu(ctx, mu):
    return occupancy(ctx['P'], policy(mu, ctx['S'], ctx['A']), ctx['rho'], ctx['gamma'])


def utilities(ctx, mu, r):
    r = np.atleast_1d(r)
    z = (mu-ctx['q'])/ctx['D']
    x = ctx['v']@z
    perp = z-x*ctx['v']
    y = np.linalg.norm(perp)
    f = r*x-np.sqrt(np.maximum(0., 1-r*r))*y
    # At zero norm, zero is a valid subgradient of the norm.
    grad = r[:, None]*ctx['v'][None, :]
    if y > 1e-12:
        grad = grad-np.sqrt(np.maximum(0., 1-r*r))[:, None]*perp[None, :]/y
    return f, grad/ctx['D'][None, :]


def minimum_utility(ctx, mu, ell, high):
    z = (mu-ctx['q'])/ctx['D']
    x = ctx['v']@z
    norm = np.linalg.norm(z)
    r = ell if x >= 0 or norm <= 1e-14 else float(np.clip(-x/norm, ell, high))
    return float(utilities(ctx, mu, [r])[0][0]), r


def max_ray(ctx, ell, eta=None):
    tau = ctx['tau']*(1-1e-12)
    mu = ctx['q']+ctx['D']*tau*ctx['u']
    if eta is not None:
        f = utilities(ctx, mu, [ell])[0][0]
        if f < -eta:
            tau *= eta/(-f)
            mu = ctx['q']+ctx['D']*tau*ctx['u']
    return policy(mu, ctx['S'], ctx['A'])


def value_grid(ctx, grid, enclose=False):
    """Concave primal solve; supporting-plane LP gives numerical upper values."""
    lower, upper, mus, diagnostics = [], [], [], []
    start = ctx['q'].copy()
    for r in grid:
        fun = lambda m: -utilities(ctx, m, [r])[0][0]
        jac = lambda m: -utilities(ctx, m, [r])[1][0]
        cons = {'type': 'eq', 'fun': lambda m: ctx['E']@m-ctx['b'],
                'jac': lambda m: ctx['E']}
        seeds = [start, ctx['q']+ctx['D']*ctx['tau']*.9*ctx['u']]
        best, best_value, best_solve = ctx['q'].copy(), 0., None
        for initial in seeds:
            solve = minimize(fun, initial, jac=jac, constraints=cons,
                             bounds=[(0., None)]*len(start), method='SLSQP',
                             options={'ftol': 2e-11, 'maxiter': 250})
            candidate = feasible_mu(ctx, solve.x)
            val = utilities(ctx, candidate, [r])[0][0]
            if val >= best_value:
                best, best_value, best_solve = candidate, float(val), solve
        start = best
        ub = best_value
        certificate = None
        if enclose:
            if r <= ctx['s']+1e-13:
                # Projection/Cauchy geometry proves no positive utility here.
                ub = 0.
                certificate = {'kind': 'projection_geometry', 'V_upper_before_guard': 0.}
            else:
                grad, offset, plane = centered_support_plane(ctx['v'],ctx['D'],ctx['q'],best,r)
                certificate = linear_max_upper(ctx['E'],ctx['b'],grad)
                certificate['plane'] = plane
                certificate['plane_offset'] = offset
                ub = float(offset+certificate['bound'])
            ub = max(ub, best_value)+2e-8
        lower.append(max(0., best_value)-2e-8 if enclose else max(0., best_value))
        upper.append(ub)
        mus.append(best)
        diagnostics.append({'success': bool(best_solve is not None and best_solve.success),
                            'flow_residual': float(np.max(abs(ctx['E']@best-ctx['b']))),
                            'value_bracket_width': float(ub-lower[-1]),
                            'upper_certificate': certificate})
    return np.asarray(lower), np.asarray(upper), np.asarray(mus), diagnostics


def regret_policy(ctx, grid, values, ell, eta):
    """Estimated finite-grid robust-value regret with an estimated safety margin."""
    n = len(ctx['q'])
    def fun(x): return x[-1]
    def jac(x): return np.r_[np.zeros(n), 1.]
    def ineq(x):
        f = utilities(ctx, x[:n], grid)[0]
        safe = utilities(ctx, x[:n], [ell])[0][0]
        return np.r_[x[-1]-values+f, eta+safe]
    def ineqjac(x):
        grad = utilities(ctx, x[:n], grid)[1]
        safeg = utilities(ctx, x[:n], [ell])[1]
        return np.vstack([np.c_[grad, np.ones(len(grid))], np.c_[safeg, np.zeros(1)]])
    def eq(x): return ctx['E']@x[:n]-ctx['b']
    def eqjac(x): return np.c_[ctx['E'], np.zeros(ctx['S'])]
    initial = np.r_[ctx['q'], max(values)+1e-8]
    solve = minimize(fun, initial, jac=jac, method='SLSQP', bounds=[(0., None)]*n+[(None, None)],
                     constraints=[{'type': 'eq', 'fun': eq, 'jac': eqjac},
                                  {'type': 'ineq', 'fun': ineq, 'jac': ineqjac}],
                     options={'ftol': 3e-11, 'maxiter': 400})
    mu = feasible_mu(ctx, solve.x[:n])
    safe, _ = minimum_utility(ctx, mu, ell, float(grid[-1]))
    if safe < -eta:
        # Homogeneity and reference feasibility repair only estimated-model safety.
        mu = ctx['q']+(mu-ctx['q'])*eta/(-safe)
    return mu, {'solver_success': bool(solve.success), 'iterations': int(solve.nit),
                'estimated_repair_fraction': float(np.linalg.norm(mu-ctx['q']) /
                       max(np.linalg.norm(feasible_mu(ctx, solve.x[:n])-ctx['q']), 1e-20)),
                'estimated_grid_objective': float(max(values-utilities(ctx, mu, grid)[0]))}


def comparator_lower_lp(ctx, grid, lower_values, ell, eta, anchor):
    """Relax convex epigraph and safety inequalities to supporting halfspaces."""
    planes = [centered_support_plane(ctx['v'],ctx['D'],ctx['q'],anchor,r) for r in grid]
    grad = np.asarray([p[0] for p in planes]); offsets=np.asarray([p[1] for p in planes])
    gs, offset_safe, _ = centered_support_plane(ctx['v'],ctx['D'],ctx['q'],anchor,ell)
    gs = gs[None,:]
    A = np.vstack([np.c_[-grad, -np.ones(len(grid))], np.c_[-gs, np.zeros(1)]])
    b = np.r_[-lower_values+offsets, eta+offset_safe]
    certificate = linear_min_lower(np.r_[np.zeros(len(anchor)),1.],A,b,
                                   np.c_[ctx['E'],np.zeros(ctx['S'])],ctx['b'])
    return certificate['bound'], certificate


def max_feasible_norm(ctx):
    # Convex norm maximization over an occupancy polytope occurs at a vertex.
    norms = []
    for actions in itertools.product(range(ctx['A']), repeat=ctx['S']):
        pi = np.eye(ctx['A'])[list(actions)]
        mu = occupancy(ctx['P'], pi, ctx['rho'], ctx['gamma'])
        norms.append(np.linalg.norm((mu-ctx['q'])/ctx['D']))
    return float(max(norms))+2e-8


def true_comparator(ctx, ell, high, eta, points):
    angle = np.linspace(np.arcsin(ell), np.arcsin(high), points)
    grid = np.sin(angle)
    vl, vu, _, diag = value_grid(ctx, grid, enclose=True)
    anchor, optdiag = regret_policy(ctx, grid, vl, ell, eta)
    lb, certificate = comparator_lower_lp(ctx, grid, vl, ell, eta, anchor)
    norm = max_feasible_norm(ctx)
    # A nearest grid node is at most half a gap away; deficits are 2Z-Lipschitz.
    allowance = norm*float(max(np.diff(angle)))
    ub = float(max(vu-utilities(ctx, anchor, grid)[0]))+allowance
    return {'grid': grid.tolist(), 'V_lower': vl.tolist(), 'V_upper': vu.tolist(),
            'optimum_lower': lb, 'optimum_upper': ub, 'optimum_anchor': anchor.tolist(),
            'angle_grid_continuum_allowance': allowance, 'max_feasible_whitening_norm': norm,
            'maximum_V_bracket_width': max(d['value_bracket_width'] for d in diag),
            'value_solver_failure_nodes': sum(not d['success'] for d in diag),
            'optimum_solver': optdiag, 'optimum_lower_certificate': certificate,
            'V_node_diagnostics': diag,
            'numerical_guard': 2e-8, 'exact_optimal_value_claimed': False}


def learn(empiricalP, public, cfg):
    """Inference takes only empirical transitions and public configuration."""
    begin = time.perf_counter()
    ref = np.asarray(public['reference_policy'])
    raw = np.asarray(public['raw_proxy'])
    rho = np.asarray(public['initial_distribution'])
    ctx = geometry(empiricalP, raw, ref, rho, cfg['gamma'])
    methods = {}
    t = time.perf_counter()
    methods['estimated_max_ray'] = max_ray(ctx, cfg['ell'])
    methods['estimated_scaled_ray'] = max_ray(ctx, cfg['ell'], cfg['eta']*.5)
    ray_time = time.perf_counter()-t
    t = time.perf_counter()
    grid = np.sin(np.linspace(np.arcsin(cfg['ell']), np.arcsin(cfg['high']), cfg['inference_grid_points']))
    values, _, _, diag = value_grid(ctx, grid)
    mu, solver = regret_policy(ctx, grid, values, cfg['ell'], cfg['eta']*.5)
    methods['estimated_constrained_regret'] = policy(mu, ctx['S'], ctx['A'])
    full_mu, full_solver = regret_policy(ctx, grid, values, cfg['ell'], cfg['eta'])
    methods['estimated_constrained_regret_full'] = policy(full_mu, ctx['S'], ctx['A'])
    optimize_time = time.perf_counter()-t
    return methods, {'total_seconds': time.perf_counter()-begin, 'ray_pair_seconds': ray_time,
                     'constrained_regret_seconds': optimize_time, 'regret_solver': solver,
                     'full_budget_regret_solver': full_solver,
                     'value_solver_failure_nodes': sum(not d['success'] for d in diag),
                     'estimated_critical': ctx['s'], 'estimated_reference_occupancy': ctx['q'].tolist()}
