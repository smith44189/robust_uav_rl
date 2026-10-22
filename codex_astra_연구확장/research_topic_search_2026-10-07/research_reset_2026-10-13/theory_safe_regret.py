"""Deterministic checks for the accompanying proved safe-regret statements.

No environment samples, policy training, prior source imports, or novelty claim.
Run this file directly to regenerate theory_safe_regret.json. The finite-menu
checks use exact rational endpoint arithmetic and analytic (not gridded)
continuum pair maxima. Numerical checks supplement the written proofs.
"""
from __future__ import annotations

from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import json
import math
import numpy as np


HERE = Path(__file__).resolve().parent
CHECKS = 0
MAX_ERROR = 0.0


def check(condition, label):
    global CHECKS
    CHECKS += 1
    if not bool(condition):
        raise AssertionError(label)


def close(actual, expected, label, tolerance=3e-11):
    global MAX_ERROR
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    MAX_ERROR = max(MAX_ERROR, error)
    check(error <= tolerance, (label, error, tolerance))


def pair_maximum(a, b, low, high):
    """max a*r+b*sqrt(1-r*r), including all possible interior maxima."""
    result = max(a * low + b * math.sqrt(max(0., 1-low*low)),
                 a * high + b * math.sqrt(max(0., 1-high*high)))
    if a > 0 and b > 0:
        stationary = a / math.hypot(a, b)
        if low <= stationary <= high:
            result = max(result, math.hypot(a, b))
    return result


def finite_menu_checks():
    # Each pair (r,s) is exactly on the nonnegative unit circle.
    rs = [(Q(0), Q(1)), (Q(3, 5), Q(4, 5)),
          (Q(4, 5), Q(3, 5)), (Q(24, 25), Q(7, 25)),
          (Q(1), Q(0))]
    intervals = [(rs[i], rs[j]) for i in range(5) for j in range(i+1, 5)]
    rng = np.random.default_rng(26101341)
    summaries = []
    for case in range(96):
        points = [(Q(0), Q(0))] + [
            (Q(int(a), 5), Q(int(b), 7))
            for a, b in zip(rng.integers(-12, 19, 9), rng.integers(0, 18, 9))]
        for (low, slow), (high, shigh) in intervals:
            fl = [low*x-slow*y for x, y in points]
            fh = [high*x-shigh*y for x, y in points]
            vl, vh = max(fl), max(fh)
            safe = [i for i, (x, y) in enumerate(points)
                    if (fl[i] >= 0 if low > 0 else y == 0 and x >= 0)]
            h = [max(vl-a, vh-b) for a, b in zip(fl, fh)]
            ts = min(h[i] for i in safe)
            t0 = min(h)
            mh_safe = max(fh[i] for i in safe)
            check(ts == max(t0, vh-mh_safe), 'exact rational safety price')
            regret = [max(pair_maximum(float(xn-x), float(y-yn),
                                      float(low), float(high))
                          for xn, yn in points) for x, y in points]
            close(min(regret[i] for i in safe), float(ts), 'safe endpoint optimum')
            for i in safe:
                if h[i] == ts:
                    close(regret[i], float(ts), 'every exact optimizer works')
                kappa = 1/math.cos((math.acos(float(low))-math.acos(float(high)))/2)
                check(regret[i]-float(ts) <= kappa*float(h[i]-ts)+3e-12,
                      'safe approximate endpoint certificate')
            if case == 0:
                summaries.append({'interval': [float(low), float(high)],
                                  'unconstrained_value': float(t0),
                                  'safe_value': float(ts),
                                  'price': float(ts-t0)})
    # Arbitrary unsafe decision subsets cannot inherit the endpoint result.
    # Candidate (0,1), sole alternative (1,0), interval [0,1].
    close(pair_maximum(1, 1, 0, 1), math.sqrt(2), 'non-upward-set counterexample')
    return {'menus': 96, 'intervals_each': len(intervals),
            'rational_endpoint_arithmetic': True,
            'continuum_evaluation': 'pair endpoints plus exact stationary maximum',
            'illustrative_first_menu': summaries}


def occupancy_geometry_checks():
    q = np.array([.25, .25, .5])
    rootq = np.sqrt(q)
    eflow = np.array([[1., 1., 0.], [0., 0., 1.]])
    bflow = np.array([.5, .5])
    tangent = np.array([1., -1., 0.])/math.sqrt(2)
    invariant = np.array([.5, .5, -1/math.sqrt(2)])
    _, singular, vh = np.linalg.svd(eflow * rootq[None, :], full_matrices=True)
    null = vh[len(singular):].T
    for c in [0., .2, .6, .9, 1.]:
        v = c*tangent + math.sqrt(max(0., 1-c*c))*invariant
        proxy = v/rootq
        projected = null @ (null.T @ v)
        close(projected, c*tangent, 'occupancy nullspace projection')
        close(q @ proxy, 0, 'normalized proxy mean')
        close(q @ (proxy*proxy), 1, 'normalized proxy variance')
        critical = math.sqrt(max(0., 1-c*c))
        for t in np.linspace(-1, 1, 101):
            mu = q + np.array([t/4, -t/4, 0])
            z = (mu-q)/rootq
            x = proxy @ mu
            y = np.linalg.norm(z-(v @ z)*v)
            close(eflow @ mu, bflow, 'actual contextual bandit flow')
            close(x, t*c/math.sqrt(2), 'actual proxy gain')
            close(y, abs(t)*critical/math.sqrt(2), 'actual residual norm')
            for r in [0., .2, .6, .8, .96, 1.]:
                s = math.sqrt(max(0., 1-r*r))
                f = r*x-s*y
                if 0 < r < critical and abs(t) > 1e-14:
                    check(f < 0, 'below-critical no nontrivial safe policy')
                if r > critical and t > 1e-14:
                    check(f > 0, 'above-critical positive improvement')
                if r > 0:
                    orpo = (x-s*np.linalg.norm(z))/r
                    check((f >= -1e-12) == (orpo >= -1e-12),
                          'ORPO same zero-safety feasible cone')
        # Exact trust-region radius <= forward nonnegativity radius.
        if c > 0:
            forward = projected/c
            tmax = min(-rootq[i]/forward[i] for i in range(3) if forward[i] < 0)
            for radius in [.1, .4, tmax]:
                for r in [0., .3, .8, .96, 1.]:
                    coeff = r*c-math.sqrt(max(0., 1-r*r))*critical
                    predicted = radius*max(0., coeff)
                    vals = []
                    for t in np.linspace(-radius, radius, 103):
                        z = t*forward
                        mu = q+rootq*z
                        check(np.min(mu) >= -1e-14, 'finite trust-region feasibility')
                        vals.append(r*(v @ z)-math.sqrt(max(0., 1-r*r)) *
                                    np.linalg.norm(z-(v @ z)*v))
                    # Include q explicitly (the 103 grid also includes it).
                    close(max(vals+[0.]), predicted, 'trust-region exact value')
    # Lower endpoint 0 alone is not enough when h>0.
    check(0*(-1)-1*0 == 0, 'r0 constraint accepts negative x at y0')
    check(.5*(-1)-math.sqrt(.75)*0 < 0, 'same policy unsafe at positive r')
    return {'environment': 'two equally likely contexts, action counts (2,1), gamma=0',
            'q': q.tolist(), 'E': eflow.tolist(), 'b': bflow.tolist(),
            'tested_projection_norms': [0., .2, .6, .9, 1.]}


def exact_price_instance():
    # Utilities multiplied by sqrt(2): x=(3/5)t, y=(4/5)|t|, -1<=t<=1.
    low, slow, high, shigh = Q(3, 5), Q(4, 5), Q(24, 25), Q(7, 25)
    a = -(low*Q(3, 5)-slow*Q(4, 5))
    b = high*Q(3, 5)-shigh*Q(4, 5)
    t = b/(a+b)
    unrestricted = a*b/(a+b)
    safe = b
    price = b*b/(a+b)
    check(t == Q(44, 79), 'rational unrestricted optimizer')
    check(unrestricted == Q(1540, 9875), 'rational unrestricted value')
    check(price == Q(1936, 9875), 'rational price')
    check(unrestricted+price == safe, 'price decomposition')
    # Lagrange multiplier for max F_h subject to F_l>=0.
    lagrange = b/a
    ar = high+lagrange*low
    bs = shigh+lagrange*slow
    close(float(ar)/math.hypot(float(ar), float(bs)), .8,
          'safe-high scalarization gives critical correlation')
    check(b-lagrange*a == 0, 'safe-high dual exact complementarity')
    ratio_family = []
    for ell in [.79, .799, .7999, .79999]:
        aa = math.sqrt(1-ell*ell)*.8-ell*.6
        bb = float(b)
        rr = 1+bb/aa
        ratio_family.append({'low': ell, 'safe_over_unconstrained': rr,
                             'safe_regret': bb/math.sqrt(2),
                             'unconstrained_regret': aa*bb/(aa+bb)/math.sqrt(2)})
    check(ratio_family[-1]['safe_over_unconstrained'] > 10000,
          'unbounded ratio approached within actual bandit family')
    return {'correlation_interval': [float(low), float(high)],
            'projection_norm': .6, 'critical_correlation': .8,
            'policy_parameter_unconstrained_exact': str(t),
            'safe_policy_parameter': 0,
            'scaled_by_sqrt2_exact': {'unrestricted_regret': str(unrestricted),
                                    'safe_regret': str(safe), 'price': str(price)},
            'unscaled_values': {'unrestricted_regret': float(unrestricted)/math.sqrt(2),
                                'safe_regret': float(safe)/math.sqrt(2),
                                'price': float(price)/math.sqrt(2)},
            'safe_high_dual_lambda': str(lagrange),
            'dual_tie_warning': 'At effective r=.8 every nonnegative ray point maximizes the scalarized value; only q is safe for the original lower endpoint .6.',
            'diverging_ratio_family': ratio_family,
            'critical_discontinuity': 'For fixed h=.96, safe regret equals F_h(t=1)>0 for every l<.8; at l=.8 it is zero.'}


def general_mdp_projection_checks():
    # Known 3-state/2-action algebra; this is not a sampled learning experiment.
    rng = np.random.default_rng(26101342)
    records = []
    for index in range(12):
        p = rng.dirichlet([2., 3., 4.], size=(3, 2))
        gamma = [.3, .7, .95][index % 3]
        initial = np.array([.5, .3, .2])
        trans_ref = p.mean(axis=1)
        d = np.linalg.solve(np.eye(3)-gamma*trans_ref.T, (1-gamma)*initial)
        q = np.repeat(d/2, 2)
        eflow = np.repeat(np.eye(3), 2, axis=1)-gamma*p.reshape(6, 3).T
        raw = np.sin(np.arange(6)+.37*index)
        centered = raw-q @ raw
        proxy = centered/math.sqrt(q @ (centered*centered))
        rootq = np.sqrt(q)
        v = rootq*proxy
        _, s, vh = np.linalg.svd(eflow*rootq[None, :], full_matrices=True)
        rank = int(np.sum(s > 1e-12))
        null = vh[rank:].T
        projected = null @ (null.T @ v)
        c = np.linalg.norm(projected)
        critical = math.sqrt(max(0., 1-c*c))
        close(eflow @ q, (1-gamma)*initial, 'reference discounted flow')
        close(eflow @ (rootq*projected), np.zeros(3), 'projected direction flow')
        close(np.dot(v-projected, projected), 0., 'orthogonal projection split')
        forward = projected/c
        tmax = min(-rootq[i]/forward[i] for i in range(6) if forward[i] < 0)
        radius = tmax*.45
        mu = q+radius*rootq*forward
        check(np.min(mu) > 0, 'strictly feasible finite projection step')
        close(eflow @ mu, (1-gamma)*initial, 'step discounted flow')
        x = proxy @ mu
        z = (mu-q)/rootq
        y = np.linalg.norm(z-(v @ z)*v)
        close(x, radius*c, 'general MDP exact projected gain')
        close(y, radius*critical, 'general MDP exact residual')
        for r in [critical/2, critical, (1+critical)/2]:
            f = r*x-math.sqrt(max(0., 1-r*r))*y
            if r < critical:
                check(f < 0, 'general MDP below threshold')
            elif r > critical:
                check(f > 0, 'general MDP above threshold')
            else:
                close(f, 0., 'general MDP at threshold')
        # Test arbitrary realizable policies against the global alignment bound.
        for _ in range(40):
            policy = rng.dirichlet([1., 1.], size=3)
            pp = np.einsum('sa,san->sn', policy, p)
            dd = np.linalg.solve(np.eye(3)-gamma*pp.T, (1-gamma)*initial)
            mm = (dd[:, None]*policy).reshape(-1)
            zz = (mm-q)/rootq
            xx = proxy @ mm
            yy = np.linalg.norm(zz-(v @ zz)*v)
            check(xx <= c*np.linalg.norm(zz)+1e-12, 'global gain angle bound')
            check(yy >= critical*np.linalg.norm(zz)-1e-12, 'global residual bound')
            rr = critical/2
            check(rr*xx-math.sqrt(1-rr*rr)*yy < 1e-12, 'global below-threshold exclusion')
        records.append({'gamma': gamma, 'projection_norm': float(c),
                        'critical_correlation': critical,
                        'safe_forward_whitened_radius': float(tmax)})
    return records


def sampled_td_residual_counterexample():
    """Exact joint-distribution enumeration, not generated transitions."""
    q = np.full(4, .25)
    proxy = np.array([1., 1., -1., -1.])
    records = []
    for gamma_q in [Q(1, 10), Q(1, 2), Q(9, 10), Q(99, 100)]:
        gamma = float(gamma_q)
        correct_design = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]]) - gamma/2
        phi = np.linalg.lstsq(np.sqrt(q)[:, None]*correct_design,
                             np.sqrt(q)*proxy, rcond=None)[0]
        correct = float(q @ ((proxy-correct_design @ phi)**2))
        design, targets = [], []
        for row in range(4):
            state = row//2
            for next_state in range(2):
                xx = np.zeros(2)
                xx[state] += 1
                xx[next_state] -= gamma
                design.append(xx)
                targets.append(proxy[row])
        design, targets = np.array(design), np.array(targets)
        naive_phi = np.linalg.lstsq(design, targets, rcond=None)[0]
        naive = float(np.mean((targets-design @ naive_phi)**2))
        exact = gamma_q**2/(1+gamma_q**2)
        close(correct, 0, 'correct conditional-mean projection residual')
        close(naive, float(exact), 'naive residual exact population value')
        close(naive_phi, np.array([1., -1.])/(1+gamma*gamma),
              'naive population minimizing potential')
        close(math.sqrt(1-naive), 1/math.sqrt(1+gamma*gamma),
              'false optimistic critical correlation')
        check(naive > 0, 'naive residual predicts nonexistent controllable reward')
        records.append({'gamma': gamma, 'true_c_squared': 0,
                        'naive_c_squared_exact': str(exact),
                        'naive_c_squared': naive, 'true_critical_correlation': 1,
                        'naive_critical_correlation': math.sqrt(1-naive)})
    return {'setting': 'Two states, two actions each; all next states uniform independently of state/action; initial uniform; q_i=.25; proxy=(1,1,-1,-1).',
            'identity': 'E[(w-phi_s+gamma phi_next)^2] = E[(w-phi_s+gamma E[phi_next|s,a])^2] + gamma^2 E Var(phi_next|s,a).',
            'interpretation': 'Population error persists at infinite sample size. The double-sampling/conditional-mean issue is classical; its implication here is a false claim that strict robust-safe improvement exists.',
            'records': records}


def main():
    menu = finite_menu_checks()
    occupancy = occupancy_geometry_checks()
    example = exact_price_instance()
    mdp = general_mdp_projection_checks()
    td_counterexample = sampled_td_residual_counterexample()
    output = {
        'date': '2026-10-13', 'status': 'passed', 'owner': '/root/hinf_evidence',
        'checks': CHECKS, 'maximum_absolute_error': MAX_ERROR,
        'scope': 'Known finite occupancy geometry and robust-value regret; not same-hidden-reward regret, learned-model guarantees, or a novelty claim.',
        'environment_sample_cost': 0, 'policy_training_updates': 0,
        'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'proof_note_sha256': sha256((HERE/'theory_safe_regret.md').read_bytes()).hexdigest(),
        'proved_statements': [
            'For l>0, all-r true-improvement safety is F_l>=0; l=0<h additionally requires x>=0.',
            'Every exact safe endpoint minimizer is an exact continuum minimizer against the unrestricted comparator.',
            'Safe continuum suboptimality <= sec((acos(l)-acos(h))/2) times safe endpoint suboptimality.',
            't_safe=max(t_unrestricted,V_h-max_safe F_h); the corresponding positive-part expression is the exact safety price.',
            'For full-support reference occupancy, strict safe improvement exists iff l>sqrt(1-||Proj_ker(E sqrt(q)) sqrt(q)proxy||^2).',
            'Below the nondegenerate threshold the safe set is only q; at the threshold it is a projected ray segment.',
            'A sufficiently small chi-square trust region has a closed-form whole value curve and safety-regret price.'
        ],
        'primary_overlap': {
            'ORPO_2025': 'https://arxiv.org/html/2403.03185v4#S5',
            'ORPO_A3': 'https://arxiv.org/html/2403.03185v4#A1.SS1.SSS3',
            'MaxMin_2026': 'https://arxiv.org/html/2604.12086',
            'STARC_2024': 'https://proceedings.iclr.cc/paper_files/paper/2024/file/20bd42d82998bc61732c00452228e814-Paper-Conference.pdf',
            'Goodhart_2024': 'https://proceedings.iclr.cc/paper_files/paper/2024/file/6ad68a54eaa8f9bf6ac698b02ec05048-Paper-Conference.pdf',
            'explicit_overlap': 'ORPO zero-safety cone is algebraically identical; Max-Min already bounds true improvement. This audit supplies structural derivations, not a claim that safety itself is new.'
        },
        'finite_menu_checks': menu, 'actual_bandit_geometry': occupancy,
        'exact_price_instance': example, 'general_known_mdp_checks': mdp,
        'sampled_td_residual_counterexample': td_counterexample,
        'remaining_research_obligations': [
            'Closest-prior audit of weighted projection/canonical reward geometry and safety-price characterization.',
            'A substantial algorithm or statistical theorem beyond direct known-model conic/projection corollaries.',
            'Any estimated-q/P method must quantify both feasibility and objective error; no such theorem is asserted here.'
        ]}
    (HERE/'theory_safe_regret.json').write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': output['status'], 'checks': CHECKS,
                      'maximum_absolute_error': MAX_ERROR,
                      'source_sha256': output['source_sha256']}, indent=2))


if __name__ == '__main__':
    main()
