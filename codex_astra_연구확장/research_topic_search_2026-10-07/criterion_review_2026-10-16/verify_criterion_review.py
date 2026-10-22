"""Independent closed-form and full-policy LP checks of the external review.

No original experiment modules are imported or changed. No environment draws.
The same existing three-coordinate bandit is used throughout.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import sys

sys.dont_write_bytecode = True
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
SEARCH = ROOT.parent
mp.mp.dps = 80
SQRT2 = mp.sqrt(2)
CHECKS = 0


def check(condition):
    global CHECKS
    CHECKS += 1
    assert condition


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_snapshot():
    files = {}
    directories = {}
    for name in ['decision_criterion_validation_2026-10-15', 'common_regret_certificate_2026-10-15',
                 'paired_prior_certification_2026-10-16']:
        folder = SEARCH / name
        directories[name] = folder.stat().st_mtime_ns
        for p in sorted(folder.glob('*.md')):
            files[p.relative_to(SEARCH).as_posix()] = dict(sha256=sha(p), size=p.stat().st_size,
                                                        mtime_ns=p.stat().st_mtime_ns)
    return dict(files=files, root_directory_mtime_ns=directories)


def plus(r):
    return (3 * r + 4 * mp.sqrt(1 - r*r)) / 5


def minus(r):
    return (3 * r - 4 * mp.sqrt(1 - r*r)) / 5


def arc(A, B, lo, hi):
    if B == 0:
        r = hi if A >= 0 else lo
    elif A <= 0:
        r = lo
    else:
        r = min(hi, max(lo, A / mp.sqrt(A*A+B*B)))
    return A*r + B*mp.sqrt(1-r*r), r


def raw_reward_slopes(lo, hi, grid_size=2001):
    """Build all reward vectors, not the final two-slope regret expression."""
    q = np.asarray([.25, .25, .5]); D = np.sqrt(q)
    k = np.asarray([1., -1., 0.]) / np.sqrt(2)
    u = np.asarray([.5, .5, -1/np.sqrt(2)])
    v = .6*k + .8*u
    e = .8*k - .6*u
    rs = list(np.linspace(float(lo), float(hi), grid_size))
    for r in [.6, .8]:
        if float(lo) <= r <= float(hi):
            rs.append(r)
    rs = np.asarray(sorted(set(rs)))
    base = rs[:, None]*v
    residual = np.sqrt(1-rs*rs)[:, None]*e
    rewards = np.vstack([(base + residual)/D, (base - residual)/D])
    slopes = rewards @ np.asarray([.25, -.25, 0.])
    # Check original moment/correlation promises independently of optimization.
    check(float(np.max(abs(rewards @ q))) < 1e-14)
    check(float(np.max(abs((rewards*rewards) @ q - 1))) < 1e-14)
    check(float(np.max(abs(rewards @ (q*(v/D)) - np.tile(rs, 2)))) < 1e-14)
    return rs, slopes


def lp_optima(lo, hi, eta=None):
    rs, slopes = raw_reward_slopes(lo, hi)
    # Full comparator t' in [-1,1]: max_{t'} s*t' = |s|.
    A = np.c_[-slopes, -np.ones(len(slopes))]
    b = -abs(slopes)
    if eta is not None:
        A = np.vstack([A, np.c_[-slopes, np.zeros(len(slopes))]])
        b = np.r_[b, np.full(len(slopes), float(eta))]
    options = dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9)
    common = linprog([0., 1.], A_ub=A, b_ub=b, bounds=[(-1, 1), (0, None)],
                     method='highs', options=options)
    # Independent robust-value LP with u>=|t| and exact V_r on this bandit.
    a, bcoef = .6*rs/np.sqrt(2), .8*np.sqrt(1-rs*rs)/np.sqrt(2)
    Vr = np.maximum(0., a-bcoef)
    AR = np.vstack([np.c_[-a, bcoef, -np.ones(len(rs))], [[1., -1., 0.], [-1., -1., 0.]]])
    br = np.r_[-Vr, [0., 0.]]
    if eta is not None:
        AR = np.vstack([AR, np.c_[-slopes, np.zeros((len(slopes), 2))]])
        br = np.r_[br, np.full(len(slopes), float(eta))]
    robust = linprog([0., 0., 1.], A_ub=AR, b_ub=br, bounds=[(-1, 1), (0, 1), (0, None)],
                     method='highs', options=options)
    check(common.success and robust.success)
    return dict(common_t=float(common.x[0]), common_value=float(common.fun),
                robust_t=float(robust.x[0]), robust_value=float(robust.fun),
                exact_extrema_included_in_reward_grid=True)


def main():
    before = source_snapshot()
    write(ROOT / 'source_snapshot_before.json', before)
    lo = mp.mpf(5)/13; b = mp.mpf(33)/65
    tG = mp.mpf(16)/49; gG = 33/(49*SQRT2)
    table = []
    for hi in [mp.mpf(4)/5, mp.mpf(17)/20, mp.mpf(9)/10, mp.mpf(12)/13,
               mp.mpf(19)/20, mp.mpf(99)/100]:
        A = mp.mpf(0) if hi == mp.mpf(4)/5 else max(mp.mpf(0), minus(hi))
        tR = A/(A+b)
        actual_G = max(1-tR, b*(1+tR))/SQRT2
        lp = lp_optima(lo, hi)
        check(abs(lp['robust_t'] - float(tR)) < 2e-9)
        check(abs(lp['common_t'] - float(tG)) < 2e-9)
        check(abs(lp['common_value'] - float(gG)) < 2e-9)
        table.append(dict(h=float(hi), V_h=float(A/SQRT2), robust_optimal_t=float(tR),
            common_optimal_t=float(tG), common_optimum=float(gG),
            common_at_robust_optimum=float(actual_G),
            relative_excess_percent=0. if hi == mp.mpf(12)/13 else float(100*(actual_G/gG-1)),
            zero_tolerance_safe_set_is_reference_only=True, independent_LP=lp))
    # Exact equality omitted from the review's h table.
    check(sp.simplify((3*sp.Rational(12,13)-4*sp.sqrt(1-sp.Rational(12,13)**2))/5-sp.Rational(16,65)) == 0)
    check(sp.Rational(16,65)/(sp.Rational(16,65)+sp.Rational(33,65)) == sp.Rational(16,49))

    eta = mp.mpf(1)/50
    cap = 65*SQRT2*eta/33
    eta_limit = mp.mpf(528)/(3185*SQRT2)
    g_safe = (1-cap)/SQRT2
    safe_lo = -SQRT2*eta
    safe_lp = lp_optima(lo, mp.mpf(4)/5, eta)
    check(abs(safe_lp['common_t'] - float(cap)) < 2e-9)
    check(abs(safe_lp['common_value'] - float(g_safe)) < 2e-9)
    high_safe = mp.mpf(24)/25 * g_safe
    endpoints_safe = mp.mpf(63)/65 * g_safe  # cap < endpoint minimizer 5/16.
    check(cap < mp.mpf(5)/16 and eta < eta_limit)
    check(max(gG, high_safe) < g_safe and max(gG, endpoints_safe) < g_safe)
    positive = dict(eta=float(eta), safe_interval=[float(safe_lo), float(cap)],
        safe_common_optimum=float(g_safe), unrestricted_common_optimum=float(gG),
        mechanical_price_rhs=float(gG), high_endpoint_safe_value=float(high_safe),
        endpoint_only_safe_optimum=float(endpoints_safe),
        failure_holds_for_all_eta_in=[0., float(eta_limit)], upper_endpoint_excluded=True,
        independent_LP=safe_lp)
    check(sp.simplify(1/sp.sqrt(2)-65*sp.Rational(1,50)/33-(1-65*sp.sqrt(2)*sp.Rational(1,50)/33)/sp.sqrt(2)) == 0)

    # A bounded extension of the same bandit: symmetric small signed robust slopes.
    # Each member has V_h>0 and both criterion optima are eta=.01 safe.
    family = []
    for denominator in [100, 200, 1000, 10000, 100000, 1000000]:
        a = mp.mpf(1)/denominator; s = mp.sqrt(1-a*a)
        ell = (4*s-3*a)/5; hi = (4*s+3*a)/5
        P = (24*s+7*a)/25
        check(mp.mpf(3)/5 < ell < mp.mpf(4)/5 < hi < 1)
        check(abs(minus(ell)+a) < mp.mpf('1e-70'))
        check(abs(minus(hi)-a) < mp.mpf('1e-70'))
        check(abs(plus(ell)-P) < mp.mpf('1e-70') and P > 3*a)
        tr = mp.mpf(1)/2; tg = (P-a)/(P+a)
        GR = P/(2*SQRT2); GG = SQRT2*P*a/(P+a)
        ratio = (P+a)/(4*a)
        fixed_eta = mp.mpf(1)/100
        check(a/SQRT2 < fixed_eta)
        lp = lp_optima(ell, hi, fixed_eta)
        check(abs(lp['robust_t'] - .5) < 2e-8)
        check(abs(lp['common_t'] - float(tg)) < 2e-8)
        check(abs(lp['common_value'] - float(GG)) < 2e-9)
        check(abs(GR/GG-ratio) < mp.mpf('1e-65'))
        family.append(dict(a=f'1/{denominator}', ell=float(ell), h=float(hi), fixed_eta=.01,
            V_h=float(a/SQRT2), robust_optimal_t=.5, common_optimal_t=float(tg),
            common_at_robust_optimum=float(GR), common_optimum=float(GG),
            ratio=float(ratio), additive_excess=float(GR-GG), independent_LP=lp))

    # Construct explicit strip-dual multipliers, independent of the old solver.
    rng = np.random.default_rng(20261016)
    dual_errors = []
    regimes = {}
    for i in range(200):
        ell = mp.mpf(str(rng.uniform(.01,.8)))
        hi = ell + (1-ell)*mp.mpf(str(rng.uniform(.05,.95)))
        A = mp.mpf(str(rng.uniform(-3,3)))
        B = mp.mpf(0) if i % 13 == 0 else mp.mpf(str(rng.uniform(.001,3)))
        value, r = arc(A,B,ell,hi)
        lam = rho = mp.mpf(0)
        if r == hi:
            lam = max(mp.mpf(0), A-B*hi/mp.sqrt(1-hi*hi))
            regime = 'high'
        elif r == ell:
            rho = max(mp.mpf(0), B*ell/mp.sqrt(1-ell*ell)-A)
            regime = 'low'
        else:
            regime = 'interior'
        dual = hi*lam-ell*rho+mp.sqrt((A-lam+rho)**2+B*B)
        check(lam >= 0 and rho >= 0 and abs(dual-value) < mp.mpf('1e-70'))
        dual_errors.append(float(abs(dual-value)))
        regimes[regime] = regimes.get(regime,0)+1

    # Original endpoint-only safety failure at t=-1 and eta=.70.
    actual_loss = 1/SQRT2
    endpoint_loss = mp.mpf(63)/(65*SQRT2)
    check(endpoint_loss < mp.mpf('.70') < actual_loss)
    check((2*2+1)**3-(2*2-1)**3 == 98)  # cover count with d=3,N=2.
    check((2*3+1)**3-(2*3-1)**3 == 218) # the cited 218-point cover uses d=3,N=3.
    check(source_snapshot() == before)
    out = dict(status='passed', date='2026-10-16', check_count=CHECKS, precision_digits=80,
        h_extension_table=table, exact_optimum_coincidence_h='12/13',
        positive_eta_price_counterexample=positive, quantitative_ratio_family=family,
        family_limits=dict(ratio='infinity', robust_optimal_t='1/2', common_optimal_t='1',
                           additive_excess='12/(25*sqrt(2))', additive_excess_decimal=float(12/(25*SQRT2)),
                           fixed_eta='1/100', fixed_MDP_proxy_reference=True),
        strip_dual_200_cases=dict(seed=20261016, method='Explicit analytic KKT multipliers, not a new generic SOCP solve',
                                 maximum_high_precision_gap=max(dual_errors), regimes=regimes),
        endpoint_safety_failure=dict(t=-1., eta=.70, endpoint_max=float(endpoint_loss), actual_loss=float(actual_loss)),
        original_sources_unchanged=True, new_environment_observations=0,
        independent_full_policy_LP_solves=26,
        original_experiment_modules_imported=False,
        limits=['No replay of Claude scripts or its random MDP experiment; seed/model/count details were not supplied.',
                'No re-audit of ellipsoid characterization or weak NP-hardness proof in this review.',
                'No high-dimensional computation or real proxy task experiment.',
                'Same-bandit ratio corollary is not a publication-priority or importance certification.'])
    write(ROOT / 'verification_results.json', out)
    print(json.dumps({k:out[k] for k in ['status','check_count','h_extension_table','positive_eta_price_counterexample',
                                      'quantitative_ratio_family','strip_dual_200_cases']},indent=2), flush=True)


if __name__ == '__main__':
    main()
