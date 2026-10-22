"""Focused deterministic validation of decision-criterion theorems.

Exact symbolic checks establish the displayed bandit identities. Analytic
oracles, attainable reward witnesses, scalar dual solves, and a cutting-plane
LP independently check the implementation. No transition observations.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import minimize

from criterion_core import (arc_support, common_oracle, existing_bandit,
                            min_common_by_cuts)


ROOT = Path(__file__).resolve().parent


def main():
    ell, h = sp.Rational(5, 13), sp.Rational(4, 5)
    c, d, L = sp.Rational(3, 5), sp.Rational(4, 5), 1/sp.sqrt(2)
    P = sp.simplify(c*c + d*sp.sqrt(1-c*c))
    M = sp.simplify(d*sp.sqrt(1-ell*ell)-c*ell)
    PE = max(c*ell+d*sp.sqrt(1-ell*ell), c*h+d*sp.sqrt(1-h*h))
    tG, tE = sp.simplify((P-M)/(P+M)), sp.simplify((PE-M)/(PE+M))
    g0, gS = sp.simplify(2*L*P*M/(P+M)), L*P
    endpoint_value = sp.simplify(2*L*PE*M/(PE+M))
    actual_at_endpoint = sp.simplify(L*P*(1-tE))
    identities = {
        'P': sp.simplify(P-1), 'M': sp.simplify(M-sp.Rational(33,65)),
        'PE': sp.simplify(PE-sp.Rational(63,65)),
        'tG': sp.simplify(tG-sp.Rational(16,49)),
        'tE': sp.simplify(tE-sp.Rational(5,16)),
        'g0': sp.simplify(g0-33/(49*sp.sqrt(2))),
        'actual_at_endpoint': sp.simplify(actual_at_endpoint-11/(16*sp.sqrt(2))),
        'price': sp.simplify(gS-g0-16/(49*sp.sqrt(2))),
        'endpoint_suboptimality': sp.simplify(actual_at_endpoint-g0-11/(784*sp.sqrt(2))),
    }
    assert all(x == 0 for x in identities.values())
    assert 0 < ell < c < h < 1
    assert gS > g0 and actual_at_endpoint > g0

    q, w, E, b, vertices = existing_bandit()
    witness_errors, value_errors, dominance_errors = [], [], []
    for t in [-1., 0., float(tE), float(tG), 1.]:
        mu = q + np.array([t/4, -t/4, 0.])
        out = common_oracle(mu, vertices, q, w, float(ell), float(h))
        expected = float(L)*max(1-t, float(M)*(1+t))
        value_errors.append(abs(out['value']-expected))
        Z = out['reward']
        witness_errors.extend([abs(q@Z), abs(q@(Z*Z)-1),
                               abs(q@(w*Z)-out['correlation']),
                               abs((out['comparator']-mu)@Z-out['value'])])
        for r in [float(ell), .6, float(h)]:
            x = float(w@mu)
            y = .8*abs(t)/np.sqrt(2)
            F = r*x-np.sqrt(1-r*r)*y
            # In this interval every robust-value benchmark is exactly zero.
            G = common_oracle(mu, vertices, q, w, r, r)['value']
            dominance_errors.append(max(0., -F-G))
    assert max(witness_errors+value_errors+dominance_errors) < 2e-12
    for vertex in vertices:
        assert np.max(np.abs(E@vertex-b)) < 1e-15

    cuts = min_common_by_cuts(E, b, vertices, q, w, float(ell), float(h))
    cut_t = float(2*(cuts['mu'][0]-cuts['mu'][1]))
    assert abs(cut_t-float(tG)) < 1e-9
    assert cuts['lower']-1e-9 <= float(g0) <= cuts['upper']+1e-9

    # Independently solve the disk-strip support dual (not the clipped arc).
    dual_cases = []
    for A, B in [(-2., .7), (0., .8), (.3, .4), (2., .1), (1., 0.), (-1., 0.)]:
        primal, r = arc_support(A, B, float(ell), float(h))
        def dual(lam):
            a, z = lam
            return float(h)*a-float(ell)*z+np.hypot(A-a+z, B)
        opt = minimize(dual, np.zeros(2), method='Powell',
                       bounds=[(0,None),(0,None)],
                       options={'xtol':1e-12, 'ftol':1e-12, 'maxiter':2000})
        err = abs(opt.fun-primal)
        assert opt.success and err < 2e-7, (A,B,opt.message,err)
        dual_cases.append(dict(A=A, B=B, r=r, primal=primal,
                               dual=float(opt.fun), absolute_error=err))

    # PARTITION instances: integer equality is the certificate, not float~=1.
    partition_cases = []
    for numbers in [[1,1], [1,2], [1,2,3], [1,2,4], [2,3,5], [2,3,6]]:
        C, m = 1+sum(numbers), len(numbers)+1
        D = m*(C*C+sum(a*a for a in numbers))
        signed_sums = [sum(s*a for s,a in zip(signs,numbers))
                       for signs in itertools.product([-1,1], repeat=len(numbers))]
        partition = 0 in signed_sums
        witnesses = []
        exact_equalities = []
        for signs in itertools.product([-1,1], repeat=m):
            T = C*signs[0]+sum(s*a for s,a in zip(signs[1:],numbers))
            assert T*T <= D
            value = (C*T+np.sqrt((D-C*C)*(D-T*T)))/D
            witnesses.append(float(value))
            if T == C:
                exact_equalities.append(list(signs))
        assert bool(exact_equalities) == partition
        if not partition:
            assert 1-max(witnesses) >= 1/(2*D)-1e-14
        partition_cases.append(dict(numbers=numbers,C=C,D=D,
                                    correlation_squared=f'{C*C}/{D}',
                                    partition=partition,
                                    integer_equality_witnesses=exact_equalities,
                                    regret_float=max(witnesses)))

    parent = ROOT.parent/'submission_draft_2026-10-15'
    manifest = json.loads((parent/'artifact_manifest.json').read_text(encoding='utf-8'))
    parent_matches = {name: hashlib.sha256((parent/name).read_bytes()).hexdigest() == sha
                      for name,sha in manifest['sha256'].items()}
    assert all(parent_matches.values()), parent_matches
    result = dict(
        status='passed', environment_observations=0, neural_training=False,
        symbolic_identities={k:str(v) for k,v in identities.items()},
        existing_bandit={
            'interval':['5/13','4/5'], 'true_policy':str(tG),
            'endpoint_policy':str(tE), 'common_optimum':float(g0),
            'endpoint_reported_optimum':float(endpoint_value),
            'true_regret_at_endpoint_policy':float(actual_at_endpoint),
            'safe_common_optimum':float(gS),
            'safe_endpoint_optimum':float(L*PE),
            'common_price_of_safety':float(gS-g0),
            'reference_robust_value_regret':0.,
            'worst_positive_correlation':'3/5'},
        numerical_witness_max_error=max(witness_errors),
        analytic_oracle_max_error=max(value_errors),
        numerical_cutting_plane={**cuts,'mu':cuts['mu'].tolist(),'policy_t':cut_t},
        strip_dual_cases=dual_cases, partition_cases=partition_cases,
        previous_draft_hashes_unchanged=parent_matches,
        scope='Analytic proofs plus exact symbolic and numerical implementation checks; no directed rounding, no runtime or sample-efficiency claim.')
    (ROOT/'validation_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','existing_bandit',
                     'numerical_witness_max_error','analytic_oracle_max_error']},indent=2))


if __name__ == '__main__':
    main()
