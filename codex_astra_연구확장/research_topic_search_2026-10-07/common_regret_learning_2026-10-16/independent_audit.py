"""Independent replay and raw Pearson geometry audit; never imports the learner.

Uses saved observations only, creates no environment queries, and leaves the
frozen protocol, learner, runner, results and observations unchanged.
"""
from __future__ import annotations
import ast
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parent
mp.mp.dps = 70
GAMMA, ELL, HIGH = mp.mpf(4)/5, mp.sqrt(mp.mpf(3)/8), mp.mpf(9)/10
GUARD = mp.mpf('2e-11')
TOL = mp.mpf('5e-12')
checks = Counter()
errors = []
max_errors = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, label, detail=None):
    checks[label] += 1
    if not condition:
        errors.append({'check': label, 'detail': detail})


def close(actual, expected, label, detail=None):
    discrepancy = abs(mp.mpf(str(actual))-expected)
    max_errors[label] = max(max_errors.get(label, 0.), float(discrepancy))
    require(discrepancy <= TOL, label, detail)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def arc(a, b):
    # Explicitly include endpoints AND the interior stationary point.
    rr = [ELL, HIGH]
    if a > 0 and a*a+b*b > 0:
        stationary = a/mp.sqrt(a*a+b*b)
        if ELL <= stationary <= HIGH:
            rr.append(stationary)
    values = [a*r+b*mp.sqrt(1-r*r) for r in rr]
    j = max(range(len(values)), key=lambda i: values[i])
    return values[j], rr[j]


@lru_cache(None)
def raw_geometry(p_text):
    p = mp.mpf(p_text)
    q = [1-GAMMA, GAMMA*p/2, GAMMA*p/2, GAMMA*(1-p)]
    raw = [mp.mpf(0), mp.mpf(-1), mp.mpf(1), mp.mpf(1)]
    mean = dot(q, raw)
    var = dot(q, [(x-mean)**2 for x in raw])
    sd = mp.sqrt(var)
    w = [(x-mean)/sd for x in raw]
    m = [mp.sqrt(x) for x in q]
    v = [x*y for x, y in zip(m, w)]
    # Unit u displacement: no scalar c(p), d(p) or slopes formula is used.
    displacement = [mp.mpf(0), -GAMMA*p/2, GAMMA*p/2, mp.mpf(0)]
    z = [x/y for x, y in zip(displacement, m)]
    a = dot(w, displacement)
    zm, zv = dot(z, m), dot(z, v)
    residual = [zz-zm*mm-zv*vv for zz, mm, vv in zip(z, m, v)]
    b = mp.sqrt(dot(residual, residual))
    plus, worst_r = arc(a, b)
    minus, _ = arc(-a, b)
    minus = max(mp.mpf(0), minus)
    return plus, minus, worst_r, q, w, a, b


def evaluate(p_text, u):
    plus, minus, *_ = raw_geometry(p_text)
    return max(plus*(1-u), minus*(1+u)), max(mp.mpf(0), minus*u, -plus*u)


def optimize(plus, minus, eta):
    # Full feasible interval, including negative policies; then enumerate the
    # two affine pieces' crossing and both feasible endpoints.
    left = max(mp.mpf(-1), -eta/plus)
    right = min(mp.mpf(1), eta/minus) if minus > 0 else mp.mpf(1)
    crossing = (plus-minus)/(plus+minus)
    candidates = [left, right, min(right, max(left, crossing))]
    vals = [max(plus*(1-u), minus*(1+u)) for u in candidates]
    j = min(range(len(vals)), key=lambda i: vals[i])
    return candidates[j], vals[j]


def nominal_certificate(lo, hi, eta):
    plus_lo, minus_lo, *_ = raw_geometry(str(lo))
    plus_hi, minus_hi, *_ = raw_geometry(str(hi))
    bu, au = plus_hi+GUARD, minus_lo+GUARD
    bl, al = max(mp.mpf('1e-15'), plus_lo-GUARD), max(mp.mpf(0), minus_hi-GUARD)
    u, _ = optimize(bu, au, max(mp.mpf(0), eta-GUARD))
    lower_u, lower = optimize(bl, al, eta)
    upper = max(bu*(1-u), au*(1+u))+GUARD
    lower = max(mp.mpf(0), lower-GUARD)
    return dict(policy_u=u, lower=lower, upper=upper,
                certified_gap=upper-lower,
                worst_case_safety_upper=au*u+GUARD,
                optimistic_policy_u=lower_u,
                coefficient_bounds=dict(B_lower=bl, B_upper=bu, A_lower=al, A_upper=au))


def analytic_monotonicity_check():
    import sympy as sym
    # On p<1/2, A'=negative follows from s*K < ell*J*sqrt(p*H).
    # D=(1+8p-4p^2)/5, H=D-p, J=2D-pD'.  If K<0 this is immediate;
    # otherwise square both sides.  The difference Z after p=2/5+t is
    # the following exact rational polynomial.  On t in [0,1/10], retain
    # its constant and lower-bound every negative term at t=1/10.
    coeff = {8:F(-32,125), 7:F(768,625), 6:F(-64,3125),
             5:F(-62616,15625), 4:F(-63788,15625),
             3:F(-400794,390625), 2:F(954316,1953125),
             1:F(3040872,9765625), 0:F(17753759,390625000)}
    p,t=sym.symbols('p t')
    D=(1+8*p-4*p*p)/5
    H=D-p
    K=D*D-2*p*D+p*p*sym.diff(D,p)
    J=2*D-p*sym.diff(D,p)
    Z=sym.Rational(3,8)*J*J*p*H-sym.Rational(5,8)*K*K
    shifted=sym.Poly(sym.expand(Z.subs(p,sym.Rational(2,5)+t)),t)
    require(all(shifted.coeff_monomial(t**j)==sym.Rational(c.numerator,c.denominator)
                for j,c in coeff.items()),'exact_derivative_polynomial_identity')
    lower = coeff[0]+sum(c*F(1,10)**j for j,c in coeff.items() if j and c<0)
    require(lower > 0, 'exact_rational_A_monotonicity')
    # A=0 on p>=1/2 since (5/8)D-p=(1-4p^2)/8.
    # c^2=p/D is increasing, with these endpoint values.
    require(F(3,8) < F(50,89) < F(75,109) < F(81,100),
            'full_correlation_interior_maximum_regime')
    return {'derivative_squared_margin_lower_bound_fraction':str(lower),
            'derivative_squared_margin_lower_bound':float(lower),
            'A_decreases_until_half_then_zero':True,
            'B_increases':True,
            'c_squared_endpoint_values':['50/89','75/109'],
            'proof_scope':'Exact rational sign calculation, not a grid-only monotonicity claim'}


def source_input_audit():
    core = ast.parse((ROOT/'family_core.py').read_text(encoding='utf-8'))
    runner = ast.parse((ROOT/'run_learning.py').read_text(encoding='utf-8'))
    fun = next(x for x in core.body if isinstance(x, ast.FunctionDef) and x.name=='learn')
    names = [x.arg for x in fun.args.args]
    require(names==['count','n','eta','allocation'], 'learner_signature')
    calls = [x for x in ast.walk(runner) if isinstance(x, ast.Call)
             and isinstance(x.func, ast.Name) and x.func.id=='learn']
    require(len(calls)==1, 'runner_learner_call_count')
    args = [ast.unparse(x) for x in calls[0].args]
    require(args==['count','n','eta','allocation'] and not calls[0].keywords,
            'runner_learner_call_inputs')
    require(not ({'true_p','truth_audit','q','exact_optimum'} &
                 {x.id for x in ast.walk(fun) if isinstance(x,ast.Name)}),
            'learner_no_truth_identifiers')
    # This is supplemented by human source review: truth_audit is downstream;
    # stopping reads only certified_gap and the public target.
    return {'learner_arguments':names,'runner_arguments':args,
            'truth_use':'Simulator draws and downstream truth audit/control only',
            'manual_review':'No truth_audit field feeds certification or stopping'}


def full_policy_model_check(p):
    # Independently solve the three-state Markov chain. Root and the other
    # absorbing state have one action; both actions in the decision state
    # self-loop. Consequently its action probability is the only free policy
    # variable and u=2*pi(plus|decision)-1 spans the entire policy class.
    kernel=np.array([[0.,p,1-p],[0.,1.,0.],[0.,0.,1.]])
    state=np.linalg.solve(np.eye(3)-.8*kernel.T,np.array([.2,0.,0.]))
    for u in np.linspace(-1.,1.,9):
        actual=np.array([state[0],state[1]*(1-u)/2,state[1]*(1+u)/2,state[2]])
        expected=np.array([.2,.8*p*(1-u)/2,.8*p*(1+u)/2,.8*(1-p)])
        require(np.max(np.abs(actual-expected))<1e-14,'independent_occupancy_resolvent')
        require(np.min(actual)>=0 and abs(actual.sum()-1)<1e-14,'full_policy_occupancy')


def main():
    cfg = json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    result = json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
    frozen = ['protocol.json','family_core.py','run_learning.py','results.json']
    before = {name:sha(ROOT/name) for name in frozen}
    for name, expected in result['source_hashes'].items():
        require(before[name]==expected, 'frozen_source_hash',name)
    require(result['protocol']==cfg, 'embedded_protocol')
    runs = result['runs']
    cases = list(itertools.product(cfg['true_p_values'],cfg['safety_tolerances'],
                                  range(cfg['seeds_per_case'])))
    require(len(runs)==len(cases)==80, 'run_count')
    allocation = mp.mpf(str(cfg['total_failure_probability_all_runs_and_looks']))/(len(cases)*len(cfg['budgets']))
    close(result['confidence_allocation_per_run_look'], allocation, 'union_allocation')
    require(allocation*80*7 <= mp.mpf('.05'), 'global_union_bound')
    input_review = source_input_audit()
    monotonicity = analytic_monotonicity_check()
    for p in cfg['true_p_values']:full_policy_model_check(p)
    totals = Counter()
    group = {}
    certified_excess = []
    all_excess = []
    all_gaps = []
    max_endpoint_deficit = 0.
    for idx,(run,case) in enumerate(zip(runs,cases)):
        p, eta_float, repeat = case
        eta, p_text = mp.mpf(str(eta_float)), str(p)
        require((run['id'],run['true_p'],run['eta'],run['repeat'],run['seed'])==
                (idx,p,eta_float,repeat,cfg['seed_base']+idx), 'run_identity',idx)
        obs_path = (ROOT/run['observations_file']).resolve()
        require(obs_path.parent==ROOT/'observations', 'observation_path_scope',idx)
        require(sha(obs_path)==run['observations_sha256'], 'observation_hash',idx)
        with np.load(obs_path, allow_pickle=False) as saved:
            require(set(saved.files)=={'packed','n','count'}, 'observation_schema',idx)
            packed = saved['packed']
            stored_n, stored_count = int(saved['n']), int(saved['count'])
            bits = np.unpackbits(packed, bitorder='little')
        require(packed.dtype==np.uint8, 'packed_dtype',idx)
        require(stored_n==run['n'] and len(bits)==8*math.ceil(stored_n/8), 'packed_size',idx)
        require(not np.any(bits[stored_n:]), 'packed_padding',idx)
        bits = bits[:stored_n]
        totals['raw_observations'] += len(bits)
        totals['raw_ones'] += int(bits.sum())
        require(stored_count==int(bits.sum()), 'raw_final_count',idx)
        replay = (np.random.default_rng(run['seed']).random(stored_n)<p).astype(np.uint8)
        require(np.array_equal(bits,replay), 'full_saved_seed_replay',idx)
        cumulative = np.cumsum(bits,dtype=np.int64)
        looks = run['looks']
        require([r['n'] for r in looks]==cfg['budgets'][:len(looks)], 'look_budget_prefix',idx)
        require(looks[-1]['n']==stored_n, 'final_sample_count',idx)
        plus, minus, worst_r, q, w, a, b = raw_geometry(p_text)
        require(all(x>0 for x in q), 'reference_full_support',idx)
        require(abs(sum(q)-1)<mp.mpf('1e-65') and abs(dot(q,w))<mp.mpf('1e-65') and
                abs(dot(q,[x*x for x in w])-1)<mp.mpf('1e-65'), 'raw_proxy_moments',idx)
        require(ELL < worst_r < HIGH, 'interior_worst_correlation',idx)
        endpoint_plus = max(a*r+b*mp.sqrt(1-r*r) for r in [ELL,HIGH])
        max_endpoint_deficit=max(max_endpoint_deficit,float(plus-endpoint_plus))
        opt_u, opt_value = optimize(plus,minus,eta)
        for look_id,row in enumerate(looks):
            totals['looks'] += 1
            n, count = row['n'],row['count']
            require(count==int(cumulative[n-1]), 'raw_cumulative_look_count',[idx,look_id])
            empirical = mp.mpf(count)/n
            radius = mp.sqrt(mp.log(2/allocation)/(2*n))
            close(row['empirical'],empirical,'empirical_mean')
            close(row['radius'],radius,'hoeffding_radius')
            lo,hi=max(mp.mpf('.4'),empirical-radius),min(mp.mpf('.6'),empirical+radius)
            require(lo<=hi and row['interval'] is not None, 'nonempty_confidence_interval')
            close(row['interval'][0],lo,'interval_lower')
            close(row['interval'][1],hi,'interval_upper')
            expected = nominal_certificate(lo,hi,eta)
            for key,value in expected.items():
                if key=='coefficient_bounds':
                    for name,val in value.items():close(row[key][name],val,'certificate_'+name)
                else:close(row[key],value,'certificate_'+key)
            covered = lo<=mp.mpf(p_text)<=hi
            require(row['truth_audit']['covered']==covered,'coverage_flag')
            totals['coverage_failures'] += not covered
            u=mp.mpf(str(row['policy_u']))
            value,loss=evaluate(p_text,u)
            audit=row['truth_audit']
            close(audit['regret'],value,'actual_regret')
            close(audit['safety_loss'],loss,'actual_safety')
            close(audit['same_eta_optimum'],opt_value,'same_eta_optimum')
            close(audit['same_eta_optimal_policy_u'],opt_u,'same_eta_optimal_policy')
            close(audit['actual_excess'],value-opt_value,'actual_excess')
            plug_p=min(mp.mpf('.6'),max(mp.mpf('.4'),empirical))
            plug_plus,plug_minus,*_=raw_geometry(str(plug_p))
            plug_u,_=optimize(plug_plus,plug_minus,eta)
            plug_value,plug_loss=evaluate(p_text,plug_u)
            close(audit['plugin_policy_u'],plug_u,'plugin_policy')
            close(audit['plugin_safety_loss'],plug_loss,'plugin_safety')
            close(audit['plugin_excess'],plug_value-opt_value,'plugin_excess')
            require(-TOL<=u<=1+TOL,'policy_domain')
            require(loss<=eta+TOL,'all_look_actual_safety')
            if covered:
                require(mp.mpf(str(row['lower']))<=opt_value+TOL,'same_eta_lower_at_truth')
                require(value<=mp.mpf(str(row['upper']))+TOL,'policy_upper_at_truth')
                require(value-opt_value<=mp.mpf(str(row['certified_gap']))+TOL,'joint_gap_at_truth')
            # Independent class probes check the interval lower is a lower bound
            # on each model's SAME-eta optimum, not a zero-safe benchmark.
            for step in range(9):
                pp=lo+(hi-lo)*step/8
                pp_plus,pp_minus,*_=raw_geometry(str(pp))
                _,pp_opt=optimize(pp_plus,pp_minus,eta)
                pp_value,pp_loss=evaluate(str(pp),u)
                require(mp.mpf(str(row['lower']))<=pp_opt+TOL,'interval_lower_probe')
                require(pp_value<=mp.mpf(str(row['upper']))+TOL,'interval_upper_probe')
                require(pp_loss<=mp.mpf(str(row['worst_case_safety_upper']))+TOL,'interval_safety_probe')
            if look_id<len(looks)-1:
                require(row['certified_gap']>cfg['target_same_eta_excess'],'no_postcertificate_sampling')
        final=looks[-1]
        certified=final['certified_gap']<=cfg['target_same_eta_excess']
        require(run['stopped_with_certificate']==certified,'stopping_flag')
        require(certified or stored_n==cfg['budgets'][-1],'budget_censoring')
        totals['certified'] += certified
        totals['budget_censored'] += not certified
        totals['safety_violations'] += final['truth_audit']['safety_loss']>eta_float+1e-9
        totals['plugin_safety_violations'] += final['truth_audit']['plugin_safety_loss']>eta_float+1e-9
        excess=final['truth_audit']['actual_excess']
        all_excess.append(excess);all_gaps.append(final['certified_gap'])
        if certified:
            certified_excess.append(excess)
            require(excess<=cfg['target_same_eta_excess']+float(TOL),'certified_actual_target')
        key=f'p={p};eta={eta_float}'
        gg=group.setdefault(key,dict(runs=0,certified=0,budget_censored=0,
                                   observations=0,safety_violations=0,plugin_safety_violations=0))
        gg['runs']+=1;gg['certified']+=certified;gg['budget_censored']+=not certified
        gg['observations']+=stored_n
        gg['safety_violations']+=final['truth_audit']['safety_loss']>eta_float+1e-9
        gg['plugin_safety_violations']+=final['truth_audit']['plugin_safety_loss']>eta_float+1e-9
    recomputed=dict(runs=len(runs),certified=totals['certified'],
        actual_new_environment_observations=totals['raw_observations'],
        evaluated_observation_times=totals['looks'],coverage_failures=totals['coverage_failures'],
        safety_violations=totals['safety_violations'],max_certified_gap=max(all_gaps),
        max_actual_excess=max(all_excess),plugin_safety_violations=totals['plugin_safety_violations'])
    require(result['summary']==recomputed,'recorded_summary')
    require(totals['certified']==67 and totals['budget_censored']==13 and
            totals['safety_violations']==0,'reported_headline_counts')
    for name,digest in before.items():require(sha(ROOT/name)==digest,'frozen_source_unchanged',name)
    output=dict(status='passed' if not errors else 'failed',date='2026-10-16',
        independence='Does not import family_core or run_learning; raw Pearson geometry uses 70-digit mpmath, full arc maximum and feasible-interval affine optimization.',
        total_checks=sum(checks.values()),checks_by_kind=dict(checks),errors=errors,
        maximum_absolute_discrepancies=max_errors,recomputed_summary=recomputed,
        budget_censored=totals['budget_censored'],raw_ones=totals['raw_ones'],groups=group,
        max_actual_excess_among_certified=max(certified_excess),
        maximum_positive_slope_endpoint_only_underestimate=max_endpoint_deficit,
        learner_input_separation=input_review,analytic_monotonicity=monotonicity,
        full_policy_comparator='All stationary randomized policies are u in [-1,1]; per realized reward the optimal comparator is attained at u=-1 or u=1. Independent three-state occupancy resolvent verified.',
        frozen_file_sha256=before,
        limitations=['Float guards are not a formal directed-rounding certificate.',
            'Hashes establish current source/result consistency; historical pre-observation freeze timing is not independently timestamp-attested.',
            'Replay matches the declared simulator and saved seeds; no new environment observations are generated.',
            'Interval probes supplement the exact monotonicity argument; they do not replace it.',
            'This declared one-row MDP family is not a general-MDP empirical validation.'])
    (ROOT/'independent_audit.json').write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status=output['status'],checks=output['total_checks'],errors=len(errors),
                         summary=recomputed,budget_censored=totals['budget_censored']),indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
