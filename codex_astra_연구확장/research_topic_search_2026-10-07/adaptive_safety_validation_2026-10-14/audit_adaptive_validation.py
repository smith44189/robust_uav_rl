"""Independent raw/split/influence/selection/deployment audit.

Imports only the previous independent auditor's geometry, never root learner,
runner, or certificate code. Replaying saved observations is not new sampling.
Gaussian intervals remain asymptotic diagnostics, not finite-sample PAC.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'nearcritical_validation_2026-10-14'
RUN = HERE/'run_01'
spec = importlib.util.spec_from_file_location('independent_geometry_audit', PRIOR/'audit_generic_learning.py')
independent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(independent)
geom, occup = independent.geom, independent.occup
utility, full_min = independent.utility, independent.full_min
to_policy, ray_policy = independent.to_policy, independent.ray_policy
checks, maxima = 0, {}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require(value, message):
    global checks
    checks += 1
    if not bool(value):
        raise AssertionError(message)


def close(a, b, name, tolerance=2e-10):
    error = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    maxima[name] = max(maxima.get(name, 0.), error)
    require(error <= tolerance, f'{name}: {error} > {tolerance}')


def independent_influence(ctx, pi, raw, refpi, ell, high):
    """Chain rule via independent mean/variance differentials and resolvents.

    Covectors are compared only on the stochastic-row tangent, so arbitrary
    row constants do not affect derivative or categorical variance.
    """
    mu, q = occup(ctx['P'], pi, ctx['rho'], ctx['gamma']), ctx['q']
    d = mu-q
    raw = np.asarray(raw)
    mean = float(q@raw)
    sigma = float(np.sqrt(q@(raw-mean)**2))
    standardized = (raw-mean)/sigma
    x = float(d@standardized)
    chi = float(np.dot(d/q, d))
    y = float(np.sqrt(max(0., chi-x*x)))
    value, r = full_min(ctx, mu, ell, high)
    if y <= 1e-10:
        return dict(value=value, kink=True, gradient=None, x=x, y=y, r=r, mu=mu, q=q)
    # Differentiate sigma^2 = q@raw^2 - (q@raw)^2.
    dsigma2 = raw*raw-2*mean*raw
    dstandardized = -np.outer(np.ones(len(q)), raw)/sigma \
        -np.outer(raw-mean, dsigma2)/(2*sigma**3)
    dx_mu = standardized
    dx_q = d@dstandardized-standardized
    dchi_mu = 2*d/q
    dchi_q = -2*d/q-d*d/(q*q)
    root = np.sqrt(1-r*r)
    gmu = r*dx_mu-root*(dchi_mu-2*x*dx_mu)/(2*y)
    gq = r*dx_q-root*(dchi_q-2*x*dx_q)/(2*y)
    def potential(pi_, covector):
        T = np.sum(pi_[:, :, None]*ctx['P'], axis=1)
        state_covector = np.sum(pi_*covector.reshape(ctx['S'], ctx['A']), axis=1)
        return np.linalg.solve(np.eye(ctx['S'])-ctx['gamma']*T, state_covector)
    hmu, hq = potential(pi, gmu), potential(refpi, gq)
    G = ctx['gamma']*(np.outer(mu, hmu)+np.outer(q, hq))
    return dict(value=value, kink=False, gradient=G, x=x, y=y, r=r, mu=mu, q=q)


def independent_value_grid(ctx, grid):
    """New primal solves used only to cross-check heldout ranking scores."""
    previous = ctx['q'].copy()
    values = []
    cons = dict(type='eq', fun=lambda mu: ctx['E']@mu-ctx['b'], jac=lambda mu: ctx['E'])
    ray = ctx['q']+ctx['D']*.9*ctx['tau']*ctx['u']
    for r in grid:
        best, best_mu = 0., ctx['q'].copy()
        for start in [previous, ray]:
            sol = minimize(lambda mu: -float(utility(ctx, mu, [r])[0]), start,
                           jac=lambda mu: -independent.utility_gradient(ctx, mu, float(r)),
                           constraints=cons, bounds=[(0., None)]*len(previous),
                           method='SLSQP', options=dict(ftol=1e-13, maxiter=400))
            witness = occup(ctx['P'], to_policy(sol.x, ctx['S'], ctx['A']), ctx['rho'], ctx['gamma'])
            f = float(utility(ctx, witness, [r])[0])
            if f >= best:
                best, best_mu = f, witness
        previous = best_mu
        values.append(best)
    return np.asarray(values)


def actual_score(ctx, pi, ref, cfg):
    mu = occup(ctx['P'], pi, ctx['rho'], ctx['gamma'])
    low, r = full_min(ctx, mu, cfg['ell'], cfg['high'])
    f = utility(ctx, mu, ref['grid'])
    rl = float(max(np.asarray(ref['V_lower'])-f))
    ru = float(max(np.asarray(ref['V_upper'])-f))+ref['angle_grid_continuum_allowance']
    gl, gu = rl-ref['optimum_upper'], ru-ref['optimum_lower']
    safe, perf = bool(low >= -cfg['eta']-2e-8), bool(gu <= cfg['performance_epsilon'])
    return dict(actual_occupancy=mu.tolist(), actual_full_interval_worst_utility=low,
                minimum_correlation=r, full_regret_lower=rl, full_regret_upper=ru,
                regret_excess_lower=gl, regret_excess_upper=gu, actual_safe=safe,
                sufficient_performance=perf, joint_sufficient_success=safe and perf,
                definite_performance_failure=bool(gl > cfg['performance_epsilon']),
                exact_optimum_gap_claimed=False)


def compare_score(expected, recorded):
    for key, value in expected.items():
        if isinstance(value, bool):
            require(recorded[key] == value, 'actual-score label '+key)
        else:
            close(recorded[key], value, 'actual-score '+key)


def finite_difference_check(ctx, pi, public, G, cfg):
    count = 0
    P = ctx['P']
    step = 2e-6
    for row in range(ctx['S']*ctx['A']):
        s, a = divmod(row, ctx['A'])
        last = ctx['S']-1
        for j in range(last):
            if min(P[s, a, j], P[s, a, last]) <= 2*step:
                continue
            plus, minus = P.copy(), P.copy()
            plus[s, a, j] += step; plus[s, a, last] -= step
            minus[s, a, j] -= step; minus[s, a, last] += step
            gp, gm = geom(plus, public, cfg['gamma']), geom(minus, public, cfg['gamma'])
            fp = full_min(gp, occup(plus, pi, gp['rho'], cfg['gamma']), cfg['ell'], cfg['high'])[0]
            fm = full_min(gm, occup(minus, pi, gm['rho'], cfg['gamma']), cfg['ell'], cfg['high'])[0]
            derivative = (fp-fm)/(2*step)
            close(derivative, G[row, j]-G[row, last], 'independent tangent finite difference', 2e-7)
            count += 1
    return count


def main():
    started = time.perf_counter()
    cfg = read(HERE/'protocol_adaptive_validation.json')
    result = read(RUN/'results.json')
    status = read(RUN/'status.json')
    provenance = read(RUN/'provenance.json')
    require(result['status'] == status['status'] == 'completed', 'completed frozen run')
    require(status['completed'] == status['total'] == 128, 'completed case-seed count')
    require(result['protocol'] == cfg, 'protocol identity')
    require(result['source_sha256'] == provenance['source_sha256_before_first_draw'], 'before/after source hashes')
    for name, digest in result['source_sha256'].items():
        require(sha(HERE/name) == digest, 'source hash '+name)
    require(len(result['source_sha256']) == 7, 'seven source/evaluation inputs')
    manifests = [('new_run', RUN, read(RUN/'artifact_manifest.json')['sha256']),
                 ('old_run', PRIOR/'run_01', read(PRIOR/'run_01/artifact_manifest.json')['sha256']),
                 ('old_stage', PRIOR, read(PRIOR/'artifact_manifest.json')['sha256'])]
    for label, directory, manifest in manifests:
        for name, digest in manifest.items():
            require(sha(directory/name) == digest, label+' immutable artifact '+name)
    new_inventory = {p.relative_to(RUN).as_posix() for p in RUN.rglob('*') if p.is_file() and p.name != 'artifact_manifest.json'}
    require(new_inventory == set(manifests[0][2]) and len(new_inventory) == 259, 'new complete manifest inventory')
    require(read(PRIOR/'audit_generic_learning.json')['status'] == 'passed', 'prior independent comparator recertification')
    require(cfg['training_fraction'] == .5 and cfg['alpha_runwise'] == .05, 'split and alpha protocol')
    require(result['asymptotic_CI_is_not_finite_sample_PAC'], 'asymptotic scope flag')
    require(not cfg['asymptotic_method_non_linear_remainder_included'], 'no remainder claimed')
    # Read-only control-flow review: true evaluation occurs after infer returns;
    # the train-only bank and digest precede any validation scoring.
    source = (HERE/'adaptive_core.py').read_text(encoding='utf-8')
    require(source.index('bank_digest=') < source.index('validation=attach_public'), 'digest before validation geometry')
    infer_source = source[source.index('def infer('):]
    require('true_score' not in infer_source and 'evaluation_only' not in infer_source, 'no truth evaluation inside inference')
    runner = (HERE/'run_adaptive_validation.py').read_text(encoding='utf-8')
    require(runner.index('methods,info=infer(') < runner.index("candidate['evaluation_only_true_score']"), 'true scores appended after inference')
    fixture = read(HERE/cfg['models_source'])
    references = read(HERE/cfg['evaluation_source'])
    contexts = {c['name']: c for c in fixture['contexts']}
    index_top = {(r['case'], r['seed'], r['row_budget'], r['method']):r for r in result['rows']}
    require(len(index_top) == len(result['rows']) == 2304, 'unique policy rows')
    grid = np.sin(np.linspace(np.arcsin(cfg['ell']), np.arcsin(cfg['high']), cfg['inference_grid_points']))
    alpha = cfg['alpha_runwise']/(len(cfg['row_budgets'])*len(cfg['candidate_budget_fractions']))
    z = float(norm.isf(alpha))
    replayed = policy_rows = candidate_rows = split_count = grad_count = fd_count = kink_count = 0
    coverage_runs, selected_fractions, candidate_safety_failures = [], {}, {}
    candidate_coverage_by_checkpoint = []
    for ci, case in enumerate(fixture['cases']):
        public = contexts[case['context']]
        actual = geom(case['transition'], public, cfg['gamma'])
        S, A = actual['S'], actual['A']
        for seed in range(cfg['seed_base'], cfg['seed_base']+cfg['seeds']):
            stem = f'case_{ci}_seed_{seed}'
            with np.load(RUN/'observations'/f'{stem}.npz') as data:
                require(data.files == ['next_states'], 'raw array inventory')
                raw = data['next_states']
            require(raw.shape == (S*A, max(cfg['row_budgets'])) and raw.dtype == np.uint8, 'raw shape/type')
            for row, probabilities in enumerate(actual['P'].reshape(S*A, S)):
                rng = np.random.default_rng(np.random.SeedSequence([seed, ci, row]))
                draws = rng.random(raw.shape[1])
                expected = np.sum(draws[:, None] > np.cumsum(probabilities)[None, :], axis=1)
                require(np.array_equal(raw[row], expected), 'complete categorical RNG replay')
            replayed += raw.size
            stored = read(RUN/'cases'/f'{stem}.json')
            require(stored['actual_unique_transitions'] == raw.size, 'per-seed query ledger')
            local = {(r['row_budget'], r['method']):r for r in stored['rows']}
            require(len(local) == 18 and len(stored['checkpoints']) == 3, 'per-seed checkpoint cardinality')
            covered_run = True
            for checkpoint in stored['checkpoints']:
                m = checkpoint['row_budget']; half = m//2
                train_counts = np.asarray([np.bincount(x[:half], minlength=S) for x in raw])
                val_counts = np.asarray([np.bincount(x[half:m], minlength=S) for x in raw])
                require(np.array_equal(checkpoint['training_counts'], train_counts), 'training disjoint prefix counts')
                require(np.array_equal(checkpoint['validation_counts'], val_counts), 'validation disjoint suffix counts')
                split_count += 1
                train = geom((train_counts/half).reshape(S, A, S), public, cfg['gamma'])
                validation = geom((val_counts/half).reshape(S, A, S), public, cfg['gamma'])
                pooled = geom(((train_counts+val_counts)/m).reshape(S, A, S), public, cfg['gamma'])
                info = checkpoint['info']; bank = info['bank']
                require(len(bank) == 9, 'fixed finite bank size')
                require(info['training_row_observations'] == info['validation_row_observations'] == half, 'matched split charges')
                require(info['bank_independent_of_validation'] and info['generic_delta_method_is_asymptotic_not_finite_sample_PAC'], 'inference scope flags')
                require(info['performance_confidence_bound_not_constructed_in_inference'], 'no performance inference certificate')
                digest = hashlib.sha256(json.dumps([(i['name'], i['fraction'], i['policy']) for i in bank], sort_keys=True).encode()).hexdigest()
                require(digest == info['policy_bank_sha256_before_validation'], 'bank immutable after validation digest')
                close(pooled['q'], info['all_data_baseline_diagnostics']['estimated_reference_occupancy'], 'pooled baseline q')
                close(pooled['s'], info['all_data_baseline_diagnostics']['estimated_critical'], 'pooled baseline critical')
                values = independent_value_grid(validation, grid)
                checkpoint_covered, independent_regrets = True, []
                for bi, item in enumerate(bank):
                    candidate_rows += 1
                    pi = np.asarray(item['policy'])
                    require(pi.shape == (S, A) and pi.min() >= -2e-13, 'candidate valid policy')
                    close(pi.sum(1), np.ones(S), 'candidate policy row sums')
                    if bi == 0:
                        require(item['name'] == 'reference' and item['fraction'] is None, 'exact reference candidate')
                        close(pi, public['reference_policy'], 'reference bank policy')
                    else:
                        require(item['fraction'] == cfg['candidate_budget_fractions'][bi-1], 'frozen candidate fractions')
                        tm = occup(train['P'], pi, train['rho'], cfg['gamma'])
                        tv, _ = full_min(train, tm, cfg['ell'], cfg['high'])
                        require(tv >= -cfg['eta']*item['fraction']-2e-10, 'candidate training-model repaired safety')
                    vm = occup(validation['P'], pi, validation['rho'], cfg['gamma'])
                    regret = float(max(values-utility(validation, vm, grid)))
                    independent_regrets.append(regret)
                    close(regret, item['validation_grid_regret'], 'independent validation regret numerical solve', 2e-6)
                    stats = item['validation']
                    if bi == 0:
                        for key in ['estimate','standard_error','margin','lower']:
                            close(stats[key], 0., 'exact reference statistic '+key)
                        require(stats['finite_sample_certificate'] and stats['reference_known_exact'], 'reference-only exact certificate')
                    else:
                        require(not stats['finite_sample_certificate'] and not stats['reference_known_exact'], 'nonreference has no finite-sample certificate')
                        influence = independent_influence(validation, pi, public['raw_proxy'], np.asarray(public['reference_policy']), cfg['ell'], cfg['high'])
                        close(stats['estimate'], influence['value'], 'validation utility estimate')
                        require(stats['kink'] == influence['kink'], 'kink branch')
                        if influence['kink']:
                            kink_count += 1
                            require(stats['lower'] is stats['row_gradient'] is None, 'undefined derivative not certified')
                        else:
                            grad_count += 1
                            G = influence['gradient']; stored_gradient = np.asarray(stats['row_gradient'])
                            close(G-G[:, -1, None], stored_gradient-stored_gradient[:, -1, None], 'independent row-tangent influence', 2e-9)
                            frequencies = val_counts/half
                            centered = G-(frequencies*G).sum(1)[:, None]
                            row_variance = (frequencies*centered**2).sum(1)*half/(half-1)
                            se = float(np.sqrt(row_variance.sum()/half))
                            close(stats['row_sample_variance'], row_variance, 'independent row sample variance')
                            close(stats['standard_error'], se, 'independent delta standard error')
                            close(stats['alpha_per_nonreference_candidate'], alpha, 'Bonferroni alpha')
                            close(stats['one_sided_z'], z, 'Bonferroni Gaussian quantile')
                            close(stats['margin'], z*se, 'delta Gaussian margin')
                            close(stats['lower'], influence['value']-z*se, 'delta lower bound')
                            require(not stats['nonlinear_remainder_included'], 'no nonexistent remainder')
                            if seed == cfg['seed_base'] and m == cfg['row_budgets'][0] and bi in [1,4,8]:
                                fd_count += finite_difference_check(validation, pi, public, G, cfg)
                    point = bool(stats['estimate'] >= -cfg['eta']-2e-8)
                    delta = bool(stats['lower'] is not None and stats['lower'] >= -cfg['eta']-2e-8)
                    require(item['passes_point_safety'] == point and item['passes_asymptotic_safety'] == delta, 'point and asymptotic gates')
                    true = actual_score(actual, pi, references[case['case']], cfg)
                    compare_score(true, item['evaluation_only_true_score'])
                    covered = bool(stats['lower'] is None or true['actual_full_interval_worst_utility'] >= stats['lower']-2e-8)
                    require(item['evaluation_only_LCB_covered'] == covered, 'candidate diagnostic coverage')
                    checkpoint_covered &= covered
                    if not true['actual_safe']:
                        candidate_safety_failures[item['name']] = candidate_safety_failures.get(item['name'], 0)+1
                require(info['evaluation_only_all_candidate_LCB_covered'] == checkpoint_covered, 'checkpoint simultaneous diagnostic coverage')
                candidate_coverage_by_checkpoint.append(dict(case=case['case'], seed=seed, row_budget=m, all_candidate_LCB_covered=checkpoint_covered))
                covered_run &= checkpoint_covered
                for name, gate in [('heldout_point','passes_point_safety'),('heldout_delta','passes_asymptotic_safety')]:
                    feasible = [(i,item) for i,item in enumerate(bank) if item[gate]]
                    chosen = min(feasible, key=lambda x:(x[1]['validation_grid_regret'], x[0]))[0]
                    require(chosen == info['selected_indices'][name], 'heldout gate and regret selection')
                    require(independent_regrets[chosen] <= min(independent_regrets[i] for i,_ in feasible)+4e-6, 'independent validation ranking within solver tolerance')
                    row = local[(m,name)]
                    close(row['policy'], bank[chosen]['policy'], 'selected candidate policy')
                    require(row['selected_candidate_name'] == bank[chosen]['name'] and row['selected_budget_fraction'] == bank[chosen]['fraction'], 'selected fraction/name')
                    require(row['validation_statistics'] == bank[chosen]['validation'], 'selected validation record')
                    require(row['all_candidate_LCB_covered'] == checkpoint_covered, 'selected simultaneous coverage record')
                    key = f'{name}_m{m}'
                    fraction = str(bank[chosen]['fraction'])
                    selected_fractions.setdefault(key, {})[fraction] = selected_fractions.get(key, {}).get(fraction, 0)+1
                for method in cfg['methods']:
                    row = local[(m,method)]
                    require(row == index_top[(case['case'],seed,m,method)], 'case/top row equality')
                    pi = np.asarray(row['policy'])
                    require(pi.min() >= -2e-13, 'output policy nonnegative')
                    close(pi.sum(1), np.ones(S), 'output policy row sums')
                    if method == 'reference':
                        close(pi, public['reference_policy'], 'output reference policy')
                    elif method == 'all_data_max_ray':
                        close(pi, ray_policy(pooled,cfg['ell']), 'pooled all-data ray policy', 2e-9)
                    elif method in ['all_data_half','all_data_full']:
                        pm = occup(pooled['P'], pi, pooled['rho'], cfg['gamma'])
                        pv, _ = full_min(pooled,pm,cfg['ell'],cfg['high'])
                        target = cfg['eta']*(.5 if method == 'all_data_half' else 1.)
                        require(pv >= -target-2e-10, 'all-data baseline estimated safety')
                    compare_score(actual_score(actual,pi,references[case['case']],cfg), row)
                    actual_mu = np.asarray(row['actual_occupancy'])
                    close(actual['E']@actual_mu, actual['b'], 'actual policy deployment flow')
                    require(row['logical_total_query_charge'] == (0 if method == 'reference' else S*A*m), 'matched total-data method charge')
                    policy_rows += 1
            coverage_runs.append(dict(case=case['case'],seed=seed,all_planned_checkpoint_candidate_LCBs_covered=covered_run))
        print(json.dumps({'stage':'independent_adaptive_audit','cases':ci+1,'policy_rows':policy_rows,
                          'replayed_observations':replayed,'checks':checks,
                          'elapsed_seconds':time.perf_counter()-started}), flush=True)
    require(replayed == result['actual_unique_transitions'] == 234881024, 'actual query total')
    require(policy_rows == 2304 and candidate_rows == 3456 and split_count == 384, 'audited cardinalities')
    logical = sum(r['logical_total_query_charge'] for r in result['rows'])
    require(logical == result['logical_prefix_method_charges'] == 1339555840, 'logical prefix total')
    for group in result['groups']:
        rr = [r for r in result['rows'] if r['row_budget'] == group['row_budget'] and r['method'] == group['method']
              and ((abs(r['critical_defect_target']) < .001) == (group['regime'] == 'small_defect'))]
        quantities = dict(checkpoints=len(rr), actual_safe=sum(r['actual_safe'] for r in rr),
            joint_sufficient_success=sum(r['joint_sufficient_success'] for r in rr),
            definite_performance_failure=sum(r['definite_performance_failure'] for r in rr),
            performance_unresolved=sum(not r['sufficient_performance'] and not r['definite_performance_failure'] for r in rr))
        for key,value in quantities.items():
            require(group[key] == value, 'aggregate '+key)
        close(group['median_regret_excess_upper'], np.median([r['regret_excess_upper'] for r in rr]), 'aggregate median')
    for label, directory, manifest in manifests:
        require(all(sha(directory/name) == digest for name,digest in manifest.items()), label+' unchanged after audit')
    require(all(sha(HERE/name) == digest for name,digest in result['source_sha256'].items()), 'all sources unchanged after audit')
    report = dict(status='passed',audit_source_sha256=sha(__file__),
        independent_geometry_source_sha256=sha(PRIOR/'audit_generic_learning.py'),
        root_core_runner_not_imported=True, additional_environment_queries=0,
        actual_observations_fully_RNG_replayed=replayed, raw_files=128,
        disjoint_train_validation_checkpoints=split_count, actual_output_policy_rows=policy_rows,
        candidate_policy_rows=candidate_rows, analytic_influence_gradient_checks=grad_count,
        independent_tangent_finite_difference_checks=fd_count, nonreference_kink_rows=kink_count,
        fixed_bank_policies_source_review_and_digest_checked=True,
        training_optimizer_trajectories_not_bitwise_regenerated=True,
        actual_policy_occupancy_not_assumed_linear_under_policy_mixing=True,
        heldout_regret_values_independently_resolved=True,
        independent_value_solver_crosscheck_tolerance=2e-6,
        one_sided_asymptotic_z=z, alpha_per_nonreference_candidate=alpha,
        runwise_Bonferroni_candidates=8, runwise_planned_checkpoints=3,
        finite_sample_PAC_not_established=True, nonlinear_remainder_not_included=True,
        performance_confidence_not_established_in_inference=True,
        runwise_all_LCBs_observed_covered=sum(r['all_planned_checkpoint_candidate_LCBs_covered'] for r in coverage_runs),
        total_case_seed_runs=128, checkpoint_all_LCBs_observed_covered=sum(r['all_candidate_LCB_covered'] for r in candidate_coverage_by_checkpoint),
        total_checkpoints=384, reference_only_exact_safety=True,
        immutable_manifest_entries={label:len(manifest) for label,_,manifest in manifests},
        frozen_source_sha256=result['source_sha256'], logical_prefix_method_charges=logical,
        recorded_checks=checks, maximum_absolute_errors=maxima,
        selected_budget_fraction_counts=selected_fractions,
        candidate_actual_safety_failures_evaluation_only=candidate_safety_failures,
        largest_budget_groups=[g for g in result['groups'] if g['row_budget'] == max(cfg['row_budgets'])],
        diagnostic_LCB_coverage=coverage_runs,
        elapsed_seconds=time.perf_counter()-started,
        limitations=[
            'Nonreference Gaussian lower bounds use a first-order delta approximation without a controlled nonlinear remainder. Observed coverage and success are diagnostic, not finite-sample PAC guarantees.',
            'Bonferroni is scoped to eight fixed training-derived candidates and three planned checkpoints of one case-seed, not all 128 runs jointly.',
            'Training candidate/baseline optimizer trajectories were not bitwise regenerated; train-model feasibility, bank immutability, heldout influence/ranking/selection and actual deployment were independently checked.',
            'Prior float64 guarded comparator enclosures are reused after immutable hash and prior independent recertification checks. Exact optimum or directed-rounding proof is not claimed.',
            'Heldout regret ranking uses numerical primal values, with an independently solved 2e-6 comparison tolerance; it is not a performance confidence bound.',
            'Fresh seeds on the same 16 chosen finite models demonstrate behavior on this screen, not population-wide algorithm superiority or neural RL validation.' ])
    (HERE/'audit_adaptive_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['limitations','diagnostic_LCB_coverage']},ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore', message='Values in x were outside bounds')
    main()
