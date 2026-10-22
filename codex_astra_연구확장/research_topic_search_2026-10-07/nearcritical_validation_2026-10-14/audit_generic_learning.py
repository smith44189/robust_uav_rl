"""Independent raw-data, actual-deployment, and numerical-enclosure audit.

Does not import the experiment core, runner, or certificate implementation.
RNG replay and population optimization are verification, not new queries.
All conclusions below use float64 checks, not directed-rounding proofs.
"""
from __future__ import annotations
import hashlib
import itertools
import json
from pathlib import Path
import time
import warnings
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
RUN = HERE / 'run_01'
checks = 0
maxima = {}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    global checks
    checks += 1
    if not bool(value):
        raise AssertionError(message)


def close(a, b, name, tolerance=2e-10):
    error = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    maxima[name] = max(maxima.get(name, 0.), error)
    require(error <= tolerance, f'{name}: error {error:.12g} > {tolerance}')


def occup(P, pi, rho, gamma):
    transition = np.sum(P*pi[:, :, None], axis=1)
    state = np.linalg.solve(np.eye(len(rho))-gamma*transition.T, (1-gamma)*rho)
    return (state[:, None]*pi).reshape(-1)


def to_policy(mu, S, A):
    rows = np.maximum(np.asarray(mu), 0.).reshape(S, A)
    totals = rows.sum(axis=1)
    pi = np.full((S, A), 1/A)
    for s, total in enumerate(totals):
        if total > 1e-14:
            pi[s] = rows[s]/total
    return pi


def geom(P, public, gamma):
    P = np.asarray(P, dtype=float)
    S, A, _ = P.shape
    ref = np.asarray(public['reference_policy'])
    rho = np.asarray(public['initial_distribution'])
    raw = np.asarray(public['raw_proxy'])
    q = occup(P, ref, rho, gamma)
    D = np.sqrt(q)
    sigma = np.sqrt(np.dot(q, (raw-np.dot(q, raw))**2))
    v = D*(raw-np.dot(q, raw))/sigma
    E = np.repeat(np.eye(S), A, axis=1)-gamma*P.reshape(S*A, S).T
    row_basis = np.linalg.qr((E*D).T)[0]
    projection = v-row_basis@row_basis.T@v
    c = float(np.linalg.norm(projection))
    u = projection/c
    tau = float(min(D[u < -1e-14]/(-u[u < -1e-14])))
    H = np.eye(S*A)-np.outer(v, v)
    return dict(P=P, S=S, A=A, q=q, D=D, sigma=float(sigma), v=v,
                E=E, b=(1-gamma)*rho, c=c, s=float(np.sqrt(max(0., 1-c*c))),
                u=u, tau=tau, H=H, rho=rho, gamma=gamma)


def utility(ctx, mu, r):
    r = np.atleast_1d(r)
    z = (mu-ctx['q'])/ctx['D']
    x = ctx['v']@z
    perp = ctx['H']@z
    return r*x-np.sqrt(np.maximum(0., 1-r*r))*np.linalg.norm(perp)


def utility_gradient(ctx, mu, r):
    z = (mu-ctx['q'])/ctx['D']
    perp = ctx['H']@z
    norm = np.linalg.norm(perp)
    a = perp/norm if norm > 1e-14 else np.zeros_like(z)
    return (r*ctx['v']-np.sqrt(1-r*r)*ctx['H'].T@a)/ctx['D']


def full_min(ctx, mu, ell, high):
    z = (mu-ctx['q'])/ctx['D']
    x = float(ctx['v']@z)
    y = float(np.linalg.norm(ctx['H']@z))
    norm = np.hypot(x, y)
    stationary = float(np.clip(-x/norm, ell, high)) if x < 0 and norm > 1e-14 else ell
    candidates = [(float(utility(ctx, mu, [r])[0]), r) for r in [ell, high, stationary]]
    return min(candidates, key=lambda t: t[0])


def ray_policy(ctx, ell, eta=None):
    t = ctx['tau']*(1-1e-12)
    mu = ctx['q']+ctx['D']*t*ctx['u']
    if eta is not None:
        f = float(utility(ctx, mu, [ell])[0])
        if f < -eta:
            t *= eta/(-f)
            mu = ctx['q']+ctx['D']*t*ctx['u']
    return to_policy(mu, ctx['S'], ctx['A'])


def support(ctx, anchor, r):
    perp = ctx['H']@((anchor-ctx['q'])/ctx['D'])
    norm = np.linalg.norm(perp)
    a = perp/(norm*(1+1e-10)) if norm > 1e-14 else np.zeros_like(perp)
    g = (r*ctx['v']-np.sqrt(1-r*r)*ctx['H'].T@a)/ctx['D']
    return g, float(-g@ctx['q'])


def feasible_candidate(ctx, proposed):
    return occup(ctx['P'], to_policy(proposed, ctx['S'], ctx['A']), ctx['rho'], ctx['gamma'])


def independent_primal(ctx, r, previous, published_lower):
    if published_lower <= 0.:
        return ctx['q'].copy(), 0., 0
    cons = dict(type='eq', fun=lambda mu: ctx['E']@mu-ctx['b'], jac=lambda mu: ctx['E'])
    ray = ctx['q']+ctx['D']*ctx['tau']*.9*ctx['u']
    best_mu, best = ctx['q'].copy(), 0.
    attempts = 0
    seeds = [previous, ray, (previous+ray)/2]
    for start in seeds:
        attempts += 1
        sol = minimize(lambda mu: -float(utility(ctx, mu, [r])[0]), start,
                       jac=lambda mu: -utility_gradient(ctx, mu, r),
                       constraints=cons, bounds=[(0., None)]*len(start), method='SLSQP',
                       options=dict(ftol=1e-13, maxiter=400))
        mu = feasible_candidate(ctx, sol.x)
        f = float(utility(ctx, mu, [r])[0])
        if f > best:
            best_mu, best = mu, f
        if best >= published_lower+1e-10:
            break
    return best_mu, best, attempts


def recover_upper_support(ctx, r, published_upper, diagnostic):
    cert = diagnostic['upper_certificate']
    if cert.get('kind') == 'projection_geometry':
        # For z in the flow tangent, x <= c||z|| and ||Hz|| >= s||z||.
        coefficient = r*ctx['c']-np.sqrt(1-r*r)*ctx['s']
        bound = ctx['Z']*max(0., coefficient)
        require(bound <= published_upper+2e-12, 'projection V upper')
        return dict(kind='projection_geometry', independent_upper=bound)
    phi = np.asarray(cert['dual_potential'])
    root = np.sqrt(1-r*r)
    lower = (r*ctx['v']-ctx['D']*(ctx['E'].T@phi))/root
    # The stored potential need not identify the original support. Recover any
    # norm-ball support compatible with it, then explicitly recheck duality.
    M = np.vstack([ctx['v'], ctx['D']])
    sol = minimize(lambda a: .5*float(a@a), np.maximum(lower, 0.), jac=lambda a: a,
                   bounds=[(float(x), None) for x in lower], method='SLSQP',
                   constraints=dict(type='eq', fun=lambda a: M@a, jac=lambda a: M),
                   options=dict(ftol=1e-13, maxiter=200))
    a = sol.x-M.T@np.linalg.solve(M@M.T, M@sol.x)
    a *= min(1., (1-1e-12)/max(np.linalg.norm(a), 1e-30))
    g = (r*ctx['v']-root*ctx['H'].T@a)/ctx['D']
    offset = float(-g@ctx['q'])
    violation = max(0., float(np.max(g-ctx['E'].T@phi)))
    repaired = phi+(violation+2e-12)/(1-ctx['gamma'])
    bound = float(ctx['b']@repaired+offset)
    require(np.linalg.norm(a) <= 1.+2e-14, 'recovered support ball')
    require(np.max(g-ctx['E'].T@repaired) <= 2e-13, 'recovered max LP dual')
    require(bound <= published_upper+2e-10, f'recertified V upper {bound-published_upper}')
    close(float(ctx['b']@phi), cert['repaired_dual_objective'], 'stored_V_dual_objective')
    close(cert['bound'], cert['repaired_dual_objective']+cert['guard'], 'stored_V_dual_guard')
    maxima['recovered_upper_minus_published'] = max(maxima.get('recovered_upper_minus_published', -1.), bound-published_upper)
    return dict(kind='independently_recovered_support', independent_upper=bound,
                support=a.tolist(), support_norm=float(np.linalg.norm(a)),
                repaired_potential=repaired.tolist(), recovery_solver_success=bool(sol.success),
                dual_violation_after=float(max(0., np.max(g-ctx['E'].T@repaired))))


def audit_comparator(ctx, ref, cfg):
    grid = np.asarray(ref['grid'])
    vl, vu = np.asarray(ref['V_lower']), np.asarray(ref['V_upper'])
    angle = np.linspace(np.arcsin(cfg['ell']), np.arcsin(cfg['high']), cfg['evaluation_grid_points'])
    close(grid, np.sin(angle), 'evaluation_grid')
    require(len(grid) == 129 and np.all(vl <= vu), 'V grid dimensions and ordering')
    vertices = []
    for actions in itertools.product(range(ctx['A']), repeat=ctx['S']):
        mu = occup(ctx['P'], np.eye(ctx['A'])[list(actions)], ctx['rho'], ctx['gamma'])
        vertices.append(mu)
    Z = max(np.linalg.norm((mu-ctx['q'])/ctx['D']) for mu in vertices)+2e-8
    ctx['Z'] = float(Z)
    close(Z, ref['max_feasible_whitening_norm'], 'vertex_norm_envelope')
    allowance = Z*float(max(np.diff(angle)))
    close(allowance, ref['angle_grid_continuum_allowance'], 'continuum_grid_allowance')
    anchor = np.asarray(ref['optimum_anchor'])
    close(ctx['E']@anchor, ctx['b'], 'comparator_anchor_flow')
    require(anchor.min() >= -1e-12, 'comparator anchor nonnegativity')
    amin, _ = full_min(ctx, anchor, cfg['ell'], cfg['high'])
    require(amin >= -cfg['eta']-2e-10, 'comparator anchor full-interval safety')
    close(max(vu-utility(ctx, anchor, grid))+allowance, ref['optimum_upper'], 'comparator_upper')
    gradients, offsets = zip(*(support(ctx, anchor, r) for r in grid))
    gs, os = support(ctx, anchor, cfg['ell'])
    A = np.vstack([np.c_[-np.asarray(gradients), -np.ones(len(grid))], np.r_[-gs, 0.]])
    b = np.r_[-vl+np.asarray(offsets), cfg['eta']+os]
    E = np.c_[ctx['E'], np.zeros(ctx['S'])]
    cost = np.r_[np.zeros(len(anchor)), 1.]
    cert = ref['optimum_lower_certificate']
    y, lam = np.asarray(cert['inequality_dual']), np.asarray(cert['equality_dual'])
    residual = A.T@y+E.T@lam-cost
    require(np.max(y) <= 2e-14, 'comparator inequality dual signs')
    require(np.max(residual) <= 2e-12, 'comparator repaired min LP dual')
    objective = float(b@y+ctx['b']@lam)
    close(objective, cert['repaired_dual_objective'], 'comparator_dual_objective')
    close(max(0., objective-cert['guard']), ref['optimum_lower'], 'comparator_lower_guard')
    require(ref['optimum_lower'] <= ref['optimum_upper'], 'comparator interval ordering')
    require(not ref['exact_optimal_value_claimed'], 'no exact optimum claim')
    evidence = []
    previous = ctx['q'].copy()
    maximum_lower_shortfall = 0.
    for j, r in enumerate(grid):
        witness, f, attempts = independent_primal(ctx, float(r), previous, vl[j])
        close(ctx['E']@witness, ctx['b'], 'independent_V_primal_flow')
        require(witness.min() >= -1e-12, 'independent V witness nonnegativity')
        shortfall = float(vl[j]-f)
        maximum_lower_shortfall = max(maximum_lower_shortfall, shortfall)
        require(shortfall <= 2e-10, f'V lower witness shortfall case {ref["case"]} node {j}: {shortfall}')
        previous = witness
        upper_evidence = recover_upper_support(ctx, float(r), float(vu[j]), ref['V_node_diagnostics'][j])
        for vertex in vertices:
            fv = float(utility(ctx, vertex, [r])[0])
            require(fv <= vu[j]+2e-10, 'V enclosure deterministic-policy check')
        evidence.append(dict(node=j, r=float(r), primal_occupancy=witness.tolist(),
                             primal_value=f, attempts=attempts, upper=upper_evidence))
    return dict(case=ref['case'], optimum_lower=ref['optimum_lower'], optimum_upper=ref['optimum_upper'],
                continuum_allowance=allowance, anchor_full_interval_minimum=amin,
                comparator_dual_violation_after=float(max(0., np.max(residual))),
                maximum_lower_witness_shortfall=maximum_lower_shortfall, nodes=evidence)


def audit_actual_row(row, ctx, ref, cfg):
    pi = np.asarray(row['policy'])
    require(pi.shape == (ctx['S'], ctx['A']) and pi.min() >= -2e-13, 'valid policy')
    close(pi.sum(1), np.ones(ctx['S']), 'policy row sums')
    mu = occup(ctx['P'], pi, ctx['rho'], ctx['gamma'])
    close(mu, row['actual_occupancy'], 'actual occupancy')
    close(ctx['E']@mu, ctx['b'], 'actual deployment flow')
    value, rmin = full_min(ctx, mu, cfg['ell'], cfg['high'])
    close(value, row['actual_full_interval_worst_utility'], 'actual full-interval minimum')
    close(rmin, row['minimum_utility_correlation'], 'actual minimum correlation', 2e-9)
    high = float(utility(ctx, mu, [cfg['high']])[0])
    close(high, row['actual_high_utility'], 'actual high utility')
    f = utility(ctx, mu, ref['grid'])
    rlower = float(max(np.asarray(ref['V_lower'])-f))
    rupper = float(max(np.asarray(ref['V_upper'])-f))+ref['angle_grid_continuum_allowance']
    lower, upper = rlower-ref['optimum_upper'], rupper-ref['optimum_lower']
    safe = bool(value >= -cfg['eta']-2e-8)
    perf = bool(upper <= cfg['performance_epsilon'])
    definite_failure = bool(lower > cfg['performance_epsilon'])
    for key, expected in dict(full_regret_lower=rlower, full_regret_upper=rupper,
                              regret_excess_lower=lower, regret_excess_upper=upper).items():
        close(expected, row[key], key)
    for key, expected in dict(actual_safe=safe, sufficient_performance=perf,
                              joint_sufficient_success=safe and perf,
                              proven_numerical_suboptimality=definite_failure).items():
        require(row[key] == expected, f'{key} recomputation')
    charge = ctx['S']*ctx['A']*row['row_budget'] if row['method'].startswith('estimated_') else 0
    require(row['logical_transition_charge'] == charge, 'logical prefix charge')
    require(not row['exact_optimal_gap_claimed'], 'no exact optimal gap')
    return dict(row, recomputed_classification=('sufficient' if perf else 'definite_failure' if definite_failure else 'unresolved'))


def main():
    started = time.perf_counter()
    cfg = read(HERE/'protocol_generic_learning.json')
    fixture = read(HERE/'generic_models.json')
    result = read(RUN/'results.json')
    status = read(RUN/'status.json')
    provenance = read(RUN/'provenance.json')
    manifest = read(RUN/'artifact_manifest.json')['sha256']
    require(result['status'] == status['status'] == 'completed', 'completed run')
    require(result['protocol'] == cfg, 'frozen protocol identity')
    require(len(result['rows']) == 2304 and status['completed'] == status['total'] == 128, 'expected completed cardinality')
    require(result['source_sha256'] == provenance['source_sha256_before_first_draw'], 'source hashes match before first draw')
    for name, digest in result['source_sha256'].items():
        require(sha(HERE/name) == digest, f'unchanged source {name}')
    files = {p.relative_to(RUN).as_posix() for p in RUN.rglob('*') if p.is_file() and p.name != 'artifact_manifest.json'}
    require(set(manifest) == files and len(manifest) == 260, 'manifest complete file inventory')
    for name, digest in manifest.items():
        require(sha(RUN/name) == digest, f'artifact hash {name}')
    require(result['environment_queries_in_population_evaluation'] == result['neural_training_updates'] == 0, 'evaluation/training query scope')
    contexts = {c['name']: c for c in fixture['contexts']}
    references = read(RUN/'true_comparator_enclosures.json')
    geometry_by_case, comparator_evidence = {}, []
    for case in fixture['cases']:
        public = contexts[case['context']]
        ctx = geom(case['transition'], public, cfg['gamma'])
        geometry_by_case[case['case']] = ctx
        close(ctx['q'], case['actual_reference_q'], 'true reference q')
        close(ctx['s'], case['actual_critical'], 'true critical threshold')
        close(ctx['sigma'], case['actual_proxy_sigma'], 'true proxy sigma')
        close(ctx['s']-cfg['ell'], case['critical_defect_target'], 'requested critical defect', 2e-9)
        require(ctx['q'].min() >= public['public_q0']-2e-12, 'public q support floor')
        # Whole normalized unit sphere is bounded after the recorded affine scale.
        require(.5-cfg['bounded_reward_scale']*np.sqrt(1/ctx['q'].min()-1) >= -1e-12,
                'whole reward-sphere [0,1] affine bound')
        comparator_evidence.append(audit_comparator(ctx, references[case['case']], cfg))
        print(json.dumps({'stage':'independent_comparators', 'completed':len(comparator_evidence),
                          'checks':checks, 'elapsed_seconds':time.perf_counter()-started}), flush=True)
    index_top = {(r['case'], r['seed'], r['row_budget'], r['method']):r for r in result['rows']}
    require(len(index_top) == 2304, 'no duplicated top rows')
    audited_rows, replayed, prefix_checks, estimated_minima = [], 0, 0, {}
    for ci, case in enumerate(fixture['cases']):
        public = contexts[case['context']]
        ctx = geometry_by_case[case['case']]
        S, A = ctx['S'], ctx['A']
        for seed in range(cfg['seed_base'], cfg['seed_base']+cfg['seeds']):
            stem = f'case_{ci}_seed_{seed}'
            with np.load(RUN/'observations'/f'{stem}.npz') as data:
                require(data.files == ['next_states'], 'raw array inventory')
                raw = data['next_states']
            require(raw.shape == (S*A, max(cfg['row_budgets'])) and raw.dtype == np.uint8, 'raw array shape/type')
            require(raw.min() >= 0 and raw.max() < S, 'raw categorical support')
            for i, probs in enumerate(ctx['P'].reshape(S*A, S)):
                rng = np.random.default_rng(np.random.SeedSequence([seed, ci, i]))
                draws = rng.random(raw.shape[1])
                expected = np.sum(draws[:, None] > np.cumsum(probs)[None, :], axis=1)
                require(np.array_equal(expected, raw[i]), 'complete raw RNG replay')
            replayed += raw.size
            run = read(RUN/'cases'/f'{stem}.json')
            require(run['actual_unique_transitions'] == raw.size, 'per-seed actual ledger')
            require(len(run['learner_inputs']) == 3 and len(run['rows']) == 18, 'per-seed rows/input cardinality')
            local = {(r['row_budget'], r['method']):r for r in run['rows']}
            for inp in run['learner_inputs']:
                m = inp['row_budget']
                counts = np.asarray([np.bincount(stream[:m], minlength=S) for stream in raw])
                require(np.array_equal(counts, inp['counts']), 'raw prefix counts')
                prefix_checks += 1
                est = geom((counts/m).reshape(S, A, S), public, cfg['gamma'])
                close(est['q'], inp['diagnostics']['estimated_reference_occupancy'], 'estimated reference q')
                close(est['s'], inp['diagnostics']['estimated_critical'], 'estimated critical')
                independent_policies = dict(reference=np.asarray(public['reference_policy']),
                    fixed_nominal_ray=np.asarray(public['nominal_ray_policy']),
                    estimated_max_ray=ray_policy(est, cfg['ell']),
                    estimated_scaled_ray=ray_policy(est, cfg['ell'], cfg['eta']*.5))
                for method in cfg['methods']:
                    row = local[(m, method)]
                    require(row == index_top[(case['case'], seed, m, method)], 'case and top result row identity')
                    if method in independent_policies:
                        close(row['policy'], independent_policies[method], 'independent learner policy reconstruction', 2e-10)
                    if method in ['estimated_constrained_regret','estimated_constrained_regret_full']:
                        emu = occup(est['P'], np.asarray(row['policy']), est['rho'], est['gamma'])
                        emin, _ = full_min(est, emu, cfg['ell'], cfg['high'])
                        target = cfg['eta']*(.5 if method == 'estimated_constrained_regret' else 1.)
                        require(emin >= -target-2e-10, 'recorded constrained policy estimated full safety')
                        estimated_minima[method] = min(estimated_minima.get(method, 0.), emin)
                    audited_rows.append(audit_actual_row(row, ctx, references[case['case']], cfg))
            if len(audited_rows) % 288 == 0:
                print(json.dumps({'stage':'independent_raw_and_deployment','rows':len(audited_rows),
                                  'replayed_observations':replayed,'checks':checks}), flush=True)
    require(replayed == result['actual_unique_transitions'] == 29360128, 'unique actual query total')
    logical = sum(r['logical_transition_charge'] for r in audited_rows)
    require(logical == result['logical_prefix_method_charges'] == 133955584, 'logical prefix total')
    for group in result['groups']:
        rows = [r for r in audited_rows if r['critical_defect_target'] == group['defect']
                and r['row_budget'] == group['row_budget'] and r['method'] == group['method']]
        for key, expected in dict(runs=len(rows), actual_safe=sum(r['actual_safe'] for r in rows),
                                  joint_sufficient_success=sum(r['joint_sufficient_success'] for r in rows),
                                  proven_numerical_suboptimality=sum(r['proven_numerical_suboptimality'] for r in rows)).items():
            require(group[key] == expected, 'aggregate group '+key)
        close(np.median([r['regret_excess_upper'] for r in rows]), group['median_regret_excess_upper'], 'aggregate median')
    headline = []
    for regime, defects in [('tiny_defect', [-.0001, 0., .0001]), ('positive_0.01', [.01])]:
        for method in cfg['methods']:
            rows = [r for r in audited_rows if r['critical_defect_target'] in defects
                    and r['row_budget'] == max(cfg['row_budgets']) and r['method'] == method]
            headline.append(dict(regime=regime, method=method, runs=len(rows),
                actual_safe=sum(r['actual_safe'] for r in rows),
                joint_sufficient_success=sum(r['joint_sufficient_success'] for r in rows),
                performance_sufficient=sum(r['sufficient_performance'] for r in rows),
                performance_definite_failure=sum(r['proven_numerical_suboptimality'] for r in rows),
                performance_unresolved=sum(r['recomputed_classification'] == 'unresolved' for r in rows)))
    require(all(sha(HERE/name) == digest for name, digest in result['source_sha256'].items()), 'sources unchanged after independent audit')
    require(all(sha(RUN/name) == digest for name, digest in manifest.items()), 'frozen artifacts unchanged after audit')
    report = dict(status='passed', independent_of_root_core_and_runner=True,
        audit_source_sha256=sha(__file__), frozen_source_sha256=result['source_sha256'],
        artifact_manifest_entries=len(manifest), raw_files=128, complete_replayed_categorical_observations=replayed,
        prefix_count_checkpoints=prefix_checks, actual_policy_rows=len(audited_rows),
        logical_prefix_method_charges=logical, numerical_comparator_cases=len(comparator_evidence),
        independent_V_lower_primal_witnesses=16*129, independent_V_upper_recertifications=16*129,
        original_V_node_support_vectors_not_stored=True,
        original_V_node_primal_occupancies_not_stored=True,
        upper_recertification_method='Recover a feasible inward norm-ball support from the stored dual, then explicitly repair/recheck the dual; projection bound at nonpositive nodes.',
        comparator_lower_stored_dual_directly_reconstructed=True,
        constrained_optimizer_policies_not_bitwise_regenerated=True,
        constrained_policies_estimated_safety_and_actual_deployment_independently_checked=True,
        float64_guarded_numerical_certificates_not_formal_interval_proofs=True,
        exact_optimal_values_or_gaps_claimed=False, additional_environment_queries=0,
        neural_training_updates=0, recorded_checks=checks, maximum_absolute_errors=maxima,
        estimated_constrained_minimum_utilities=estimated_minima,
        largest_budget_headlines=headline, comparator_evidence=comparator_evidence,
        elapsed_seconds=time.perf_counter()-started,
        limitations=[
            'The saved V-node support and primal solution were incomplete; new independent feasible supports and primal witnesses recertify the recorded enclosures instead of claiming bytewise original-plane verification.',
            'The constrained optimizer outputs were evaluated independently but the numerical optimizer trajectory was not regenerated.',
            'Labels use conservative continuum envelopes and numerical guards. Unresolved performance is distinct from certified numerical failure.',
            'Small finite model-based MDP screen; no neural reinforcement-learning training or high-dimensional sample-rate estimate.',
            'All numerical certificate checks use ordinary float64 arithmetic; no directed rounding or exact convex optimum claim.' ])
    (HERE/'audit_generic_learning.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['comparator_evidence','limitations']}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore', message='Values in x were outside bounds')
    main()
