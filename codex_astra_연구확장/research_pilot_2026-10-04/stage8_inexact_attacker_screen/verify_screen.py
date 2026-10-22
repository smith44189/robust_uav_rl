"""Independent audit of the frozen Stage 8 corpus; no training or source edits.

BR uses Howard policy iteration, not the producer's pure-policy enumeration.
Gradient replay differentiates the Bellman linear system with respect to each
simplex coordinate. Shapley certificates use independent primal/dual SciPy LPs.
"""
import sys
sys.dont_write_bytecode = True
import hashlib
import importlib.util
import itertools
import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
RUN = HERE / 'run_01'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Audit:
    def __init__(self):
        self.checks = 0
        self.maximum_error = 0.0
        self.by_category = {}
        self.category = 'setup'

    def check(self, condition, message):
        self.checks += 1
        self.by_category[self.category] = self.by_category.get(self.category, 0) + 1
        if not condition:
            raise AssertionError(message)

    def close(self, actual, expected, message, tolerance=2e-9):
        a, b = np.asarray(actual), np.asarray(expected)
        self.check(a.shape == b.shape, message + ' shape')
        error = float(np.max(np.abs(a-b))) if a.size else 0.0
        self.maximum_error = max(self.maximum_error, error)
        self.check(np.isfinite(error) and error <= tolerance, f'{message}: error={error}')


def evaluate(g, x, y):
    r, p, gamma, rho = g
    n = len(rho)
    rewards = np.zeros(n)
    transitions = np.zeros((n, n))
    for s, a, b in itertools.product(range(n), range(2), range(2)):
        mass = x[s, a]*y[s, b]
        rewards[s] += mass*r[s, a, b]
        transitions[s] += mass*p[s, a, b]
    system = np.eye(n)-gamma*transitions
    values = np.linalg.solve(system, (1-gamma)*rewards)
    return float(rho@values), values, system


def scalar_gradients(g, x, y):
    """dJ/dx_first and dJ/dy_first, with each second probability=1-first."""
    r, p, gamma, rho = g
    value, values, system = evaluate(g, x, y)
    n = len(rho)
    dx_rhs, dy_rhs = np.zeros((n, n)), np.zeros((n, n))
    for s in range(n):
        dx_rhs[s, s] = sum(y[s, b]*((1-gamma)*(r[s, 0, b]-r[s, 1, b])
            + gamma*(p[s, 0, b]-p[s, 1, b])@values) for b in range(2))
        dy_rhs[s, s] = sum(x[s, a]*((1-gamma)*(r[s, a, 0]-r[s, a, 1])
            + gamma*(p[s, a, 0]-p[s, a, 1])@values) for a in range(2))
    return value, rho@np.linalg.solve(system, dx_rhs), rho@np.linalg.solve(system, dy_rhs)


def simplex_projection(rows):
    """General sorting-based Euclidean simplex projection (independent implementation)."""
    u = np.sort(rows, axis=1)[:, ::-1]
    cumulative = np.cumsum(u, axis=1)-1
    ranks = np.arange(1, rows.shape[1]+1)
    valid = u-cumulative/ranks > 0
    last = valid.sum(axis=1)-1
    theta = cumulative[np.arange(len(rows)), last]/(last+1)
    return np.maximum(rows-theta[:, None], 0)


def step(policy, derivative, signed_eta):
    tangent = np.column_stack((derivative/2, -derivative/2))
    return simplex_projection(policy+signed_eta*tangent)


def independent_update(g, x, y, eta, method):
    kind, ratio = method['kind'], method['attacker_rate_ratio']
    if kind == 'simultaneous':
        _, dx, dy = scalar_gradients(g, x, y)
        return step(x, dx, -eta), step(y, dy, eta*ratio)
    if kind == 'extragradient':
        _, dx, dy = scalar_gradients(g, x, y)
        tx, ty = step(x, dx, -eta), step(y, dy, eta*ratio)
        _, dx, dy = scalar_gradients(g, tx, ty)
        return step(x, dx, -eta), step(y, dy, eta*ratio)
    for _ in range(4):
        _, _, dy = scalar_gradients(g, x, y)
        y = step(y, dy, eta)
    _, dx, _ = scalar_gradients(g, x, y)
    return step(x, dx, -eta), y


def best_response_batch(g, xs):
    """Howard policy iteration for the attacker's MDP, simultaneously for all xs."""
    r, p, gamma, rho = g
    count, n, _ = xs.shape
    rp = (1-gamma)*np.einsum('nsa,sab->nsb', xs, r)
    pp = np.einsum('nsa,sabk->nsbk', xs, p)
    actions = np.zeros((count, n), dtype=int)
    ni, si = np.arange(count)[:, None], np.arange(n)[None, :]
    for iterations in range(50):
        selected_r, selected_p = rp[ni, si, actions], pp[ni, si, actions]
        v = np.linalg.solve(np.eye(n)[None]-gamma*selected_p, selected_r[..., None])[..., 0]
        q = rp+gamma*np.einsum('nsbk,nk->nsb', pp, v)
        improved = np.argmax(q, axis=2)
        improvement = np.max(q, axis=2)-v
        if np.max(improvement) <= 5e-14:
            residual = float(np.max(np.abs(np.max(q, axis=2)-v)))
            return v@rho, np.eye(2)[actions], residual, iterations+1
        # Retain a tied action to avoid cycling between numerically equal policies.
        actions = np.where(improvement > 2e-14, improved, actions)
    raise AssertionError('Howard policy iteration did not converge')


def tied_best_responses(g, x, optimal_value):
    n = len(g[3])
    candidates = []
    for bits in itertools.product(range(2), repeat=n):
        y = np.eye(2)[np.asarray(bits)]
        if abs(evaluate(g, x, y)[0]-optimal_value) <= 2e-11:
            candidates.append(y)
    return candidates


def minimax_lp(matrix):
    # Defender primal: min v, x>=0, sum x=1, A.T x<=v.
    primal = linprog([0, 0, 1], A_ub=np.column_stack((matrix.T, -np.ones(2))),
        b_ub=np.zeros(2), A_eq=[[1, 1, 0]], b_eq=[1],
        bounds=[(0, None), (0, None), (None, None)], method='highs')
    # Attacker dual: max w, y>=0, sum y=1, A y>=w.
    dual = linprog([0, 0, -1], A_ub=np.column_stack((-matrix, np.ones(2))),
        b_ub=np.zeros(2), A_eq=[[1, 1, 0]], b_eq=[1],
        bounds=[(0, None), (0, None), (None, None)], method='highs')
    if not (primal.success and dual.success):
        raise AssertionError('Independent matrix minimax LP failed')
    return primal.fun, -dual.fun


def import_producer(name):
    spec = importlib.util.spec_from_file_location(name, HERE/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    started = time.perf_counter()
    audit = Audit()
    protocol, corpus = read(HERE/'protocol.json'), read(RUN/'all_results.json')
    references, input_hashes = read(RUN/'references.json'), read(RUN/'input_hashes.json')
    immutable_files = sorted([HERE/name for name in input_hashes] + list(RUN.glob('*')))
    before_hashes = {str(p.relative_to(HERE)): sha(p) for p in immutable_files if p.is_file()}
    for name, digest in input_hashes.items():
        audit.check(sha(HERE/name) == digest, f'Frozen input {name}')
    audit.check(corpus['input_sha256'] == input_hashes, 'Corpus source hashes')
    audit.check(corpus['completed'] == protocol['planned_runs'] == 216, '216 completed runs')
    audit.check(corpus['failed'] == 0, 'No failed runs')
    producer = import_producer('games')
    runner = import_producer('run_screen')
    methods = {m['id']: m for m in protocol['methods']}
    games = {}
    reference_bounds = {}
    gradient_errors = []
    audit.category = 'game_generation_and_reference'
    for spec in protocol['games']:
        n = spec['states']
        stored = np.load(RUN/f'game__{spec["id"]}.npz')
        if 'matrix' in spec:
            expected_r = np.array(spec['matrix'], float)[None]
            expected_p = np.ones((1, 2, 2, 1))
        else:
            rng = np.random.default_rng(spec['seed'])
            expected_r = rng.uniform(-1, 1, (n, 2, 2))
            expected_p = rng.dirichlet(np.ones(n), (n, 2, 2))
            expected_p *= 1-spec['sticky']
            for s in range(n):
                expected_p[s, :, :, s] += spec['sticky']
        for key, expected in [('reward', expected_r), ('transition', expected_p),
                              ('rho', np.ones(n)/n), ('gamma', spec['gamma'])]:
            audit.close(stored[key], expected, spec['id']+' '+key, 0)
        audit.close(stored['transition'].sum(axis=-1), np.ones((n, 2, 2)), 'Stochastic transitions')
        audit.check(np.all(stored['transition'] >= 0), 'Nonnegative transitions')
        g = (stored['reward'], stored['transition'], float(stored['gamma']), stored['rho'])
        games[spec['id']] = g
        ref = references[spec['id']]
        v = np.array(ref['state_value'])
        q = (1-g[2])*g[0]+g[2]*np.tensordot(g[1], v, axes=(-1, 0))
        new_v = []
        for s in range(n):
            pv, dv = minimax_lp(q[s])
            audit.close(pv, dv, 'Independent primal-dual minimax', 1e-10)
            new_v.append(pv)
        residual = float(np.max(np.abs(new_v-v)))
        bound = residual/(1-g[2])
        audit.close(residual, ref['bellman_residual'], 'Shapley Bellman residual', 2e-13)
        audit.close(ref['value'], g[3]@v, 'Normalized reference scalar')
        audit.close(ref['value_error_bound'], ref['bellman_residual']/(1-g[2]), 'Error bound', 1e-14)
        audit.check(bound < 2e-12, 'Reference certified within 2e-12')
        optimum_risk = best_response_batch(g, np.array(ref['defender'])[None])[0][0]
        audit.close(optimum_risk, ref['value'], 'Reference defender actual robust risk', 3e-12)
        reference_bounds[spec['id']] = bound
        audit.category = 'gradient_finite_difference'
        rng = np.random.default_rng(8109)
        for _ in range(3):
            probs = rng.uniform(.2, .8, (2, n))
            x, y = [np.column_stack((a, 1-a)) for a in probs]
            value, dx, dy = scalar_gradients(g, x, y)
            pg = producer.make_game(spec)
            actual_value, gx, gy = producer.joint_gradient(pg, x, y)
            audit.close(actual_value, value, 'Joint objective normalization')
            audit.close(gx[:, 0]-gx[:, 1], dx, 'Defender tangent gradient', 2e-12)
            audit.close(gy[:, 0]-gy[:, 1], dy, 'Attacker tangent gradient', 2e-12)
            eps = 1e-6
            for player, derivative in [(0, dx), (1, dy)]:
                for s in range(n):
                    plus, minus = [x.copy(), y.copy()], [x.copy(), y.copy()]
                    plus[player][s] += [eps, -eps]
                    minus[player][s] += [-eps, eps]
                    fd = (evaluate(g, *plus)[0]-evaluate(g, *minus)[0])/(2*eps)
                    gradient_errors.append(abs(fd-derivative[s]))
                    audit.close(fd, derivative[s], 'Central simplex finite difference', 3e-9)
        audit.category = 'game_generation_and_reference'

    audit.category = 'instrumented_oracle_accounting'
    spec = protocol['games'][2]
    pg = producer.make_game(spec)
    x, y = producer.initialize(pg, protocol['initializations'][1])
    original_grad, original_project = runner.joint_gradient, runner.project_step
    instrumentation = {}
    for method in methods.values():
        counts = {'joint_gradient': 0, 'projection': 0}
        def counted_grad(*args):
            counts['joint_gradient'] += 1
            return original_grad(*args)
        def counted_projection(*args):
            counts['projection'] += 1
            return original_project(*args)
        runner.joint_gradient, runner.project_step = counted_grad, counted_projection
        _, _, declared_calls, declared_projections = runner.update(pg, x.copy(), y.copy(), .1, method)
        audit.check(counts['joint_gradient'] == declared_calls == method['oracle_calls_per_round'], 'Actual oracle count')
        audit.check(counts['projection'] == declared_projections, 'Actual projection count')
        instrumentation[method['id']] = counts.copy()
    runner.joint_gradient, runner.project_step = original_grad, original_project

    expected_ids = {f'{g["id"]}__{s["id"]}__eta{eta:g}__{m["id"]}'
        for g, s, eta, m in itertools.product(protocol['games'], protocol['initializations'],
                                            protocol['defender_step_sizes'], protocol['methods'])}
    audit.check({r['id'] for r in corpus['runs']} == expected_ids, 'Complete frozen Cartesian grid')
    audit.check(len(corpus['runs']) == len(expected_ids), 'No duplicate runs')
    aggregate = {}
    max_br_residual, total_policies, replay_steps = 0.0, 0, 0
    diagnosis_counts = {'lag_only_harm': 0, 'both_steps_harm': 0, 'exact_br_step_harm': 0, 'checkpoints': 0}
    actual_harm_by_method = {key: {'harmful_actual_updates': 0, 'updates': 0} for key in methods}
    for row in corpus['runs']:
        audit.category = 'grid_counts_and_initial_conditions'
        run_id, g, method = row['id'], games[row['game']], methods[row['method']]
        audit.check(read(RUN/f'{run_id}.json') == row, 'Individual JSON agrees with index')
        trace = np.load(RUN/f'{run_id}.npz')
        xs, ys, pre_risks = trace['x'], trace['y'], trace['pre_risks']
        rounds = 600//method['oracle_calls_per_round']
        audit.check(xs.shape == ys.shape == (rounds+1, len(g[3]), 2), 'Trace dimensions')
        audit.check(pre_risks.shape == (rounds,), 'All pre-update risks saved')
        audit.check(np.all(xs >= -1e-15) and np.all(ys >= -1e-15), 'Nonnegative policies')
        audit.close(xs.sum(axis=-1), np.ones(xs.shape[:2]), 'Defender row simplex')
        audit.close(ys.sum(axis=-1), np.ones(ys.shape[:2]), 'Attacker row simplex')
        if row['initial'] == 'uniform':
            initial = np.full((2, len(g[3]), 2), .5)
        else:
            probs = np.random.default_rng(901).uniform(.15, .85, (2, len(g[3])))
            initial = np.stack([probs, 1-probs], axis=-1)
        audit.close(xs[0], initial[0], 'Initial defender', 0)
        audit.close(ys[0], initial[1], 'Initial attacker', 0)
        audit.check(row['gradient_calls'] == 600 and row['training_linear_solves'] == 1200, 'Fixed training budget')
        audit.check(row['defender_updates'] == rounds, 'Defender update count')
        projection_count = rounds*instrumentation[row['method']]['projection']
        audit.check(row['policy_projection_calls'] == projection_count, 'Total projections')
        audit.check(row['projected_simplex_rows'] == projection_count*len(g[3]), 'Total simplex rows')
        audit.category = 'all_saved_policy_risks'
        risks, _, residual, _ = best_response_batch(g, xs)
        mean_policy_risk = best_response_batch(g, xs[:-1].mean(axis=0)[None])[0][0]
        max_br_residual = max(max_br_residual, residual)
        total_policies += len(xs)+1
        audit.close(risks[:-1], pre_risks, 'Every pre-update exact risk', 2e-11)
        minimax = references[row['game']]['value']
        pairs = {'reference_value': minimax, 'mean_preiterate_robust_risk': risks[:-1].mean(),
                 'mean_preiterate_exploitability': risks[:-1].mean()-minimax,
                 'final_robust_risk': risks[-1], 'final_exploitability': risks[-1]-minimax,
                 'mean_stationary_policy_robust_risk': mean_policy_risk,
                 'mean_stationary_policy_exploitability': mean_policy_risk-minimax}
        for key, expected in pairs.items():
            audit.close(row[key], expected, key, 2e-11)
        audit.check(np.min(risks-minimax) >= -3e-11, 'Risk above certified game value')
        actual_harm_by_method[row['method']]['harmful_actual_updates'] += int(np.sum(np.diff(risks) > 1e-10))
        actual_harm_by_method[row['method']]['updates'] += rounds
        # All rounds are independently replayed, from their saved pre-update inputs.
        audit.category = 'all_trajectory_update_replay'
        for k in range(rounds):
            nx, ny = independent_update(g, xs[k], ys[k], row['eta'], method)
            audit.close(nx, xs[k+1], 'Replayed defender update', 2e-11)
            audit.close(ny, ys[k+1], 'Replayed attacker update', 2e-11)
            replay_steps += 1
        audit.category = 'checkpoint_counterfactuals'
        audit.check([d['calls'] for d in row['diagnostics']] == list(range(0, 601, 30)), 'Common checkpoint oracle counts')
        for diagnostic in row['diagnostics']:
            k = diagnostic['calls']//method['oracle_calls_per_round']
            audit.check(diagnostic['outer_rounds'] == k, 'Checkpoint outer round')
            x, y, risk = xs[k], ys[k], risks[k]
            joint, dx, _ = scalar_gradients(g, x, y)
            approx = step(x, dx, -row['eta'])
            approx_delta = best_response_batch(g, approx[None])[0][0]-risk
            audit.close(diagnostic['risk'], risk, 'Checkpoint robust risk', 2e-11)
            audit.close(diagnostic['joint_loss'], joint, 'Checkpoint joint loss', 2e-11)
            audit.close(diagnostic['attacker_gap'], risk-joint, 'Attacker response gap', 2e-11)
            audit.close(diagnostic['approx_step_risk_delta'], approx_delta, 'Counterfactual approximate delta', 2e-11)
            # Independently accept only exact BRs, allowing legal ties. No producer BR is called.
            matches = []
            for exact_y in tied_best_responses(g, x, risk):
                _, exact_dx, _ = scalar_gradients(g, x, exact_y)
                exact_x = step(x, exact_dx, -row['eta'])
                exact_delta = best_response_batch(g, exact_x[None])[0][0]-risk
                gradient_norm = float(np.linalg.norm(dx-exact_dx))
                if abs(exact_delta-diagnostic['exact_step_risk_delta']) <= 2e-11 and abs(
                        gradient_norm-diagnostic['projected_gradient_difference_norm']) <= 2e-10:
                    matches.append(exact_delta)
            audit.check(bool(matches), 'Exact-step result matches a certified exact BR, including ties')
            exact_delta = matches[0]
            flags = {'lag_only_harm': approx_delta > 1e-10 and exact_delta <= 1e-10,
                     'both_steps_harm': approx_delta > 1e-10 and exact_delta > 1e-10,
                     'exact_br_step_harm': exact_delta > 1e-10}
            for name, expected in flags.items():
                audit.check(bool(diagnostic[name]) == bool(expected), 'Counterfactual classification '+name)
                diagnosis_counts[name] += int(expected)
            diagnosis_counts['checkpoints'] += 1
        aggregate.setdefault(row['method'], []).append(row)
    audit.category = 'final_immutability'
    for relative, digest in before_hashes.items():
        audit.check(sha(HERE/relative) == digest, 'Read-only immutable file '+relative)
    methods_summary = {}
    for method, rows in aggregate.items():
        methods_summary[method] = {'conditions': len(rows),
            'mean_preiterate_exploitability': float(np.mean([r['mean_preiterate_exploitability'] for r in rows])),
            'mean_final_exploitability': float(np.mean([r['final_exploitability'] for r in rows])),
            'mean_stationary_policy_exploitability': float(np.mean([r['mean_stationary_policy_exploitability'] for r in rows])),
            'markov_mean_preiterate_exploitability': float(np.mean([r['mean_preiterate_exploitability']
                for r in rows if r['game'].startswith('markov')]))}
    output = {'status': 'passed', 'checks': audit.checks, 'checks_by_category': audit.by_category,
        'maximum_numeric_error': audit.maximum_error, 'elapsed_seconds': time.perf_counter()-started,
        'runs': 216, 'replayed_outer_updates': replay_steps, 'independently_evaluated_saved_and_mean_policies': total_policies,
        'max_independent_br_bellman_residual': max_br_residual,
        'max_gradient_central_difference_error': max(gradient_errors),
        'independent_shapley_error_bounds': reference_bounds, 'instrumented_counts_per_round': instrumentation,
        'counterfactual_counts': diagnosis_counts, 'actual_update_counts': actual_harm_by_method,
        'method_aggregates': methods_summary, 'immutable_input_file_count': len(before_hashes),
        'immutable_input_sha256': before_hashes, 'verifier_sha256': sha(Path(__file__)),
        'interpretation_limits': [
            'The policies play simultaneous actions: the attacker knows the defender policy and state, not its sampled current action.',
            'Mean pre-iterate risk means a uniform iterate revealed to the attacker; it is not a private latent mixture.',
            'Arithmetic mean stationary policies are secondary; no general Markov policy-average guarantee is asserted.',
            'All counterfactual diagnostics apply one GDA defender step at current x,y. For EG/alternating this is not their actual next update.',
            'Exact-BR counterfactuals select one legal best response; ties need not produce the same derivative or finite-step change.',
            'The projected_gradient_difference_norm field is the norm of first-coordinate simplex derivative differences, not the norm of finite projected updates.',
            'Gradient-vector calls are matched; environment samples, optimized one-sided oracle cost, wall time, projections and defender updates are not.',
            'Primary averages are descriptive over six fixed games, not statistical evidence across a sampled task population.',
            'This audit establishes numerical implementation, not novelty or success in neural, sampled or UAV RL.'
        ]}
    (HERE/'verification_results.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({k: output[k] for k in ['status', 'checks', 'maximum_numeric_error',
        'replayed_outer_updates', 'elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
