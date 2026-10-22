"""Independent read-only verification of the Stage 9 saved certificate audit.

No producer formulas are imported. Transition extrema use vertex enumeration,
with separate primal LP checks; true risks use Howard policy iteration.
"""
import sys
sys.dont_write_bytecode = True
import hashlib
import itertools
import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
RUN = HERE/'run_01'
UPSTREAM = HERE.parent/'stage8_inexact_attacker_screen'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Audit:
    def __init__(self):
        self.checks = 0
        self.maximum_error = 0.0
        self.category = 'inputs'
        self.by_category = {}

    def check(self, predicate, message):
        self.checks += 1
        self.by_category[self.category] = self.by_category.get(self.category, 0)+1
        if not predicate:
            raise AssertionError(message)

    def close(self, actual, expected, message, tolerance=2e-10):
        a, b = np.asarray(actual), np.asarray(expected)
        self.check(a.shape == b.shape, message+' shape')
        error = float(np.max(np.abs(a-b))) if a.size else 0.0
        self.maximum_error = max(self.maximum_error, error)
        self.check(np.isfinite(error) and error <= tolerance, f'{message}: error={error}')


def evaluate(reward, transition, gamma, x, y):
    n = len(x)
    r, p = np.zeros(n), np.zeros((n, n))
    for s, a, b in itertools.product(range(n), range(2), range(2)):
        mass = x[s, a]*y[s, b]
        r[s] += mass*reward[s, a, b]
        p[s] += mass*transition[s, a, b]
    return np.linalg.solve(np.eye(n)-gamma*p, (1-gamma)*r)


def best_response(reward, transition, gamma, rho, x):
    n = len(x)
    immediate, dynamics = np.zeros((n, 2)), np.zeros((n, 2, n))
    for s, a, b in itertools.product(range(n), range(2), range(2)):
        immediate[s, b] += (1-gamma)*x[s, a]*reward[s, a, b]
        dynamics[s, b] += x[s, a]*transition[s, a, b]
    actions = np.zeros(n, dtype=int)
    for _ in range(30):
        v = np.linalg.solve(np.eye(n)-gamma*dynamics[np.arange(n), actions],
                            immediate[np.arange(n), actions])
        q = immediate+gamma*np.sum(dynamics*v[None, None, :], axis=-1)
        improvement = np.max(q, axis=1)-v
        if np.max(improvement) <= 1e-13:
            return float(rho@v), v, float(np.max(np.abs(improvement)))
        actions = np.where(improvement > 1e-14, np.argmax(q, axis=1), actions)
    raise AssertionError('Independent best-response policy iteration failed')


def box_vertices(p, radius):
    lo, hi = np.clip(p-radius, 0, 1), np.clip(p+radius, 0, 1)
    candidates = []
    for free in range(3):
        fixed = [i for i in range(3) if i != free]
        for bits in itertools.product(range(2), repeat=2):
            q = np.zeros(3)
            for index, bit in zip(fixed, bits):
                q[index] = (lo if bit == 0 else hi)[index]
            q[free] = 1-np.sum(q)
            if np.all(q >= lo-2e-13) and np.all(q <= hi+2e-13):
                candidates.append(q)
    if not candidates:
        raise AssertionError('Nonempty empirical-model box simplex had no vertex')
    return np.asarray(candidates), lo, hi


def empirical_backups(reward, transition, gamma, x, v):
    backups = np.zeros((len(x), 2))
    for s, a, b in itertools.product(range(len(x)), range(2), range(2)):
        backups[s, b] += x[s, a]*((1-gamma)*reward[s, a, b]+gamma*transition[s, a, b]@v)
    return backups


def reconstruct_certificate(reward, transition, gamma, x, y, rrad, prad, audit, check_lp):
    v = evaluate(reward, transition, gamma, x, y)
    low, high = np.zeros((len(x), 2)), np.zeros((len(x), 2))
    for s, a, b in itertools.product(range(len(x)), range(2), range(2)):
        vertices, lo, hi = box_vertices(transition[s, a, b], prad)
        vals = vertices@v
        minimum, maximum = float(vals.min()), float(vals.max())
        if check_lp:
            for sign, extreme in [(1, minimum), (-1, maximum)]:
                lp = linprog(sign*v, A_eq=np.ones((1, 3)), b_eq=[1],
                             bounds=list(zip(lo, hi)), method='highs')
                audit.check(lp.success, 'Independent box-simplex LP successful')
                audit.close(sign*lp.fun, extreme, 'Vertex extreme versus independent LP', 3e-10)
        low[s, b] += x[s, a]*((1-gamma)*max(-1, reward[s, a, b]-rrad)+gamma*minimum)
        high[s, b] += x[s, a]*((1-gamma)*min(1, reward[s, a, b]+rrad)+gamma*maximum)
    alpha = float(np.max(high-v[:, None]))
    beta = float(np.min(np.sum(y*low, axis=1)-v))
    raw = (alpha-beta)/(1-gamma)
    backups = empirical_backups(reward, transition, gamma, x, v)
    policy_residual = float(np.max(np.abs(np.sum(y*backups, axis=1)-v)))
    optimality = float(np.max(backups-v[:, None]))/(1-gamma)
    return {'critic': v, 'alpha': alpha, 'beta': beta, 'unclipped_upper': raw,
        'upper': min(2, max(0, raw)), 'reward_radius': rrad,
        'transition_coordinate_radius': prad, 'empirical_policy_residual': policy_residual,
        'uncorrected_empirical_optimality_bound': min(2, max(0, optimality))}, low, high


def main():
    started = time.perf_counter()
    audit = Audit()
    protocol, results, pairs, inputs = [read(RUN/name) if name != 'protocol.json' else read(HERE/name)
        for name in ['protocol.json', 'results.json', 'policy_pairs.json', 'input_hashes.json']]
    tracked = {HERE/key: digest for key, digest in inputs['local'].items()}
    tracked.update({UPSTREAM/key: digest for key, digest in inputs['upstream'].items()})
    tracked.update({p: sha(p) for p in RUN.iterdir() if p.is_file()})
    upstream_manifest = read(UPSTREAM/'artifact_manifest.json')
    for key, info in upstream_manifest['files'].items():
        tracked[UPSTREAM/key] = info['sha256']
    for path, digest in tracked.items():
        audit.check(sha(path) == digest, 'Frozen input or Stage8 manifest: '+str(path))
    audit.check(len(pairs) == results['policy_pairs'] == protocol['planned_policy_pairs'] == 16, '16 fixed policy pairs')
    audit.check(results['record_count'] == len(results['records']) == 2400, '2400 complete records')
    audit.check(results['replicates'] == protocol['replicates'] == 30, '30 replications')
    levels, game_names = protocol['per_row_sample_sizes'], protocol['games']
    row_count = 3*2*2
    family = len(game_names)*row_count*len(levels)
    delta, epsilon = protocol['confidence']['delta'], protocol['epsilon']
    audit.check(family == 240 and delta == .05 and epsilon == .05, 'Declared confidence family and threshold')
    radii = {n: (np.sqrt(2*np.log(4*family/delta)/n),
                 np.sqrt(np.log(4*family*3/delta)/(2*n))) for n in levels}
    for n, (rrad, prad) in radii.items():
        reward_tail_union = family*2*np.exp(-n*rrad**2/2)
        transition_tail_union = family*3*2*np.exp(-2*n*prad**2)
        audit.close(reward_tail_union, delta/2, 'Reward union failure allocation', 1e-14)
        audit.close(transition_tail_union, delta/2, 'Transition union failure allocation', 1e-14)
    games, pair_by_id = {}, {p['id']: p for p in pairs}
    max_br_residual = 0.0
    audit.category = 'policy_provenance_and_true_risks'
    expected_pair_ids = set()
    for name in game_names:
        data = np.load(UPSTREAM/'run_01'/f'game__{name}.npz')
        r, p, gamma, rho = data['reward'], data['transition'], float(data['gamma']), data['rho']
        games[name] = (r, p, gamma, rho)
        audit.close(p.sum(axis=-1), np.ones((3, 2, 2)), 'Original transition sums')
        for method in ['gda_r1', 'gda_r16']:
            trace = np.load(UPSTREAM/'run_01'/f'{name}__perturbed__eta0.1__{method}.npz')
            x, learned_y = trace['x'][-1], trace['y'][-1]
            true_risk, optimal_v, residual = best_response(r, p, gamma, rho, x)
            max_br_residual = max(max_br_residual, residual)
            for kind in ['learned', 'exact_br_control']:
                pair_id = f'{name}__{method}__{kind}'
                expected_pair_ids.add(pair_id)
                pair = pair_by_id[pair_id]
                audit.close(pair['x'], x, 'Fixed defender from final Stage8 endpoint', 0)
                y = np.asarray(pair['y'])
                audit.close(y.sum(axis=1), np.ones(3), 'Attacker simplex')
                audit.check(np.all(y >= 0), 'Nonnegative attacker policy')
                if kind == 'learned':
                    audit.close(y, learned_y, 'Fixed learned attacker from final Stage8 endpoint', 0)
                true_v = evaluate(r, p, gamma, x, y)
                if kind == 'exact_br_control':
                    audit.close(true_v, optimal_v, 'Positive-control attacker is independently optimal', 2e-12)
                    audit.check(np.all((y == 0) | (y == 1)), 'Pure positive-control attacker')
                joint = float(rho@true_v)
                population_residual = max(0, float(np.max(empirical_backups(r, p, gamma, x, true_v)-true_v[:, None]))/(1-gamma))
                for key, expected in [('true_risk', true_risk), ('true_joint', joint),
                    ('true_gap', max(0, true_risk-joint)), ('population_residual_bound', population_residual)]:
                    audit.close(pair[key], expected, 'Pair metadata '+key, 2e-12)
    audit.check(set(pair_by_id) == expected_pair_ids, 'No outcome-based pair selection or duplication')

    statistics = np.load(RUN/'sufficient_statistics.npz')
    successes, transitions = statistics['reward_successes'], statistics['transition_counts']
    expected_shape = (30, 4, 5, 3, 2, 2)
    audit.check(successes.shape == expected_shape and transitions.shape == expected_shape+(3,), 'Statistics dimensions')
    records = {(r['replicate'], r['game'], r['n_per_row'], r['pair']): r for r in results['records']}
    events = {(e['replicate'], e['game'], e['n_per_row']): e for e in results['model_events']}
    audit.check(len(records) == 2400 and len(events) == len(results['model_events']) == 600, 'Complete unique key counts')
    per_replicate_coverage = []
    summary = {str(n): {'records': 0, 'upper_violations': 0, 'false_acceptances': 0,
        'positive_control_count': 0, 'positive_control_accepted': 0, 'learned_count': 0,
        'learned_accepted': 0, 'learned_truly_good_count': 0, 'learned_truly_good_accepted': 0,
        'saturated_at_two': 0, 'upper_values': [], 'positive_upper_values': []} for n in levels}
    first_acceptance = {pair_id: [] for pair_id in expected_pair_ids}
    max_backup_violation = 0.0
    for rep in range(30):
        all_inside = True
        for gi, name in enumerate(game_names):
            r, p, gamma, rho = games[name]
            rng = np.random.default_rng(protocol['seed_base']+1000*rep+gi)
            reward_total = np.zeros(r.shape, np.int64)
            transition_total = np.zeros(p.shape, np.int64)
            previous_n = 0
            for li, n in enumerate(levels):
                audit.category = 'sufficient_statistics_rng_and_cumulative_counts'
                increment = n-previous_n
                # Scalar calls in explicit lexicographic order independently replay the vector reward call.
                for row in itertools.product(range(3), range(2), range(2)):
                    reward_total[row] += rng.binomial(increment, (r[row]+1)/2)
                for row in itertools.product(range(3), range(2), range(2)):
                    transition_total[row] += rng.multinomial(increment, p[row])
                audit.close(successes[rep, gi, li], reward_total, 'Reward sufficient statistics RNG replay', 0)
                audit.close(transitions[rep, gi, li], transition_total, 'Transition sufficient statistics RNG replay', 0)
                audit.check(np.all((reward_total >= 0) & (reward_total <= n)), 'Reward counts within n')
                audit.close(transition_total.sum(axis=-1), np.full(r.shape, n), 'n transitions per joint row', 0)
                if li:
                    audit.check(np.all(successes[rep, gi, li]-successes[rep, gi, li-1] >= 0), 'Cumulative reward counts')
                    audit.check(np.all(transitions[rep, gi, li]-transitions[rep, gi, li-1] >= 0), 'Cumulative transition counts')
                previous_n = n
                rhat, phat = 2*reward_total/n-1, transition_total/n
                rrad, prad = radii[n]
                inside = bool(np.all((r >= np.clip(rhat-rrad, -1, 1)-1e-14) &
                                    (r <= np.clip(rhat+rrad, -1, 1)+1e-14)) and
                              np.all((p >= np.clip(phat-prad, 0, 1)-1e-14) &
                                    (p <= np.clip(phat+prad, 0, 1)+1e-14)))
                all_inside &= inside
                audit.check(events[(rep, name, n)]['inside_model_confidence'] == inside, 'Saved coverage event')
                for pi, pair in enumerate([q for q in pairs if q['game'] == name]):
                    audit.category = 'all_model_certificate_reconstruction'
                    record = records[(rep, name, n, pair['id'])]
                    x, y = np.array(pair['x']), np.array(pair['y'])
                    cert, low, high = reconstruct_certificate(rhat, phat, gamma, x, y,
                        rrad, prad, audit, check_lp=(rep == 0 and pi == 0))
                    for key, expected in cert.items():
                        audit.close(record[key], expected, 'Certificate field '+key, 3e-10)
                    audit.close(record['true_gap'], pair['true_gap'], 'True gap unchanged', 0)
                    audit.check(record['transition_samples_per_game'] == 12*n, 'Represented sample count')
                    audit.check(record['inside_model_confidence'] == inside, 'Record model coverage flag')
                    valid = pair['true_gap'] <= cert['upper']+1e-10
                    accepted = cert['upper'] <= epsilon
                    false_accept = accepted and pair['true_gap'] > epsilon+1e-10
                    audit.check(record['valid_upper'] == valid, 'Validity flag')
                    audit.check(record['accepted'] == accepted, 'Acceptance flag')
                    audit.check(record['false_accept'] == false_accept, 'False acceptance flag')
                    audit.check(cert['alpha'] >= cert['beta']-1e-12, 'Nonnegative raw gap upper bound')
                    if inside:
                        true_backup = empirical_backups(r, p, gamma, x, np.array(cert['critic']))
                        violation = max(float(np.max(low-true_backup)), float(np.max(true_backup-high)), 0)
                        max_backup_violation = max(max_backup_violation, violation)
                        audit.check(violation <= 2e-12, 'True Bellman backup inside conditional interval')
                        audit.check(valid, 'Valid upper bound on uniform confidence event')
                        audit.check(not false_accept, 'No false acceptance on confidence event')
                    block = summary[str(n)]
                    block['records'] += 1
                    block['upper_violations'] += int(not valid)
                    block['false_acceptances'] += int(false_accept)
                    block['saturated_at_two'] += int(cert['upper'] >= 2-1e-12)
                    block['upper_values'].append(cert['upper'])
                    if pair['attacker'] == 'exact_br_control':
                        block['positive_control_count'] += 1
                        block['positive_control_accepted'] += int(accepted)
                        block['positive_upper_values'].append(cert['upper'])
                    else:
                        block['learned_count'] += 1
                        block['learned_accepted'] += int(accepted)
                        good = pair['true_gap'] <= epsilon
                        block['learned_truly_good_count'] += int(good)
                        block['learned_truly_good_accepted'] += int(accepted and good)
        per_replicate_coverage.append(all_inside)
        for pair_id in expected_pair_ids:
            pair = pair_by_id[pair_id]
            accepted_ns = [n for n in levels if records[(rep, pair['game'], n, pair_id)]['accepted']]
            first_acceptance[pair_id].append(min(accepted_ns) if accepted_ns else None)
    for block in summary.values():
        all_values, controls = block.pop('upper_values'), block.pop('positive_upper_values')
        block['mean_upper'] = float(np.mean(all_values))
        block['positive_control_mean_upper'] = float(np.mean(controls))
        block['positive_control_min_upper'] = float(np.min(controls))
        block['positive_control_max_upper'] = float(np.max(controls))
        block['positive_control_acceptance_fraction'] = block['positive_control_accepted']/block['positive_control_count']
    learned_cases = [{'pair': p['id'], 'true_gap': p['true_gap'],
        'population_residual_bound': p['population_residual_bound'],
        'truly_within_epsilon': p['true_gap'] <= epsilon,
        'population_bound_within_epsilon': p['population_residual_bound'] <= epsilon}
        for p in pairs if p['attacker'] == 'learned']
    audit.category = 'final_input_preservation'
    for path, digest in tracked.items():
        audit.check(sha(path) == digest, 'Unchanged input or Stage8 artifact: '+str(path))
    output = {'status': 'passed', 'checks': audit.checks, 'checks_by_category': audit.by_category,
        'maximum_numeric_error': audit.maximum_error, 'elapsed_seconds': time.perf_counter()-started,
        'records_verified': 2400, 'models_verified': 600, 'policy_pairs_verified': 16,
        'box_simplex_lp_optimizations': 4*5*12*2,
        'true_br_max_bellman_residual': max_br_residual,
        'max_true_backup_interval_violation_on_confidence_event': max_backup_violation,
        'replicates_with_all_20_model_confidence_events': sum(per_replicate_coverage),
        'replicate_count': 30, 'summary_by_n': summary, 'learned_population_cases': learned_cases,
        'first_inspected_acceptance_per_pair_and_replicate': first_acceptance,
        'represented_unique_transitions_across_all_replicates_and_games': 30*4*12*max(levels),
        'actual_environment_rollouts': 0,
        'source_and_artifact_files_verified_unchanged': len(tracked),
        'stage8_manifest_file_count': len(upstream_manifest['files']),
        'input_manifest_sha256': sha(RUN/'input_hashes.json'),
        'upstream_manifest_sha256': sha(UPSTREAM/'artifact_manifest.json'),
        'verifier_sha256': sha(Path(__file__)),
        'scope_limits': [
            'A standard confidence-set certificate audit, not a new learning method or a lower bound on all certificates.',
            'The 95% simultaneous event is proved by bounded-variable Hoeffding and a union bound for each replicate; 30 repetitions do not establish the theorem empirically.',
            'The event is uniform over all 4 games, 12 joint rows and 5 predeclared sample sizes, permitting data-dependent critics from these samples.',
            'Generative access to all state/action rows is assumed; equivalent coverage from on-policy replay is not shown.',
            'Sample counts are generated as binomial and multinomial sufficient statistics, not billions of executed environment interactions.',
            'Exact best responses are evaluation/power controls; they were not trained or proposed as an observable learner.',
            'A certificate remaining large can result from finite-sample uncertainty and from the population max-state residual bound itself.',
            'No new data, training, hyperparameter selection, original UAV edits, or prior-stage edits were performed.'
        ]}
    (HERE/'verification_results.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({k: output[k] for k in ['status', 'checks', 'maximum_numeric_error',
        'records_verified', 'elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
