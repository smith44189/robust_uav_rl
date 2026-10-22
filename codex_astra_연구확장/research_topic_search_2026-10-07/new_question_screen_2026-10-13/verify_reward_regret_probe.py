"""Independent finite-menu audit; no producer import and no sampled trajectories.

The continuum maximum of A*r+B*sqrt(1-r*r), r in [lo,hi], is
obtained from the endpoints and (only if A,B>0) the stationary maximum.
All numerical checks below use this expression rather than a dense grid
to establish the continuum comparison.  The grid is reconstructed only
to check the saved descriptive grid statistics.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TOL = 2e-11


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Audit:
    def __init__(self):
        self.checks = 0
        self.max_equality_error = 0.0
        self.max_inequality_violation = 0.0

    def equal(self, actual, expected, label):
        a, b = np.broadcast_arrays(np.asarray(actual), np.asarray(expected))
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), label
        err = float(np.max(np.abs(a - b), initial=0.0))
        self.checks += int(a.size)
        self.max_equality_error = max(self.max_equality_error, err)
        assert err <= TOL, (label, err)

    def leq(self, actual, upper, label):
        a, b = np.broadcast_arrays(np.asarray(actual), np.asarray(upper))
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), label
        violation = max(0.0, float(np.max(a - b, initial=0.0)))
        self.checks += int(a.size)
        self.max_inequality_violation = max(self.max_inequality_violation, violation)
        assert violation <= TOL, (label, violation)

    def require(self, condition, label):
        self.checks += 1
        assert condition, label


def state_action_occupancy(prob_one, transitions, initial, discount, audit):
    """Independent explicit state solve, checked against a state-action solve."""
    n_states, n_actions, _ = transitions.shape
    pi = np.empty((n_states, n_actions), dtype=float)
    for s in range(n_states):
        pi[s, 0], pi[s, 1] = 1 - prob_one[s], prob_one[s]
    transition = np.zeros((n_states, n_states))
    for s in range(n_states):
        for a in range(n_actions):
            for nxt in range(n_states):
                transition[s, nxt] += pi[s, a] * transitions[s, a, nxt]
    state = np.linalg.solve(np.eye(n_states) - discount * transition.T,
                            (1 - discount) * initial)
    occupancy = (state[:, None] * pi).reshape(-1)
    joint_transition = np.zeros((n_states * n_actions, n_states * n_actions))
    for s, a, nxt, b in itertools.product(range(n_states), range(n_actions),
                                         range(n_states), range(n_actions)):
        joint_transition[s * n_actions + a, nxt * n_actions + b] = (
            transitions[s, a, nxt] * pi[nxt, b])
    joint_initial = (initial[:, None] * pi).reshape(-1)
    independently_solved = np.linalg.solve(
        np.eye(n_states * n_actions) - discount * joint_transition.T,
        (1 - discount) * joint_initial)
    audit.equal(occupancy, independently_solved, 'state versus state-action solve')
    audit.equal(state, (1 - discount) * initial + discount * transition.T @ state,
                'state flow')
    audit.equal(occupancy.sum(), 1.0, 'normalized occupancy')
    audit.leq(-occupancy, 0.0, 'nonnegative occupancy')
    return occupancy


def pairwise_continuum(x, y, lo, hi):
    """Rows are selected policies, columns are comparator policies."""
    a = x[None, :] - x[:, None]
    b = y[:, None] - y[None, :]
    left = a * lo + b * np.sqrt(1 - lo * lo)
    right = a * hi + b * np.sqrt(1 - hi * hi)
    endpoint = np.maximum(left, right)
    norm = np.hypot(a, b)
    r_star = np.divide(a, norm, out=np.zeros_like(a), where=norm > 0)
    has_maximum = (a > 0) & (b > 0) & (r_star >= lo) & (r_star <= hi)
    exact_pair_maximum = np.where(has_maximum, np.maximum(endpoint, norm), endpoint)
    return endpoint.max(axis=1), exact_pair_maximum.max(axis=1), exact_pair_maximum


def main():
    output = HERE / 'verify_reward_regret_probe_results.json'
    if output.exists():
        raise FileExistsError('Existing independent audit is preserved')
    input_names = ['protocol_regret_probe.json', 'reward_regret_probe.py',
                   'reward_regret_probe_results.json']
    hashes_before = {name: sha(HERE / name) for name in input_names}
    cfg = json.loads((HERE / input_names[0]).read_text(encoding='utf-8'))
    saved = json.loads((HERE / input_names[2]).read_text(encoding='utf-8'))
    check = Audit()
    check.require(saved['status'] == 'passed', 'producer status')
    check.require(saved['protocol'] == cfg, 'embedded protocol matches frozen protocol')
    for name, digest in saved['source_hashes'].items():
        check.require(hashes_before[name] == digest, 'source hash ' + name)
    check.require(saved['actual_policy_responses_generated'] == 0, 'no response generation')
    check.require(not saved['training_performed'], 'no training')
    check.require(not saved['novelty_established'], 'no novelty claim')
    check.require(saved['finite_menu_not_full_MDP_optimization'], 'finite-menu scope')
    transitions = np.asarray(cfg['transitions'], dtype=float)
    initial = np.asarray(cfg['initial_state_probability'], dtype=float)
    raw = np.asarray(cfg['raw_proxy_reward'], dtype=float).reshape(-1)
    n_states = len(initial)
    menu = np.asarray(list(itertools.product(cfg['policy_action1_probabilities'],
                                            repeat=n_states)), dtype=float)
    check.equal(transitions.sum(axis=2), 1.0, 'transition normalization')
    check.equal(initial.sum(), 1.0, 'initial normalization')
    check.leq(-transitions, 0.0, 'valid transitions')
    check.require(len(menu) == 125, 'common 125-policy decision/comparator menu')
    check.require(len(saved['cases']) == len(cfg['discounts']) * len(cfg['correlation_intervals']),
                  'all prespecified cases')
    records = []
    case_index = 0
    max_grid_underestimate = 0.0
    for discount in cfg['discounts']:
        reference = state_action_occupancy(
            [cfg['reference_action1_probability']] * n_states,
            transitions, initial, discount, check)
        check.require(bool(np.all(reference > 0)), 'full-support reference')
        centered = raw - np.dot(reference, raw)
        proxy = centered / np.sqrt(np.dot(reference, centered * centered))
        root = np.sqrt(reference)
        v = root * proxy
        projector = np.eye(len(root)) - np.outer(root, root) - np.outer(v, v)
        check.equal(projector @ projector, projector, 'orthogonal projector idempotent')
        check.equal(projector, projector.T, 'orthogonal projector symmetric')
        check.equal(reference @ proxy, 0.0, 'proxy zero reference mean')
        check.equal(reference @ (proxy * proxy), 1.0, 'proxy unit reference variance')
        occupancies = np.asarray([state_action_occupancy(
            policy, transitions, initial, discount, check) for policy in menu])
        x = occupancies @ proxy
        projected = (projector @ (occupancies / root).T).T
        y = np.sqrt(np.sum(projected * projected, axis=1))
        chi_squared = np.sum((occupancies - reference) ** 2 / reference, axis=1)
        check.equal(y * y, chi_squared - x * x, 'occupancy norm identity')
        for lo, hi in cfg['correlation_intervals']:
            row = saved['cases'][case_index]
            case_index += 1
            check.equal([row['gamma'], *row['interval']], [discount, lo, hi], 'case order')
            check.require(row['policy_menu_size'] == len(menu), 'menu size')
            check.require(row['shared_occupancy_estimates_both_methods'] == len(menu),
                          'same occupancy estimates for both comparisons')
            h, continuum, pair_max = pairwise_continuum(x, y, lo, hi)
            best = float(np.min(h))
            selected = int(np.argmin(h))
            saved_selected = np.asarray(row['selected_action1_probabilities'])
            selected_matches = np.all(menu == saved_selected, axis=1)
            check.require(int(selected_matches.sum()) == 1, 'selected policy is in common menu')
            saved_index = int(np.flatnonzero(selected_matches)[0])
            check.equal(h[saved_index], best, 'saved endpoint policy globally minimizes menu')
            check.equal(continuum[saved_index], best, 'saved policy continuum optimum')
            check.equal(continuum.min(), best, 'continuum optimum equals endpoint optimum')
            check.equal(row['endpoint_optimum_regret'], best, 'saved endpoint value')
            kappa = 1 / np.cos((np.arccos(lo) - np.arccos(hi)) / 2)
            check.equal(row['kappa'], kappa, 'kappa factor')
            check.leq(continuum, best + kappa * (h - best), 'all-policy kappa approximation')
            check.leq(h, continuum, 'endpoints are included in continuum')
            check.leq(-continuum, 0.0, 'self-comparison makes regret nonnegative')
            # Reproduce grid statistics separately; these do not certify the continuum.
            rs = np.linspace(lo, hi, cfg['correlation_grid_points'])
            utility = rs[None, :] * x[:, None] - np.sqrt(1 - rs * rs)[None, :] * y[:, None]
            grid_regrets = utility.max(axis=0)[None, :] - utility
            dense = grid_regrets.max(axis=1)
            check.leq(dense, continuum, 'dense-grid maxima below analytic continuum')
            max_grid_underestimate = max(max_grid_underestimate, float(np.max(continuum - dense)))
            check.equal(dense.min(), row['dense_grid_optimum_regret'], 'saved dense-grid minimum')
            check.equal(dense[saved_index], row['selected_dense_grid_regret'], 'saved selected grid value')
            midpoint_index = int(np.argmax(utility[:, len(rs) // 2]))
            low_index = int(np.argmax(utility[:, 0]))
            check.equal(menu[midpoint_index], row['midpoint_tuned_policy'], 'midpoint tuning')
            check.equal(menu[low_index], row['lower_r_tuned_policy'], 'lower-endpoint tuning')
            check.equal(dense[midpoint_index], row['midpoint_policy_worst_regret'], 'midpoint grid value')
            check.equal(dense[low_index], row['lower_r_policy_worst_regret'], 'lower grid value')
            check.equal(np.max(dense - best - kappa * (h - best)),
                        row['max_approximation_bound_violation'], 'saved grid kappa diagnostic')
            check.equal(rs[::16], row['curves']['r'], 'saved correlation curve coordinates')
            for key, index in [('endpoint_selected_regret', saved_index),
                               ('midpoint_policy_regret', midpoint_index),
                               ('lower_r_policy_regret', low_index)]:
                check.equal(grid_regrets[index, ::16], row['curves'][key], 'saved ' + key)
            # Independent checks of every pair at endpoints and representative interior points.
            a = x[None, :] - x[:, None]
            b = y[:, None] - y[None, :]
            for r in [lo, (3 * lo + hi) / 4, (lo + hi) / 2, (lo + 3 * hi) / 4, hi]:
                check.leq(a * r + b * np.sqrt(1 - r * r), pair_max,
                          'pair analytic maximum dominates point evaluation')
            records.append({
                'gamma': discount, 'interval': [lo, hi], 'policy_count': len(menu),
                'pair_count': len(menu) ** 2,
                'selected_policy': menu[saved_index].tolist(),
                'endpoint_optimum': best, 'analytic_continuum_optimum': float(continuum.min()),
                'selected_analytic_continuum_regret': float(continuum[saved_index]),
                'kappa': float(kappa),
                'maximum_all_policy_kappa_violation': float(np.max(continuum - best - kappa * (h - best))),
                'maximum_grid_underestimate_any_policy': float(np.max(continuum - dense)),
                'midpoint_policy_analytic_regret': float(continuum[midpoint_index]),
                'lower_r_policy_analytic_regret': float(continuum[low_index]),
                'endpoint_regrets_all_125': h.tolist(),
                'analytic_continuum_regrets_all_125': continuum.tolist(),
            })
    # Reconstruct the saved dominated-policy counterexample from its distributions.
    c = saved['dominated_policy_counterexample']
    mu = np.asarray(c['policy_distributions'])
    q = mu[2]
    rproxy = np.array([-1., 0., 1.])
    rproxy /= np.sqrt(q @ (rproxy * rproxy))
    check.equal(mu.sum(axis=1), 1.0, 'counterexample policy normalization')
    check.leq(-mu, 0.0, 'counterexample valid distributions')
    cx = mu @ rproxy
    z = (mu - q) / np.sqrt(q)
    cy = np.linalg.norm(z - cx[:, None] * (np.sqrt(q) * rproxy)[None, :], axis=1)
    ce, cf, _ = pairwise_continuum(cx, cy, 0., 1.)
    check.equal(ce[0], c['endpoint_only_regret'], 'counterexample endpoint')
    check.equal(cf[0], c['interior_worst_regret_exact'], 'counterexample continuum')
    ca, cb = cx[1] - cx[0], cy[0] - cy[1]
    check.equal(ca / np.hypot(ca, cb), c['interior_correlation_exact'], 'counterexample argmax')
    check.require(cf[0] > ce[0] + 0.1, 'arbitrary dominated-policy pointwise identity is false')
    hashes_after = {name: sha(HERE / name) for name in input_names}
    check.require(hashes_before == hashes_after, 'all producer inputs remained unchanged')
    result = {
        'status': 'passed', 'date': '2026-10-13', 'checks': check.checks,
        'maximum_equality_error': check.max_equality_error,
        'maximum_inequality_violation': check.max_inequality_violation,
        'absolute_tolerance': TOL,
        'continuum_method': 'Analytic maximum of each policy-pair A*r+B*sqrt(1-r*r); endpoints plus stationary maximum for positive A,B.',
        'independent_implementation': 'No producer import; explicit state transition construction, state and state-action flow solves, orthogonal matrix projector.',
        'maximum_grid_underestimate_any_policy': max_grid_underestimate,
        'cases': records,
        'counterexample_endpoint': float(ce[0]), 'counterexample_continuum': float(cf[0]),
        'inputs_before': hashes_before, 'inputs_after': hashes_after,
        'verifier_source_sha256': sha(Path(__file__).resolve()),
        'scope': 'Floating-point verification for the same 125-policy menu. Does not certify optimization over the full occupancy polytope, learning performance, or novelty.',
        'actual_policy_responses_generated': 0, 'training_performed': False,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['status', 'checks', 'maximum_equality_error',
          'maximum_inequality_violation', 'maximum_grid_underestimate_any_policy']}, indent=2))


if __name__ == '__main__':
    main()
