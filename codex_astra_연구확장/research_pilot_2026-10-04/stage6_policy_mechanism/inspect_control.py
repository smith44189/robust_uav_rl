"""Read-only audit of saved alarm-query control behavior; no optimization.

Reconstruct information sets from the frozen game definition, compare the
saved optimal controller with the declared simple certificate controller, and
evaluate the SAVED defender/attacker pair by direct tree recursion. Hidden
states and residual attack budgets are used only by that evaluator, never by
the policy lookup. No new LP, parameter fitting, or main-artifact edits occur.
"""

from collections import defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE5 = HERE.parent/'stage5_exact_query_game'
sys.path.insert(0, str(STAGE5))
from game import GameSpec, build_game  # noqa: E402; no solver is imported or called
from rules import certified_spent, policy  # noqa: E402

CASE = HERE/'run_01'/'cases'/'h3_p10_delayed_c1_b1'
OUTPUT = HERE/'control_inspection.json'
NUMERICAL_TOLERANCE = 1e-9
PARENT_THRESHOLD = 1e-12


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def behavior(info, realization):
    """Convert a saved realization plan using observable information-set keys.

    The arbitrary action-0 completion for zero own reach cannot affect this
    profile's outcomes. Tiny negative floating values are clipped only after
    checking a declared numerical bound, then probabilities are normalized.
    """
    parent = float(realization[info['parent_sequence']])
    if parent <= PARENT_THRESHOLD:
        first = min(info['actions'])
        return {action: float(action == first) for action in info['actions']}
    raw = {action: float(realization[sequence]/parent) for action, sequence in info['actions'].items()}
    assert min(raw.values()) >= -NUMERICAL_TOLERANCE
    assert abs(sum(raw.values())-1.) <= NUMERICAL_TOLERANCE
    nonnegative = {action: max(0., probability) for action, probability in raw.items()}
    total = sum(nonnegative.values())
    return {action: probability/total for action, probability in nonnegative.items()}


def main():
    if OUTPUT.exists():
        raise FileExistsError('Refusing to overwrite the previous audit')
    paths = [Path(__file__).resolve(), HERE/'rules.py', HERE/'protocol.json', STAGE5/'game.py',
             CASE/'result.json', CASE/'alarm__optimal_control.npz',
             CASE/'alarm__simple_certificate_control.npz']
    before = {str(path): sha(path) for path in paths}
    reference = json.loads((CASE/'result.json').read_text(encoding='utf8'))
    spec = GameSpec(**reference['spec'])
    game = build_game(spec)
    with np.load(CASE/'alarm__optimal_control.npz') as data:
        defender = data['defender_realization'].copy()
        attacker = data['attacker_realization'].copy()
    with np.load(CASE/'alarm__simple_certificate_control.npz') as data:
        saved_simple = data['defender_realization'].copy()
    assert defender.shape == saved_simple.shape == (game.A.shape[0],)
    assert attacker.shape == (game.A.shape[1],)
    simple_policy = policy(spec, 'alarm', use_certificate=True)
    reconstructed_simple = np.zeros_like(saved_simple)
    reconstructed_simple[0] = 1.
    for info in game.defender_infos:
        probabilities = simple_policy(info)
        for action, sequence in info['actions'].items():
            reconstructed_simple[sequence] = reconstructed_simple[info['parent_sequence']]*probabilities[action]
    simple_difference = float(np.max(np.abs(reconstructed_simple-saved_simple)))
    assert simple_difference <= NUMERICAL_TOLERANCE
    assert np.max(np.abs(game.E@defender-game.e)) <= NUMERICAL_TOLERANCE
    assert np.max(np.abs(game.F@attacker-game.f)) <= NUMERICAL_TOLERANCE

    # The evaluator can see the true state and attacker budget. The defender
    # lookup key below contains only its permitted observations and own actions.
    defender_by_key = {info['key']: info for info in game.defender_infos}
    attacker_by_key = {info['key']: info for info in game.attacker_infos}
    control_reach = defaultdict(float)
    evaluator_state_mass = defaultdict(lambda: defaultdict(float))
    terminal_mass = 0.
    terminal_count = 0

    def walk(t, previous_post, public_history, private_attacker_history, path_probability, attack_budget):
        nonlocal terminal_mass, terminal_count
        if path_probability == 0:
            return 0.
        if t == spec.horizon:
            terminal_mass += path_probability
            terminal_count += 1
            return 0.
        subtree_cost = 0.
        for disturbance, chance in ((0, 1-spec.p), (1, spec.p)):
            if chance == 0:
                continue
            true_state = previous_post ^ disturbance
            attack_info = attacker_by_key[('attack', t, private_attacker_history, true_state)]
            for flip, attack_probability in behavior(attack_info, attacker).items():
                if attack_probability == 0:
                    continue
                assert flip <= attack_budget
                observation = true_state ^ flip
                query_info = defender_by_key[('query', t, public_history, observation)]
                before_query_probability = path_probability*chance*attack_probability
                for query, query_probability in behavior(query_info, defender).items():
                    if query_probability == 0:
                        continue
                    assert sum(h[1] for h in public_history)+query <= spec.query_budget
                    answer = true_state if query else None
                    control_info = defender_by_key[('control', t, public_history, observation, query, answer)]
                    reach = before_query_probability*query_probability
                    control_reach[control_info['id']] += reach
                    evaluator_state_mass[control_info['id']][(true_state, attack_budget-flip)] += reach
                    for action, control_probability in behavior(control_info, defender).items():
                        if control_probability == 0:
                            continue
                        post = true_state ^ action
                        probability = reach*control_probability
                        instantaneous_cost = spec.weights[t]*post+spec.control_cost*action
                        next_public = public_history+((observation, query, answer, action),)
                        next_private = private_attacker_history+((true_state, flip, observation, query, answer, action, post),)
                        subtree_cost += probability*instantaneous_cost + walk(
                            t+1, post, next_public, next_private, probability, attack_budget-flip)
        return subtree_cost

    direct_value = walk(0, 0, (), (), 1., spec.attack_budget)
    sequence_value = float(defender@(game.A@attacker))
    recorded_value = reference['rules']['alarm']['optimal_control']['paired_payoff']
    assert abs(terminal_mass-1.) <= NUMERICAL_TOLERANCE
    assert abs(direct_value-sequence_value) <= NUMERICAL_TOLERANCE
    assert abs(direct_value-recorded_value) <= NUMERICAL_TOLERANCE
    deviations = []
    positive_own_controls = 0
    stage_reach = defaultdict(float)
    for info in game.defender_infos:
        if info['phase'] != 'control':
            continue
        stage_reach[info['t']] += control_reach[info['id']]
        parent = float(defender[info['parent_sequence']])
        if parent <= PARENT_THRESHOLD:
            continue
        positive_own_controls += 1
        optimal_behavior = behavior(info, defender)
        simple_behavior = simple_policy(info)
        if max(abs(optimal_behavior[action]-simple_behavior[action]) for action in info['actions']) <= NUMERICAL_TOLERANCE:
            continue
        reach = control_reach[info['id']]
        evaluation_only = None
        if reach > 0:
            masses = evaluator_state_mass[info['id']]
            posterior_one = sum(mass for (state, _), mass in masses.items() if state == 1)/reach
            cost_u0 = spec.weights[info['t']]*posterior_one
            cost_u1 = spec.weights[info['t']]*(1-posterior_one)+spec.control_cost
            evaluation_only = dict(
                true_state_one_probability=posterior_one,
                state_remaining_attack_budget_joint_posterior=[
                    dict(true_state=state, actual_remaining_attack_budget=budget,
                         joint_reach_mass=mass, conditional_probability=mass/reach)
                    for (state, budget), mass in sorted(masses.items())],
                instantaneous_expected_cost_u0=cost_u0,
                instantaneous_expected_cost_u1=cost_u1,
                absolute_cost_difference=abs(cost_u0-cost_u1),
                instantaneous_is_terminal_cost=info['t'] == spec.horizon-1,
                interpretation='Computed after the run under the saved attacker/defender pair. Not supplied to the defender; not an adversary-independent posterior.')
        deviations.append(dict(
            information_set_id=info['id'], t=info['t'],
            observable_history=[dict(cheap_y=y, query=q, exact_answer_if_queried=answer, control=u)
                                for y, q, answer, u in info['history']],
            current_cheap_y=info['current_y'], current_query=info['query_action'],
            current_exact_answer_if_queried=info['query_result'],
            remaining_own_queries=info['remaining_queries'],
            past_attacks_certified_by_queries=certified_spent(info['history']),
            own_parent_sequence=info['parent_sequence'], own_parent_realization=parent,
            optimal_control_probabilities=optimal_behavior,
            simple_certificate_control_probabilities=simple_behavior,
            small_fraction_approximation_u1=str(Fraction(optimal_behavior[1]).limit_denominator(1000000)),
            fraction_is_only_a_numerical_description_not_an_exact_certificate=True,
            joint_reach_under_saved_profile=reach,
            positive_joint_reach=reach > 0,
            evaluation_only_conditional_information=evaluation_only))
    assert all(abs(mass-1.) <= NUMERICAL_TOLERANCE for mass in stage_reach.values())
    after = {str(path): sha(path) for path in paths}
    assert before == after
    optimal_loss = reference['rules']['alarm']['optimal_control']['value']
    simple_loss = reference['rules']['alarm']['simple_certificate_control']['value']
    result = dict(
        status='completed', created_utc=datetime.now(timezone.utc).isoformat(),
        audit_type='Read-only saved-profile inspection; no solver call, no training, no fitting',
        exact_case_directory=str(CASE), case_id=reference['case_id'], spec=reference['spec'],
        source_sha256=before, sources_unchanged=True,
        declared_simple_controller='Query by the frozen alarm rule; exact queried x gives u=x. Without a current query, use u=cheap y only if previous query mismatches certify all C attacks consumed, otherwise u=0.',
        thresholds=dict(numerical=NUMERICAL_TOLERANCE, zero_own_parent=PARENT_THRESHOLD,
                        deviation_detection=NUMERICAL_TOLERANCE, positive_joint_reach='strictly positive; no path-probability pruning'),
        source_simple_controller_matches_saved_realization=True,
        simple_controller_realization_maximum_difference=simple_difference,
        saved_profile_checks=dict(direct_tree_value=direct_value, matrix_pair_value=sequence_value,
                                  recorded_pair_value=recorded_value,
                                  maximum_payoff_difference=max(abs(direct_value-sequence_value), abs(direct_value-recorded_value)),
                                  terminal_probability=terminal_mass, positive_probability_terminal_paths=terminal_count,
                                  control_node_probability_by_stage=dict(stage_reach)),
        full_optimal_value=optimal_loss, simple_certificate_value=simple_loss,
        simple_minus_optimal=simple_loss-optimal_loss,
        positive_own_control_information_sets=positive_own_controls,
        number_of_behavior_deviations=len(deviations),
        deviations=deviations,
        interpretation=[
            'Own realization reach is not joint reach under a particular attacker. Both are shown; zero-joint-reach deviations are off-profile responses only.',
            'The actual state and residual attack-budget posterior are evaluator-only quantities, never defender inputs.',
            'At a saved-profile tie, changing the immediate control may leave loss unchanged against that same attacker; the minimax effect concerns the attacker being allowed to best-respond again.',
            'The saved optimal controller is one LP optimum, not a unique policy or proof of an independently isolated causal memory mechanism.',
            'A query certifies the current state, not every subsequent state after fresh process noise and possible sensor corruption.',
            'All optimal/simple worst-case values are copied from prior validated LP/BR results. This audit itself computes only the saved joint profile and does not solve another LP.'])
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print(json.dumps(dict(status='completed', number_of_deviations=len(deviations),
                          positive_joint_reach_deviations=sum(row['positive_joint_reach'] for row in deviations),
                          saved_profile_value=direct_value, sources_unchanged=True,
                          output=str(OUTPUT)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
