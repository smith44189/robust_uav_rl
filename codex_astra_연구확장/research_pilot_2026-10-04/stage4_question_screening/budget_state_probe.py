"""Exact finite-game check: physical belief need not retain attack-budget evidence.

This is a standard information-state augmentation example, not a novelty claim.
Only this script and budget_state_probe_results.json are owned by this probe.
No neural training, simulator import, or existing experiment modifications.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
from scipy.optimize import linprog


HERE = Path(__file__).resolve().parent
P_ONE = F(1, 4)
QUERY_COST = F(1, 10)
ACTIONS = ('control_0', 'control_1', 'query_then_correct')
PLANS = list(product(ACTIONS, repeat=2))  # response to untrusted y=0 and y=1
ATTACKS = list(product((0, 1), repeat=2))  # flip a(x=0), flip a(x=1)


def rational(x):
    return F(float(x)).limit_denominator(1000000)


def as_str(x):
    return str(x)


def history_supports():
    """Enumerate ALL compatible hidden pasts, not just selected witnesses.

    At -1: y=z XOR a is observed, no query. u=y; physical post-state z XOR u.
    At 0: fair full-support process bit w produces z0. Again u0=y0.
    Trusted query observes post-control state r0=z0 XOR u0=a0.
    A known corrective control r0 then resets the physical state to zero.
    Total flips across past and future are at most one.
    """
    histories = dict(
        no_spending_certified=dict(y_minus1=0, y0=0, trusted_post_control_state=0),
        budget_exhausted_certified=dict(y_minus1=0, y0=0, trusted_post_control_state=1))
    results = {}
    for name, observed in histories.items():
        witnesses = []
        for zminus, w0, aminus, a0 in product((0, 1), repeat=4):
            if aminus+a0 > 1:
                continue
            yminus = zminus ^ aminus
            uminus = yminus
            postminus = zminus ^ uminus
            z0 = postminus ^ w0
            y0 = z0 ^ a0
            u0 = y0
            trusted = z0 ^ u0
            if (yminus, y0, trusted) != (observed['y_minus1'], observed['y0'], observed['trusted_post_control_state']):
                continue
            corrected = trusted ^ trusted
            witnesses.append(dict(z_minus1=zminus, process_bit_0=w0, attack_minus1=aminus,
                                  z0=z0, attack0=a0, post_control_state=trusted,
                                  corrective_control=trusted, current_state=corrected,
                                  remaining_attack_budget=1-aminus-a0))
        assert witnesses
        remaining = sorted({w['remaining_attack_budget'] for w in witnesses})
        results[name] = dict(observed_history=observed, witnesses=witnesses,
                             current_physical_state_belief={'0': '1'},
                             remaining_queries=1, minimum_past_budget_spent=1-max(remaining),
                             feasible_remaining_attack_budgets=remaining)
    return results


def payoff(plan, attack, p=P_ONE, c=QUERY_COST):
    value = F(0)
    for x, probability in [(0, 1-p), (1, p)]:
        y = x ^ attack[x]
        decision = plan[y]
        if decision == 'query_then_correct':
            # Query is chosen after y and after attack commitment. It observes
            # x exactly, and the optimal post-query control is u=x.
            stage_cost = c
        else:
            u = int(decision[-1])
            stage_cost = F(x ^ u)
        value += probability*stage_cost
    return value


def matrix(remaining, p=P_ONE, c=QUERY_COST):
    # Attacks are COUNTERFACTUAL mappings. Only the action at realized x costs
    # budget, so mapping (1,1) spends one flip, not two, on every realized path.
    admissible = [a for a in ATTACKS if all(bit <= max(remaining) for bit in a)]
    return [[payoff(plan, a, p, c) for a in admissible] for plan in PLANS], admissible


def solve_exact_game(M):
    """Find candidate strategies with LP; verify optimality using exact rationals.

    Defender minimizes, attacker maximizes. A rational primal/dual certificate
    with equal exact payoffs proves the reported finite matrix-game value. LP
    floating tolerances do not substitute for the rational certificate.
    """
    values = np.asarray(M, float)
    n, m = values.shape
    primal = linprog(np.r_[np.zeros(n), 1.],
                     A_ub=np.c_[values.T, -np.ones(m)], b_ub=np.zeros(m),
                     A_eq=np.array([[1.]*n+[0.]]), b_eq=[1.],
                     bounds=[(0., None)]*n+[(None, None)], method='highs')
    assert primal.success, primal.message
    dual = linprog(np.r_[np.zeros(m), -1.],
                   A_ub=np.c_[-values, np.ones(n)], b_ub=np.zeros(n),
                   A_eq=np.array([[1.]*m+[0.]]), b_eq=[1.],
                   bounds=[(0., None)]*m+[(None, None)], method='highs')
    assert dual.success, dual.message
    p = [rational(x) for x in primal.x[:-1]]
    q = [rational(x) for x in dual.x[:-1]]
    assert sum(p) == 1 and sum(q) == 1 and min(p) >= 0 and min(q) >= 0
    col_payoffs = [sum(p[i]*M[i][j] for i in range(n)) for j in range(m)]
    row_payoffs = [sum(M[i][j]*q[j] for j in range(m)) for i in range(n)]
    upper, lower = max(col_payoffs), min(row_payoffs)
    assert upper == lower, dict(primal_upper=str(upper), dual_lower=str(lower))
    assert abs(float(upper)-primal.fun) < 1e-9 and abs(float(lower)+dual.fun) < 1e-9
    return dict(value=as_str(upper), value_float=float(upper), exact_certificate_passed=True,
                defender_probabilities=list(map(as_str, p)), attacker_probabilities=list(map(as_str, q)),
                primal_column_payoffs=list(map(as_str, col_payoffs)), dual_row_payoffs=list(map(as_str, row_payoffs)),
                primal_numerical_value=float(primal.fun), dual_numerical_value=float(-dual.fun),
                best_pure_value=str(min(max(row) for row in M)),
                best_pure_plans=[i for i, row in enumerate(M) if max(row) == min(max(r) for r in M)])


def main():
    supports = history_supports()
    uncertain = supports['no_spending_certified']
    exhausted = supports['budget_exhausted_certified']
    assert uncertain['feasible_remaining_attack_budgets'] == [0, 1]
    assert exhausted['feasible_remaining_attack_budgets'] == [0]
    assert uncertain['current_physical_state_belief'] == exhausted['current_physical_state_belief']
    assert uncertain['remaining_queries'] == exhausted['remaining_queries'] == 1
    solved = {}
    matrices = {}
    for name, history in supports.items():
        M, attacks = matrix(history['feasible_remaining_attack_budgets'])
        matrices[name] = M
        solved[name] = dict(attacks=[list(a) for a in attacks], payoff_matrix=[[str(v) for v in row] for row in M], **solve_exact_game(M))
    assert solved['budget_exhausted_certified']['value'] == '0'
    assert solved['no_spending_certified']['value'] == '1/10'
    trust_index = PLANS.index(('control_0', 'control_1'))
    query_index = PLANS.index(('query_then_correct', 'query_then_correct'))
    assert solved['budget_exhausted_certified']['best_pure_plans'] == [trust_index]
    assert solved['no_spending_certified']['best_pure_plans'] == [query_index]

    # A constructive exact dual proves unique history-aware decisions even when
    # private randomization is allowed: force y=0 or y=1 with probability 1/2.
    # Both observations then hide x, whose prior is the same Bernoulli(1/4).
    uncertain_matrix = matrices['no_spending_certified']
    dual_const_observation = [F(0), F(1, 2), F(1, 2), F(0)]
    lower_per_plan = [sum(a*b for a, b in zip(row, dual_const_observation)) for row in uncertain_matrix]
    assert lower_per_plan[query_index] == QUERY_COST
    assert all(v > QUERY_COST for i, v in enumerate(lower_per_plan) if i != query_index)
    zero_matrix = matrices['budget_exhausted_certified']
    assert all(row[0] > 0 for i, row in enumerate(zero_matrix) if i != trust_index)

    # Strong compressed-state comparator: optimize over ALL mixed policies whose
    # y-contingent plan must be shared by histories with identical physical belief
    # and identical remaining query count. No hand-picked weak baseline.
    # Payoff is conditional future regret, relative to each history's own optimum.
    regret_matrix = [[zero_matrix[i][0]]+[v-QUERY_COST for v in uncertain_matrix[i]] for i in range(len(PLANS))]
    compressed_regret = solve_exact_game(regret_matrix)
    assert compressed_regret['value'] == '3/40'
    # Absolute worst-case over the two histories is NOT improved in this toy:
    # the always-query compressed policy already achieves 1/10.
    absolute_matrix = [[zero_matrix[i][0]]+uncertain_matrix[i] for i in range(len(PLANS))]
    compressed_absolute = solve_exact_game(absolute_matrix)
    assert compressed_absolute['value'] == '1/10'

    sweep = []
    for c in [F(1, 100), F(1, 20), F(1, 10), F(1, 5), F(249, 1000), F(1, 4), F(3, 10)]:
        M, _ = matrix([0, 1], c=c)
        solution = solve_exact_game(M)
        assert F(solution['value']) == min(c, P_ONE)
        sweep.append(dict(query_cost=str(c), value=solution['value'], optimal_pure_plan_indices=solution['best_pure_plans']))
    result = dict(
        status='completed', created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        interpretation='Classical information-state augmentation sanity check; no novelty or learning-necessity claim.',
        protocol=dict(
            physical_state='Binary position x; binary control u gives post-control state x XOR u; desired state is 0.',
            past_t_minus1='Hidden initial z in {0,1}; observe y=z XOR a; apply u=y; no trusted query. Full-support process bit then produces next state.',
            past_t0='Observe y0=z0 XOR a0; apply u0=y0. Trusted query measures post-control state r0=z0 XOR u0=a0. Apply corrective control r0, giving current state exactly0.',
            total_attack_budget='Across t=-1,0,1: sum of realized sensor flips <=1, pathwise; attacker chooses causal binary sensor flips.',
            total_query_budget=2, past_queries_used=1, remaining_queries=1,
            query_cost=str(QUERY_COST), query_cost_reason='Strictly positive acquisition cost prevents a free last-stage query from making both choices trivially optimal.',
            future_process='From current state0, fresh independent w1~Bernoulli(1/4) gives pre-control x1=w1.',
            future_order=['Nature draws x1.', 'Attacker observes x1 and commits sensor flip a1 within remaining budget.',
                          'Defender observes y1=x1 XOR a1.', 'Defender chooses whether to spend its final trusted query.',
                          'If queried, exact x1 is returned.', 'Defender chooses u1.', 'Post-control state is x1 XOR u1; episode ends.'],
            future_cost='1{post-control state=1} + (1/10)*query. Reported values exclude already incurred prefix costs and the common past query fee.',
            controller_information='Known dynamics, total budgets, y history, own controls, trusted query results. Physical-belief compression retains only current physical belief, time, and remaining query count.',
            adversary_information='True physical states, its actual residual budget, public past and defender strategy; not defender private random draws. Current sensor flip is committed before query decision.',
            costs_as_observations='Truth-based stage costs are evaluation-only and are not supplied as online observations. No reward/state leak before a query.',
            ambiguity='Worst case over hidden pasts compatible with each observed history and over causal future attacks. Histories need only be admissible, not optimal past behavior by one fixed adversary.',
            plan_reduction='After an exact final query, u=x1 strictly dominates an incorrect action. Thus 3 actions per observed bit enumerate all undominated deterministic continuation plans; mixing over all9 allows private randomization.'),
        history_supports=supports,
        plans=[dict(index=i, when_y0=p[0], when_y1=p[1]) for i, p in enumerate(PLANS)],
        exact_games=solved,
        strict_decision_certificate=dict(exhausted_unique_plan_index=trust_index, uncertain_unique_plan_index=query_index,
            uncertain_attacker_distribution=list(map(str, dual_const_observation)), expected_cost_each_defender_plan=list(map(str, lower_per_plan)),
            exact_rational_checks_passed=True),
        best_physical_belief_only_worst_history_conditional_regret=compressed_regret,
        best_physical_belief_only_absolute_worst_history_cost=compressed_absolute,
        query_cost_sweep=sweep,
        conclusions=[
            'Both histories give current physical belief delta0, the same time, and one remaining query.',
            'History without a certified flip permits residual attack budget {0,1}; the other certifies exhausted budget {0}.',
            'Unique optimal conditional continuation: query for either observation in the uncertain-budget history; trust y and never query in the exhausted history.',
            'The best randomized common plan based only on compressed physical belief has worst-history conditional regret exactly3/40; history-aware augmented information state has0.',
            'Absolute worst-case future cost across both histories is1/10 for BOTH representations; this example does not establish improvement of the global minimax value.',
            'A standard exact controller on the joint physical/budget information state suffices; no learned memory, nonlinear control, or new theorem is needed.'],
        limitations=[
            'Tiny binary model with a final-stage decision and an explicit query acquisition fee; it does not solve general multi-query scheduling.',
            'The trusted corrective reset and positive query cost are declared model components.',
            'Compatible-state support is used for the hidden past; no Bayesian model of attacker intent is assumed.',
            'Conditional sufficiency failure and regret are shown; general performance, noise robustness, and a publishable novelty gap are not shown.'])
    output = HERE/'budget_state_probe_results.json'
    assert not output.exists(), 'Use a fresh output name rather than overwrite prior evidence.'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(dict(status=result['status'], all_exact_certificates_passed=True,
        values={k:v['value'] for k,v in solved.items()}, compressed_worst_conditional_regret=compressed_regret['value'],
        compressed_absolute_worst_cost=compressed_absolute['value'], query_cost_sweep=sweep), indent=2))


if __name__ == '__main__':
    main()
