"""Exact one-coin query-family calculation for the declared H3 mechanism probe.

No policy coefficient from the full LP enters this optimization. The only
parameter theta affects a query draw at t=0. Later attacker decisions may react
to that public draw and to observed state; they cannot predict its realization.
The resulting value is a weighted sum of upper envelopes of affine functions.
This is an elementary finite-game calculation, not a novelty claim.
"""

from datetime import datetime, timezone
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
H = 3
P = F(1, 10)
WEIGHTS = (F(1, 5), F(1, 5), F(1))
CONTROL_COST = F(1, 20)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(None)
def continuation(t, post, attacks_left, queries_left, certified, first_y):
    """Exact worst continuation after t=0 for the declared fixed controller.

    State here is the EVALUATOR's state, known to the attacker. Defender actions
    below use only y, queried x when q=1, public time, remaining own queries,
    its remembered first y, and the certificate derived from a past query.
    """
    if t == H:
        return F(0)
    total = F(0)
    for w, chance in ((0, 1-P), (1, P)):
        x = post ^ w
        attacks = []
        for a in range(min(1, attacks_left)+1):
            y = x ^ a
            q = int(queries_left > 0 and (t == H-1 or (t == 1 and first_y == 0 and y == 1)))
            u = x if q else (y if certified else 0)
            next_post = x ^ u
            next_certified = certified or bool(q and y != x)
            loss = WEIGHTS[t]*next_post + CONTROL_COST*u
            attacks.append(loss + continuation(t+1, next_post, attacks_left-a,
                                                 queries_left-q, next_certified, first_y))
        total += chance*max(attacks)
    return total


def initial_affine_lines():
    """Return intercept/slope for each (initial true state, first attack).

    t=0 attack is chosen BEFORE the theta coin. The attacker can subsequently
    adapt to q, so each q branch has its own optimal continuation value.
    """
    result = {}
    for x in (0, 1):
        lines = []
        for attack in (0, 1):
            y = x ^ attack
            branch_values = []
            for q in (0, 1):
                u = x if q else 0
                post = x ^ u
                certified = bool(q and y != x)
                branch_values.append(WEIGHTS[0]*post+CONTROL_COST*u+
                                     continuation(1, post, 1-attack, 1-q, certified, y))
            intercept = branch_values[0]
            slope = branch_values[1]-branch_values[0] if y == 1 else F(0)
            lines.append(dict(attack=attack, cheap_y=y, intercept=intercept, slope=slope,
                              noquery_branch=branch_values[0], query_branch=branch_values[1]))
        result[x] = lines
    return result


def envelope(theta, lines):
    return sum(chance*max(row['intercept']+row['slope']*theta for row in lines[x])
               for x, chance in ((0, 1-P), (1, P)))


def exact_envelope_optimization(lines):
    points = {F(0), F(1)}
    for group in lines.values():
        for left_index, left in enumerate(group):
            for right in group[left_index+1:]:
                difference = left['slope']-right['slope']
                if difference:
                    intersection = (right['intercept']-left['intercept'])/difference
                    if 0 <= intersection <= 1:
                        points.add(intersection)
    points = sorted(points)
    segments = []
    for lower, upper in zip(points, points[1:]):
        middle = (lower+upper)/2
        active = {x: max(group, key=lambda row: row['intercept']+row['slope']*middle)
                  for x, group in lines.items()}
        intercept = (1-P)*active[0]['intercept']+P*active[1]['intercept']
        slope = (1-P)*active[0]['slope']+P*active[1]['slope']
        assert intercept+slope*middle == envelope(middle, lines)
        segments.append(dict(lower=lower, upper=upper, intercept=intercept, slope=slope,
                             active_attacks={x: row['attack'] for x, row in active.items()}))
    minimum = min(envelope(theta, lines) for theta in points)
    minimizing_points = [theta for theta in points if envelope(theta, lines) == minimum]
    minimizing_intervals = [dict(lower=s['lower'], upper=s['upper']) for s in segments
                            if s['slope'] == 0 and s['intercept'] == minimum]
    assert all(a['slope'] <= b['slope'] for a, b in zip(segments, segments[1:]))
    return dict(minimum=minimum, breakpoints=points, minimizing_points=minimizing_points,
                minimizing_intervals=minimizing_intervals, segments=segments)


def direct_tree_value(theta):
    """Independent full chance/attack/query recursion, without affine lines.

    Unlike continuation(), this starts before the first chance draw and sums
    the actual query randomization after each candidate committed attack.
    """
    @lru_cache(None)
    def walk(t, previous, c, b, certified, initial_message):
        if t == 3:
            return F(0)
        expectation = F(0)
        for disturbance in (0, 1):
            physical = previous ^ disturbance
            nature_probability = P if disturbance else 1-P
            attack_values = []
            for corrupt in range(c+1):  # c is always 0 or 1 in this probe
                message = physical ^ corrupt
                first_message = message if t == 0 else initial_message
                if b == 0:
                    query_choices = [(0, F(1))]
                elif t == 0:
                    query_choices = [(0, 1-theta), (1, theta)] if message == 1 else [(0, F(1))]
                else:
                    query = int(t == 2 or (t == 1 and first_message == 0 and message == 1))
                    query_choices = [(query, F(1))]
                conditioned_attack = F(0)
                for queried, query_probability in query_choices:
                    if queried:
                        action = physical  # permitted exact query result
                    elif certified:
                        action = message
                    else:
                        action = 0
                    certificate = certified or bool(queried and message != physical)
                    successor = physical ^ action
                    cost = WEIGHTS[t]*successor+CONTROL_COST*action
                    conditioned_attack += query_probability*(cost+walk(
                        t+1, successor, c-corrupt, b-queried, certificate, first_message))
                attack_values.append(conditioned_attack)
            expectation += nature_probability*max(attack_values)
        return expectation
    return walk(0, 0, 1, 1, False, None)


def serial(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    return value


def main():
    output = HERE/'theory_probe_results.json'
    if output.exists():
        raise FileExistsError('Refusing to overwrite prior evidence')
    protocol = HERE/'theory_probe_protocol.json'
    hashes_before = {'theory_probe.py': sha(Path(__file__)), 'theory_probe_protocol.json': sha(protocol)}
    lines = initial_affine_lines()
    solution = exact_envelope_optimization(lines)
    check_points = set(F(k, 100) for k in range(101)) | set(solution['breakpoints'])
    check_points.update((s['lower']+s['upper'])/2 for s in solution['segments'])
    for theta in check_points:
        direct = direct_tree_value(theta)
        assert envelope(theta, lines) == direct, (theta, envelope(theta, lines), direct)
    # This reference is read only AFTER the independently declared family has
    # been optimized. No saved LP action probability is read anywhere.
    reference_path = HERE.parent/'stage5_exact_query_game'/'h3_reference'/'cases'/'h3_p10_delayed_c1_b1'/'result.json'
    reference = json.loads(reference_path.read_text(encoding='utf8'))
    optimum = reference['methods']['full_history_optimal']['value']
    fixed = reference['methods']['best_fixed_schedule']['value']
    candidate = float(solution['minimum'])
    comparison = dict(reference_sha256=sha(reference_path), reference_path=str(reference_path),
                      full_LP_value_as_saved=optimum, best_fixed_value_as_saved=fixed,
                      exact_family_value=candidate, remaining_gap_to_full_LP=candidate-optimum,
                      original_fixed_gap=fixed-optimum,
                      fraction_of_original_gap_closed=(fixed-candidate)/(fixed-optimum),
                      saved_policy_probabilities_used=False)
    hashes_after = {'theory_probe.py': sha(Path(__file__)), 'theory_probe_protocol.json': sha(protocol)}
    assert hashes_before == hashes_after
    result = dict(status='completed', created_utc=datetime.now(timezone.utc).isoformat(),
                  source_hashes=hashes_before, initial_state_affine_lines=lines,
                  exact_optimization=solution, independent_direct_tree_checks=len(check_points),
                  checked_theta_values=sorted(check_points), all_exact_checks_passed=True,
                  continuation_dp_states=continuation.cache_info().currsize,
                  comparison_only_after_optimization=comparison,
                  interpretation=[
                      'B=1 leaves no query decision after any trusted query result. This cannot demonstrate allocation of later queries based on certified attack consumption.',
                      'A certificate can still change future control: when the sole attack is detected, subsequent cheap sensor labels are clean.',
                      'This one-coin family and its explicit one-flag controller are fixed independently of the saved full LP policy probabilities.',
                      'The full minimizer interval must be reported, not a fitted single theta.',
                      'Any residual gap is relative to this declared policy/controller class; standard exact DP and an affine-envelope calculation are not new research contributions.'])
    output.write_text(json.dumps(serial(result), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print(json.dumps(serial(dict(status=result['status'], minimum=solution['minimum'],
                               minimizing_intervals=solution['minimizing_intervals'], segments=solution['segments'],
                               exact_tree_checks=len(check_points), comparison=comparison)), indent=2))


if __name__ == '__main__':
    main()
