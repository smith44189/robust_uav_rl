"""Exact finite-horizon query/control game in sparse sequence form.

This module implements a declared finite game, not a new solution concept.
Both players have perfect recall. Defender information contains observations,
own actions and exact queried states, never unqueried true states, costs, or
the remaining attack budget. The attacker acts before the current query.

Public API
----------
GameSpec(horizon, p, weights, attack_budget, query_budget, control_cost=.05,
         initial_support=None, initial_observation=None)
build_game(spec) -> Game
solve_game(game, defender_equalities=None, attacker_equalities=None,
           options=None, method='highs', check_tolerance=1e-7) -> dict

A has defender sequences as rows and attacker sequences as columns. E x=e
and F y=f are realization-flow constraints, including the empty sequence.
Every info dict has parent_sequence and actions={action: child_sequence}.
Defender info phases are 'query' and 'control'; history is a tuple of previous
(y, q, queried_x_or_None, u) tuples. Current fields are separate from history.
An added fixed query rule is an equality x_child - probability*x_parent = 0.
Pass extra equalities as (scipy.sparse matrix, one-dimensional rhs). The solver
augments both the primal and its mathematical dual, so constrained solutions
retain the same saddle-point and residual checks.

The root sequence has index 0. Realization plans are NumPy arrays. Metadata
and arrays are kept in memory; this module does not write experiment outputs.
Running it as a script performs only small H=1/H=2 engineering sanity checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


@dataclass(frozen=True)
class GameSpec:
    horizon: int
    p: float
    weights: Sequence[float]
    attack_budget: int
    query_budget: int
    control_cost: float = 0.05
    initial_support: Sequence[tuple[int, int]] | None = None
    initial_observation: int | None = None

    def __post_init__(self):
        for name in ('horizon', 'attack_budget', 'query_budget'):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
                raise TypeError(f'{name} must be an integer')
        if self.horizon < 1:
            raise ValueError('horizon must be positive')
        if self.attack_budget < 0 or self.query_budget < 0:
            raise ValueError('budgets must be nonnegative')
        if not np.isfinite(self.p) or not 0 <= self.p <= 1:
            raise ValueError('p must be in [0,1]')
        weights = tuple(float(w) for w in self.weights)
        if len(weights) != self.horizon or any(not np.isfinite(w) or w < 0 for w in weights):
            raise ValueError('weights must contain horizon finite nonnegative values')
        if not np.isfinite(self.control_cost) or self.control_cost < 0:
            raise ValueError('control_cost must be finite and nonnegative')
        object.__setattr__(self, 'weights', weights)
        object.__setattr__(self, 'p', float(self.p))
        object.__setattr__(self, 'control_cost', float(self.control_cost))
        if self.initial_support is None:
            if self.initial_observation is not None:
                raise ValueError('initial_observation requires initial_support')
        else:
            if self.initial_observation not in (0, 1):
                raise ValueError('initial_support requires a binary initial_observation')
            support = []
            for pair in self.initial_support:
                if len(pair) != 2 or any(not isinstance(v, (int, np.integer)) for v in pair):
                    raise ValueError('initial_support entries must be integer (state, remaining_budget) pairs')
                x, c = map(int, pair)
                if x not in (0, 1) or c < 0 or c > self.attack_budget:
                    raise ValueError('initial_support state/budget out of range')
                support.append((x, c))
            if not support:
                raise ValueError('initial_support must not be empty')
            object.__setattr__(self, 'initial_support', tuple(sorted(set(support))))
            object.__setattr__(self, 'initial_observation', int(self.initial_observation))


@dataclass
class Game:
    spec: GameSpec
    A: sparse.csr_matrix
    E: sparse.csr_matrix
    F: sparse.csr_matrix
    e: np.ndarray
    f: np.ndarray
    defender_infos: list[dict[str, Any]]
    attacker_infos: list[dict[str, Any]]
    defender_sequences: list[dict[str, Any]]
    attacker_sequences: list[dict[str, Any]]
    stats: dict[str, Any] = field(default_factory=dict)


class _PlayerTree:
    def __init__(self, player):
        self.player = player
        self.infos = []
        self.sequences = [dict(id=0, info_id=None, parent_sequence=None, action=None)]
        self.by_key = {}

    def get_info(self, key, parent, legal_actions, **metadata):
        if key in self.by_key:
            info = self.infos[self.by_key[key]]
            # This is an operational perfect-recall check, not an assumption
            # that differently hidden physical nodes must be separate infos.
            assert info['parent_sequence'] == parent, ('imperfect recall', key)
            assert tuple(info['actions']) == tuple(legal_actions)
            for name, value in metadata.items():
                assert info[name] == value, ('inconsistent observable metadata', key, name)
            info['node_count'] += 1
            return info
        info_id = len(self.infos)
        children = {}
        for action in legal_actions:
            child = len(self.sequences)
            self.sequences.append(dict(id=child, info_id=info_id, parent_sequence=parent, action=action))
            children[action] = child
        info = dict(id=info_id, key=key, player=self.player, parent_sequence=parent,
                    actions=children, node_count=1, **metadata)
        self.by_key[key] = info_id
        self.infos.append(info)
        return info

    def flow(self):
        rows, cols, values = [0], [0], [1.]
        for info in self.infos:
            row = info['id'] + 1
            rows.append(row)
            cols.append(info['parent_sequence'])
            values.append(-1.)
            for child in info['actions'].values():
                rows.append(row)
                cols.append(child)
                values.append(1.)
        shape = (len(self.infos)+1, len(self.sequences))
        matrix = sparse.coo_matrix((values, (rows, cols)), shape=shape).tocsr()
        rhs = np.zeros(shape[0])
        rhs[0] = 1.
        return matrix, rhs


def build_game(spec: GameSpec) -> Game:
    """Enumerate the full game and merge only identical information sets.

    Independent chance draws have fixed probability p. They are not adversarial
    disturbances. Zero-probability chance branches are omitted. An attack is
    charged when the sensor bit changes, including when a later query reveals
    the truth. An exact query does not move the state; control always follows.

    Optional initial_support is a separate conservative local-planning model:
    the current cheap observation has ALREADY been committed, and the attacker
    first selects a possible (current state, residual attack budget) pair. This
    artificial selection costs no attack budget. Query/control t=0 follow with
    fixed initial_observation, without an initial chance draw or sensor attack.
    Later steps use the ordinary dynamics. This worst-support root is not the
    exact posterior information state of the original stochastic game.
    """
    if not isinstance(spec, GameSpec):
        raise TypeError('spec must be a GameSpec')
    started = perf_counter()
    defender, attacker = _PlayerTree('defender'), _PlayerTree('attacker')
    payoff_rows, payoff_cols, payoff_values = [], [], []
    counts = dict(chance_nodes=0, terminal_nodes=0, nonzero_terminal_payoffs=0)

    def after_committed_observation(t, pre_state, c_left, b_left, public_history,
                                    true_history, defender_sequence, attacker_sequence,
                                    chance_probability, accumulated_cost, observed,
                                    attack_action):
        # Defender keys and metadata use only information available by this
        # phase. In particular, unqueried pre_state and remaining attack budget
        # must not enter a query/control key.
        query_key = ('query', t, public_history, observed)
        qi = defender.get_info(
            query_key, defender_sequence, (0, 1) if b_left else (0,),
            phase='query', t=t, history=public_history,
            current_y=observed, query_result=None, query_action=None, query_taken=None,
            remaining_queries=b_left)
        for query_action, query_sequence in qi['actions'].items():
            queried_state = pre_state if query_action else None
            control_key = ('control', t, public_history, observed,
                           query_action, queried_state)
            ci = defender.get_info(
                control_key, query_sequence, (0, 1),
                phase='control', t=t, history=public_history,
                current_y=observed, query_result=queried_state,
                query_action=query_action, query_taken=query_action,
                remaining_queries=b_left-query_action)
            for control, next_defender_sequence in ci['actions'].items():
                post_state = pre_state ^ control
                cost = spec.weights[t]*post_state + spec.control_cost*control
                next_public = public_history+((observed, query_action, queried_state, control),)
                # True history is private to the attacker. queried_state is
                # redundant there, but records exactly what was public.
                next_true = true_history+((pre_state, attack_action, observed,
                                          query_action, queried_state, control, post_state),)
                stage(t+1, post_state, c_left, b_left-query_action, next_public, next_true,
                      next_defender_sequence, attacker_sequence, chance_probability,
                      accumulated_cost+cost)

    def stage(t, previous_post_state, c_left, b_left, public_history,
              true_history, defender_sequence, attacker_sequence,
              chance_probability, accumulated_cost):
        if t == spec.horizon:
            counts['terminal_nodes'] += 1
            if accumulated_cost:
                payoff_rows.append(defender_sequence)
                payoff_cols.append(attacker_sequence)
                payoff_values.append(chance_probability*accumulated_cost)
                counts['nonzero_terminal_payoffs'] += 1
            return
        counts['chance_nodes'] += 1
        for disturbance, probability in ((0, 1-spec.p), (1, spec.p)):
            if probability == 0:
                continue
            pre_state = previous_post_state ^ disturbance
            # true_history contains the attacker's own actions, all true states,
            # and the complete past public history. No future q/u is included.
            attack_key = ('attack', t, true_history, pre_state)
            ai = attacker.get_info(
                attack_key, attacker_sequence, (0, 1) if c_left else (0,),
                phase='attack', t=t, history=true_history,
                public_history=public_history, current_state=pre_state,
                remaining_attack_budget=c_left, remaining_queries=b_left)
            for attack_action, next_attack_sequence in ai['actions'].items():
                observed = pre_state ^ attack_action
                after_committed_observation(
                    t, pre_state, c_left-attack_action, b_left, public_history,
                    true_history, defender_sequence, next_attack_sequence,
                    chance_probability*probability, accumulated_cost, observed, attack_action)

    if spec.initial_support is None:
        stage(0, 0, spec.attack_budget, spec.query_budget, (), (), 0, 0, 1., 0.)
    else:
        root = attacker.get_info(
            ('initial_support_choice',), 0, spec.initial_support,
            phase='initial_support_choice', t=0, history=(), public_history=(),
            current_state=None, remaining_attack_budget=None,
            remaining_queries=spec.query_budget)
        for (initial_state, c_left), sequence in root['actions'].items():
            # Preserve the artificial choice in the attacker's private recall.
            # x XOR y records the already committed sensor flip; its budget was
            # already accounted for in c_left and is not charged here again.
            private_prefix = (('initial_support', initial_state, c_left),)
            after_committed_observation(
                0, initial_state, c_left, spec.query_budget, (), private_prefix,
                0, sequence, 1., 0., spec.initial_observation,
                initial_state ^ spec.initial_observation)
    A = sparse.coo_matrix((payoff_values, (payoff_rows, payoff_cols)),
                          shape=(len(defender.sequences), len(attacker.sequences))).tocsr()
    A.sum_duplicates()
    A.eliminate_zeros()
    E, e = defender.flow()
    F, f = attacker.flow()
    stats = dict(**counts, defender_infos=len(defender.infos), attacker_infos=len(attacker.infos),
                 defender_sequences=A.shape[0], attacker_sequences=A.shape[1],
                 payoff_nonzeros=A.nnz, build_seconds=perf_counter()-started,
                 initial_known_post_state=0 if spec.initial_support is None else None,
                 initial_support_mode=spec.initial_support is not None,
                 chance_zero_probability_branches_omitted=True)
    return Game(spec, A, E, F, e, f, defender.infos, attacker.infos,
                defender.sequences, attacker.sequences, stats)


def _augment_flow(matrix, rhs, extra, label):
    if extra is None:
        return matrix, rhs
    if not isinstance(extra, tuple) or len(extra) != 2:
        raise TypeError(f'{label} must be (matrix, rhs)')
    addition = sparse.csr_matrix(extra[0], dtype=float)
    addition_rhs = np.asarray(extra[1], dtype=float).reshape(-1)
    if addition.shape != (len(addition_rhs), matrix.shape[1]):
        raise ValueError(f'{label} shape must be ({len(addition_rhs)}, {matrix.shape[1]})')
    if not np.all(np.isfinite(addition.data)) or not np.all(np.isfinite(addition_rhs)):
        raise ValueError(f'{label} must be finite')
    return sparse.vstack((matrix, addition), format='csr'), np.r_[rhs, addition_rhs]


def _max_abs(array):
    return float(np.max(np.abs(array), initial=0.))


def _positive_violation(array):
    return float(max(0., np.max(array, initial=0.)))


def solve_game(game: Game, defender_equalities=None, attacker_equalities=None,
               options: Mapping[str, Any] | None = None, method='highs',
               check_tolerance=1e-7) -> dict[str, Any]:
    """Solve independent sparse primal/dual LPs and check their certificates.

    defender_equalities and attacker_equalities restrict realization plans;
    each is (additional_matrix, additional_rhs). Their constraints are also
    inserted into the opposing LP's free dual variables. This matters when
    optimizing controls subject to a fixed query rule: solving the original
    unconstrained dual would be the wrong certificate.

    value is the primal upper bound and value_lower is the independent dual
    lower bound. Residuals and their tolerance are reported without clipping
    negative realization entries. The floating LP solution is not described as
    a rational exact certificate; 'exact game' refers to full finite-game
    representation rather than sampled or approximate adversary search.
    """
    if not np.isfinite(check_tolerance) or check_tolerance <= 0:
        raise ValueError('check_tolerance must be finite and positive')
    started = perf_counter()
    A = game.A
    E, e = _augment_flow(game.E, game.e, defender_equalities, 'defender_equalities')
    F, f = _augment_flow(game.F, game.f, attacker_equalities, 'attacker_equalities')
    nd, na = A.shape
    ne, nf = len(e), len(f)
    solver_options = dict(presolve=True, primal_feasibility_tolerance=1e-9,
                          dual_feasibility_tolerance=1e-9, ipm_optimality_tolerance=1e-10)
    solver_options.update(options or {})
    primal_start = perf_counter()
    primal = linprog(
        np.r_[np.zeros(nd), f],
        A_ub=sparse.hstack((A.T, -F.T), format='csr'), b_ub=np.zeros(na),
        A_eq=sparse.hstack((E, sparse.csr_matrix((ne, nf))), format='csr'), b_eq=e,
        bounds=[(0., None)]*nd+[(None, None)]*nf,
        method=method, options=solver_options)
    primal_seconds = perf_counter()-primal_start
    if not primal.success:
        raise RuntimeError(f'Defender LP failed: status {primal.status}: {primal.message}')
    dual_start = perf_counter()
    dual = linprog(
        np.r_[np.zeros(na), -e],
        A_ub=sparse.hstack((-A, E.T), format='csr'), b_ub=np.zeros(nd),
        A_eq=sparse.hstack((F, sparse.csr_matrix((nf, ne))), format='csr'), b_eq=f,
        bounds=[(0., None)]*na+[(None, None)]*ne,
        method=method, options=solver_options)
    dual_seconds = perf_counter()-dual_start
    if not dual.success:
        raise RuntimeError(f'Attacker LP failed: status {dual.status}: {dual.message}')
    x, v = primal.x[:nd], primal.x[nd:]
    y, w = dual.x[:na], dual.x[na:]
    upper, lower = float(f@v), float(e@w)
    paired_payoff = float(x@(A@y))
    residuals = dict(
        defender_flow=_max_abs(E@x-e), attacker_flow=_max_abs(F@y-f),
        defender_original_flow=_max_abs(game.E@x-game.e), attacker_original_flow=_max_abs(game.F@y-game.f),
        defender_nonnegativity=_positive_violation(-x), attacker_nonnegativity=_positive_violation(-y),
        primal_inequality=_positive_violation(A.T@x-F.T@v),
        dual_inequality=_positive_violation(E.T@w-A@y),
        duality_gap=upper-lower, duality_gap_absolute=abs(upper-lower),
        paired_payoff_minus_upper=abs(paired_payoff-upper), paired_payoff_minus_lower=abs(paired_payoff-lower))
    maximum = max(abs(number) for number in residuals.values())
    # One declared absolute numerical tolerance, with no outcome-dependent
    # threshold relaxation. Failed checks raise rather than silently pass.
    if maximum > check_tolerance:
        raise ArithmeticError(f'LP certificate residual {maximum} exceeds {check_tolerance}: {residuals}')
    return dict(value=upper, value_upper=upper, value_lower=lower,
                paired_payoff=paired_payoff, defender_realization=x, attacker_realization=y,
                defenderrealization=x, attackerrealization=y,
                primal_attacker_flow_potentials=v, dual_defender_flow_potentials=w,
                residuals=residuals, check_tolerance=check_tolerance,
                checks_passed=True, maximum_residual=maximum,
                timing=dict(primal_seconds=primal_seconds, dual_seconds=dual_seconds,
                            total_seconds=perf_counter()-started),
                lp_sizes=dict(defender_variables=nd+nf, attacker_variables=na+ne,
                              defender_flow_rows=ne, attacker_flow_rows=nf),
                primal_status=primal.message, dual_status=dual.message,
                primal_iterations=int(primal.nit), dual_iterations=int(dual.nit),
                method=method, solver_options=solver_options)


def _engineering_checks():
    cases = [
        ('H1_clean_sensor', GameSpec(1, .25, [1], 0, 0), .0125),
        ('H1_full_query', GameSpec(1, .25, [1], 1, 1), .0125),
        ('H1_untrusted_no_query', GameSpec(1, .25, [1], 1, 0), .25),
        ('H2_clean_sensor', GameSpec(2, .25, [1, 1], 0, 0), .025),
        ('H2_full_query', GameSpec(2, .25, [1, 1], 2, 2), .025),
    ]
    rows = []
    for name, spec, expected in cases:
        game = build_game(spec)
        result = solve_game(game)
        assert abs(result['value']-expected) < 1e-9, (name, result['value'], expected)
        rows.append(dict(name=name, value=result['value'], analytic_value=expected,
                         maximum_residual=result['maximum_residual'], stats=game.stats))
    # Explicit query equalities must produce the no-query analytic game,
    # while controls are still optimized at every information set.
    game = build_game(GameSpec(1, .25, [1], 1, 1))
    row_index, column_index, data, rhs = [], [], [], []
    for info in game.defender_infos:
        if info['phase'] == 'query' and 1 in info['actions']:
            row_index.append(len(rhs))
            column_index.append(info['actions'][1])
            data.append(1.)
            rhs.append(0.)
    G = sparse.coo_matrix((data, (row_index, column_index)), shape=(len(rhs), game.A.shape[0])).tocsr()
    constrained = solve_game(game, defender_equalities=(G, np.array(rhs)))
    assert abs(constrained['value']-.25) < 1e-9
    rows.append(dict(name='H1_query_forbidden_by_equalities', value=constrained['value'],
                     analytic_value=.25, maximum_residual=constrained['maximum_residual']))
    # Local support states are adversarial choices, not a Bayesian posterior.
    for b, expected in ((0, .525), (1, .05)):
        local = build_game(GameSpec(1, .25, [1], 1, b,
                                   initial_support=((0, 0), (1, 1)), initial_observation=0))
        solution = solve_game(local)
        assert abs(solution['value']-expected) < 1e-9
        assert local.stats['chance_nodes'] == 0
        rows.append(dict(name=f'H1_local_support_B{b}', value=solution['value'],
                         analytic_value=expected, maximum_residual=solution['maximum_residual']))
    return dict(status='engineering_passed', tests=rows, experiment_grid_not_run=True)


if __name__ == '__main__':
    print(json.dumps(_engineering_checks(), indent=2))
