"""Private mixture of all 16 deterministic H3 single-query triggers.

Bit ordering: (t,y) = (0,0),(0,1),(1,0),(1,1), in lexicographic
itertools.product((0,1), repeat=4) order. A type is sampled privately once;
type-conditioned control keeps the original full legal history. The original
attacker information sets are shared across all types and never reveal type.
This class is not asserted to represent every full-history query strategy.
"""

from itertools import product
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

STAGE5 = Path(__file__).resolve().parent.parent/'stage5_exact_query_game'
sys.path.insert(0, str(STAGE5))
from game import Game, GameSpec, build_game, solve_game  # noqa: E402

BIT_ORDER = ((0, 0), (0, 1), (1, 0), (1, 1))
TRIGGERS = tuple(product((0, 1), repeat=4))
TOLERANCE = 1e-7


def query_probability(spec, info, bits):
    assert info['phase'] == 'query'
    if info['remaining_queries'] == 0:
        return 0.
    if info['t'] == spec.horizon-1:
        return 1.
    # No true state, attack budget, query result, or hidden history is read.
    return float(bits[2*info['t']+info['current_y']])


def trigger_equalities(base, bits):
    rows, cols, values = [], [], []
    count = 0
    for info in base.defender_infos:
        if info['phase'] != 'query' or 1 not in info['actions']:
            continue
        q = query_probability(base.spec, info, bits)
        rows += [count, count]
        cols += [info['actions'][1], info['parent_sequence']]
        values += [1., -q]
        count += 1
    return sparse.coo_matrix((values, (rows, cols)), shape=(count, base.A.shape[0])).tocsr()


def build_trigger_mixture_game(base):
    """Return the expanded defender realization polytope and its metadata.

    E x_k=e lambda_k, G_k x_k=0, x_k/lambda_k>=0, sum lambda=1.
    The attacker retains the original F y=f and the payoff is sum x_k^T A y.
    H1 is allowed solely for the trivial analytic engineering sanity check;
    the declared audit cases all have H3,C1,B1.
    """
    if base.spec.horizon not in (1, 3) or base.spec.query_budget != 1:
        raise ValueError('Only H3 B1 audit or H1 B1 engineering models are supported')
    if base.spec.initial_support is not None:
        raise ValueError('The audit uses the original stochastic game, not a local support root')
    started = perf_counter()
    nd, na = base.A.shape
    nt = len(TRIGGERS)
    blocks, records = [], []
    lambda_rows, lambda_cols, lambda_values = [], [], []
    offset = 0
    for index, bits in enumerate(TRIGGERS):
        G = trigger_equalities(base, bits)
        block = sparse.vstack((base.E, G), format='csr')
        blocks.append(block)
        for row in np.flatnonzero(base.e):
            lambda_rows.append(offset+int(row))
            lambda_cols.append(index)
            lambda_values.append(-float(base.e[row]))
        records.append(dict(type_id=index, bits=list(bits), sequence_start=index*nd,
                            sequence_stop=(index+1)*nd, lambda_index=nt*nd+index,
                            constraint_start=offset, constraint_stop=offset+block.shape[0],
                            trigger_constraint_count=G.shape[0]))
        offset += block.shape[0]
    block_flow = sparse.block_diag(blocks, format='csr')
    lambda_flow = sparse.coo_matrix((lambda_values, (lambda_rows, lambda_cols)), shape=(offset, nt)).tocsr()
    flow = sparse.hstack((block_flow, lambda_flow), format='csr')
    total_weight = sparse.coo_matrix((np.ones(nt), (np.zeros(nt, dtype=int), np.arange(nt*nd, nt*nd+nt))),
                                     shape=(1, nt*nd+nt)).tocsr()
    E = sparse.vstack((flow, total_weight), format='csr')
    e = np.zeros(E.shape[0]); e[-1] = 1.
    A = sparse.vstack([base.A]*nt+[sparse.csr_matrix((nt, na))], format='csr')
    metadata = dict(bit_order=[list(item) for item in BIT_ORDER], triggers=[list(bits) for bits in TRIGGERS],
                    blocks=records, original_defender_sequences=nd, original_attacker_sequences=na,
                    type_count=nt, lambda_indices=list(range(nt*nd, nt*nd+nt)),
                    expanded_defender_variables=A.shape[0], expanded_defender_constraints=E.shape[0],
                    expanded_A_nonzeros=A.nnz, expanded_E_nonzeros=E.nnz,
                    build_seconds=perf_counter()-started,
                    original_attacker_information_preserved=True,
                    defender_control_information='full original legal history plus its privately sampled trigger type',
                    aggregate_is_not_claimed_memoryless=True)
    expanded = Game(base.spec, A, E, base.F, e, base.f, [], base.attacker_infos,
                    [], base.attacker_sequences, dict(representation='trigger_mixture_polytope', **metadata))
    return expanded, metadata


def solve_trigger_mixture(base, lp_seconds=90., method='highs'):
    started = perf_counter()
    expanded, metadata = build_trigger_mixture_game(base)
    solved = solve_game(expanded, options={'time_limit': float(lp_seconds)}, method=method,
                        check_tolerance=TOLERANCE)
    nd = metadata['original_defender_sequences']; nt = metadata['type_count']
    vector = solved['defender_realization']
    weighted = vector[:nt*nd].reshape(nt, nd).copy()
    lambdas = vector[nt*nd:].copy()
    aggregate = weighted.sum(axis=0)
    checks = dict(lambda_sum=abs(float(lambdas.sum())-1.), lambda_nonnegative=max(0., -float(lambdas.min())),
                  weighted_nonnegative=max(0., -float(weighted.min())),
                  aggregate_original_flow=float(np.max(np.abs(base.E@aggregate-base.e))),
                  block_weighted_flow=0., trigger_equalities=0.)
    for k, bits in enumerate(TRIGGERS):
        checks['block_weighted_flow'] = max(checks['block_weighted_flow'], float(np.max(np.abs(base.E@weighted[k]-base.e*lambdas[k]))))
        G = trigger_equalities(base, bits)
        checks['trigger_equalities'] = max(checks['trigger_equalities'], float(np.max(np.abs(G@weighted[k]), initial=0.)))
    # A separate original-game BR LP validates the aggregate policy's value.
    # Its own time limit is also <=90s; the outer process enforces total180s.
    br_start = perf_counter()
    br = linprog(-np.asarray(base.A.T@aggregate).reshape(-1), A_eq=base.F, b_eq=base.f,
                 bounds=(0., None), method=method,
                 options={'time_limit': float(lp_seconds), 'primal_feasibility_tolerance': 1e-9,
                          'dual_feasibility_tolerance': 1e-9})
    if not br.success:
        raise RuntimeError(f'Aggregate best-response LP failed: status {br.status}: {br.message}')
    checks['aggregate_br_flow'] = float(np.max(np.abs(base.F@br.x-base.f)))
    checks['aggregate_br_nonnegative'] = max(0., -float(br.x.min()))
    checks['aggregate_br_value_difference'] = abs(float(-br.fun)-solved['value'])
    checks['aggregate_pair_payoff_difference'] = abs(float(aggregate@(base.A@solved['attacker_realization']))-solved['paired_payoff'])
    maximum = max(checks.values())
    if maximum > TOLERANCE:
        raise ArithmeticError(f'Trigger-mixture certificate failure: {checks}')
    return dict(value=solved['value'], value_lower=solved['value_lower'],
                weighted_blocks=weighted, lambdas=lambdas, aggregate_defender_realization=aggregate,
                expanded_defender_realization=vector, attacker_realization=solved['attacker_realization'],
                independent_br_attacker_realization=br.x,
                primal_attacker_flow_potentials=solved['primal_attacker_flow_potentials'],
                dual_defender_flow_potentials=solved['dual_defender_flow_potentials'],
                metadata=metadata, expanded_lp={k:v for k,v in solved.items() if not isinstance(v, np.ndarray)},
                checks=checks, maximum_check=maximum, numerical_tolerance=TOLERANCE,
                independent_br_value=float(-br.fun), independent_br_seconds=perf_counter()-br_start,
                total_seconds=perf_counter()-started)


def engineering_checks():
    small = build_game(GameSpec(1, .25, [1.], 1, 1))
    result = solve_trigger_mixture(small, lp_seconds=10.)
    assert abs(result['value']-.0125) < 1e-9
    structural = build_game(GameSpec(3, .1, [.2, .2, 1.], 1, 1))
    _, metadata = build_trigger_mixture_game(structural)
    return dict(status='engineering_passed', H1_analytic_value=.0125, H1_computed_value=result['value'],
                H1_maximum_check=result['maximum_check'], H1_seconds=result['total_seconds'],
                H3_build_only=metadata, H3_outcome_not_computed=True,
                representation_caveat='Restricted trigger mixtures need not represent every full-history query policy')
