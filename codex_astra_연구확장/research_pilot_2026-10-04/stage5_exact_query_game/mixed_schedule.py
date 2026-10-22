"""Optimal private mixtures of fixed query schedules: supplementary diagnostic.

The defender privately draws a complete schedule before the episode and may
condition its controls on that schedule. One shared attacker policy acts in
the ORIGINAL information sets, so it is not told the latent schedule.

build_mixed_schedule_game(base_game) -> (expanded_game, metadata)
solve_mixed_schedule(base_game, options=None) -> dict

The expansion uses nonnegative weighted realization blocks and schedule
weights. It is a realization POLYTOPE formulation: the expanded E rows are
constraints, not metadata for an additional extensive-form tree. Its linear
minimax primal/dual are exactly those implemented by game.solve_game.

The CLI refuses to compute supplementary outcomes until the primary run has
completed. --engineering runs H1 analytic checks only and writes no files.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import shutil
from time import perf_counter

import numpy as np
from scipy import sparse
import scipy

from game import Game, GameSpec, build_game, solve_game
from baselines import evaluate_policy, query_equalities


ROOT = Path(__file__).resolve().parent
CHECK_TOLERANCE = 1e-7


def build_mixed_schedule_game(base_game: Game):
    """Build min over conv(union of schedule-restricted realization polytopes).

    For every schedule s: E x_s=e lambda_s and G_s x_s=0.
    All x_s/lambda_s are nonnegative and sum_s lambda_s=1. A single shared
    attacker y obeys the original F y=f. The original attacker can react to
    observed query/control history but cannot condition directly on s.
    """
    spec = base_game.spec
    if spec.initial_support is not None:
        raise ValueError('This diagnostic is defined for the original full game only')
    if spec.query_budget > spec.horizon:
        raise ValueError('The diagnostic requires query_budget <= horizon')
    started = perf_counter()
    schedules = list(combinations(range(spec.horizon), spec.query_budget))
    nd, na = base_game.A.shape
    ns = len(schedules)
    block_flows, block_records = [], []
    lambda_rows, lambda_cols, lambda_vals = [], [], []
    row_offset = 0
    for index, schedule in enumerate(schedules):
        fixed, rhs = query_equalities(base_game, lambda info: float(info['t'] in schedule))
        assert np.all(rhs == 0)
        flow = sparse.vstack((base_game.E, fixed), format='csr')
        block_flows.append(flow)
        for row in np.flatnonzero(base_game.e):
            lambda_rows.append(row_offset+int(row))
            lambda_cols.append(index)
            lambda_vals.append(-float(base_game.e[row]))
        block_records.append(dict(index=index, schedule=list(schedule),
                                  sequence_start=index*nd, sequence_stop=(index+1)*nd,
                                  lambda_index=ns*nd+index,
                                  constraint_start=row_offset, constraint_stop=row_offset+flow.shape[0],
                                  schedule_constraint_rows=fixed.shape[0]))
        row_offset += flow.shape[0]
    block_matrix = sparse.block_diag(block_flows, format='csr')
    lambda_matrix = sparse.coo_matrix((lambda_vals, (lambda_rows, lambda_cols)),
                                      shape=(row_offset, ns)).tocsr()
    flow = sparse.hstack((block_matrix, lambda_matrix), format='csr')
    root = sparse.coo_matrix((np.ones(ns), (np.zeros(ns, dtype=int), np.arange(ns*nd, ns*nd+ns))),
                             shape=(1, ns*nd+ns)).tocsr()
    E = sparse.vstack((flow, root), format='csr')
    e = np.zeros(E.shape[0])
    e[-1] = 1.
    A = sparse.vstack([base_game.A]*ns+[sparse.csr_matrix((ns, na))], format='csr')
    metadata = dict(schedules=[list(s) for s in schedules], blocks=block_records,
                    original_defender_sequences=nd, original_attacker_sequences=na,
                    lambda_indices=list(range(ns*nd, ns*nd+ns)),
                    expanded_variables=A.shape[0], expanded_defender_constraints=E.shape[0],
                    build_seconds=perf_counter()-started,
                    interpretation='Private schedule draw with schedule-conditioned control, one shared uninformed attacker')
    sequences = [dict(id=i, representation='weighted_realization_block') for i in range(ns*nd)]
    sequences += [dict(id=ns*nd+i, representation='schedule_probability', schedule=list(s))
                  for i, s in enumerate(schedules)]
    expanded = Game(spec, A, E, base_game.F, e, base_game.f, [], base_game.attacker_infos,
                    sequences, base_game.attacker_sequences,
                    dict(representation='private_fixed_schedule_mixture_polytope', **metadata))
    return expanded, metadata


def solve_mixed_schedule(base_game: Game, options=None):
    """Solve the private-mixture class and independently evaluate its aggregate.

    weighted_blocks[s] is lambda_s times its conditional realization plan;
    retaining this form handles zero-weight schedules without dividing by zero.
    aggregate_defender_realization is directly usable in the ORIGINAL game.
    """
    started = perf_counter()
    expanded, metadata = build_mixed_schedule_game(base_game)
    result = solve_game(expanded, options=options, check_tolerance=CHECK_TOLERANCE)
    nd = metadata['original_defender_sequences']
    ns = len(metadata['schedules'])
    vector = result['defender_realization']
    blocks = vector[:ns*nd].reshape(ns, nd).copy()
    lambdas = vector[ns*nd:].copy()
    aggregate = blocks.sum(axis=0)
    checks = dict(lambda_sum=abs(float(lambdas.sum())-1.),
                  lambda_nonnegative=max(0., -float(lambdas.min())),
                  aggregate_flow=float(np.max(np.abs(base_game.E@aggregate-base_game.e))),
                  aggregate_nonnegative=max(0., -float(aggregate.min())),
                  weighted_flow=0., fixed_schedule=0., block_nonnegative=max(0., -float(blocks.min())))
    for index, schedule in enumerate(metadata['schedules']):
        checks['weighted_flow'] = max(checks['weighted_flow'], float(np.max(np.abs(
            base_game.E@blocks[index]-base_game.e*lambdas[index]))))
        G, rhs = query_equalities(base_game, lambda info: float(info['t'] in schedule))
        if len(rhs):
            checks['fixed_schedule'] = max(checks['fixed_schedule'], float(np.max(np.abs(G@blocks[index]))))
    independent_br = evaluate_policy(base_game, aggregate)
    checks['independent_br_difference'] = abs(independent_br['value']-result['value'])
    checks['aggregate_expanded_payoff_difference'] = abs(
        float(aggregate@(base_game.A@result['attacker_realization']))-result['paired_payoff'])
    maximum_check = max(checks.values())
    if maximum_check > CHECK_TOLERANCE:
        raise ArithmeticError(f'Mixture check failed: {checks}')
    return dict(value=result['value'], value_lower=result['value_lower'],
                aggregate_defender_realization=aggregate, weighted_blocks=blocks, lambdas=lambdas,
                expanded_defender_realization=result['defender_realization'],
                attacker_realization=result['attacker_realization'],
                independent_br_attacker_realization=independent_br['attacker_realization'],
                primal_attacker_flow_potentials=result['primal_attacker_flow_potentials'],
                dual_defender_flow_potentials=result['dual_defender_flow_potentials'],
                metadata=metadata, expanded_lp={k: v for k, v in result.items() if not isinstance(v, np.ndarray)},
                checks=checks, maximum_check=maximum_check, check_tolerance=CHECK_TOLERANCE,
                independent_br_value=independent_br['value'], independent_br_seconds=independent_br['seconds'],
                total_seconds=perf_counter()-started)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def _engineering():
    records = []
    for budget, analytic in ((0, .25), (1, .0125)):
        base = build_game(GameSpec(1, .25, [1], 1, budget))
        solution = solve_mixed_schedule(base)
        assert abs(solution['value']-analytic) < 1e-9
        assert len(solution['lambdas']) == 1 and abs(solution['lambdas'][0]-1.) < 1e-9
        records.append(dict(horizon=1, query_budget=budget, value=solution['value'],
                            analytic=analytic, maximum_check=solution['maximum_check'],
                            maximum_lp_residual=solution['expanded_lp']['maximum_residual']))
    return dict(status='engineering_passed', supplementary_grid_not_run=True, cases=records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--engineering', action='store_true')
    parser.add_argument('--main-run', type=Path, default=ROOT/'run_02')
    parser.add_argument('--output', type=Path, default=ROOT/'mixed_schedule_run_01')
    args = parser.parse_args()
    if args.engineering:
        print(json.dumps(_engineering(), indent=2))
        return
    main_run = args.main_run.resolve()
    primary_status = json.loads((main_run/'status.json').read_text(encoding='utf8'))
    if primary_status.get('status') not in ('completed', 'completed_with_censoring'):
        raise RuntimeError('Primary run must complete before supplementary outcomes are computed')
    protocol_path = ROOT/'mixed_schedule_protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf8'))
    assert protocol['cases'] == dict(horizon=3, process_p=[.1, .25], tasks=['uniform', 'delayed'],
                                     attack_budget=1, query_budgets=[1, 2], count=8)
    all_primary = json.loads((main_run/'results.json').read_text(encoding='utf8'))
    primary_by_id = {row['case_id']: row for row in all_primary}
    ids = [f'h3_p{int(p*100):02d}_{task}_c1_b{b}' for p in (.1, .25)
           for task in ('uniform', 'delayed') for b in (1, 2)]
    selected = [primary_by_id[case_id] for case_id in ids]
    for row in selected:
        assert row['status'] == 'completed'
        spec = row['spec']
        expected_weights = [1.]*3 if row['task'] == 'uniform' else [.2, .2, 1.]
        assert spec['horizon'] == 3 and spec['attack_budget'] == 1 and spec['weights'] == expected_weights
        assert spec['control_cost'] == .05 and spec.get('initial_support') is None
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'cases').mkdir()
    shutil.copy2(protocol_path, out/'protocol.json')
    source_names = ('mixed_schedule.py', 'mixed_schedule_protocol.json', 'game.py', 'baselines.py')
    source_hashes = {name: _sha(ROOT/name) for name in source_names}
    main_sources = json.loads((main_run/'source_manifest.json').read_text(encoding='utf8'))
    for name in ('game.py', 'baselines.py'):
        assert main_sources[name] == source_hashes[name], f'Primary/supplement source mismatch: {name}'
    main_artifacts = {name: _sha(main_run/name) for name in ('results.json', 'status.json', 'source_manifest.json', 'protocol.json')}
    for case_id in ids:
        name = f'cases/{case_id}/result.json'
        main_artifacts[name] = _sha(main_run/name)
    _save(out/'source_manifest.json', source_hashes)
    _save(out/'primary_provenance.json', dict(main_run=str(main_run), artifacts_sha256=main_artifacts,
                                             selected_case_ids=ids, primary_status=primary_status))
    _save(out/'environment.json', dict(python=platform.python_version(), numpy=np.__version__,
                                      scipy=scipy.__version__, platform=platform.platform()))
    started = perf_counter()
    records = []
    for index, primary in enumerate(selected):
        case_id = primary['case_id']
        _save(out/'status.json', dict(status='running', completed=index, total=len(selected), current_case=case_id))
        base = build_game(GameSpec(**primary['spec']))
        solution = solve_mixed_schedule(base, options={'time_limit': 180.})
        optimum = primary['methods']['full_history_optimal']['value']
        deterministic = primary['methods']['best_fixed_schedule']['value']
        assert optimum <= solution['value']+CHECK_TOLERANCE, (case_id, 'below unconstrained optimum')
        assert solution['value'] <= deterministic+CHECK_TOLERANCE, (case_id, 'above deterministic subclass')
        folder = out/'cases'/case_id
        folder.mkdir()
        arrays = {key: value for key, value in solution.items() if isinstance(value, np.ndarray)}
        np.savez_compressed(folder/'solution.npz', **arrays)
        record = {key: value for key, value in solution.items() if not isinstance(value, np.ndarray)}
        record.update(case_id=case_id, spec=primary['spec'], task=primary['task'], policy_file='solution.npz',
                      full_history_optimum=optimum, best_deterministic_fixed=deterministic,
                      original_deterministic_gap=deterministic-optimum,
                      remaining_mixture_gap=solution['value']-optimum,
                      private_mixture_improvement=deterministic-solution['value'],
                      schedules=solution['metadata']['schedules'], mixture_weights=solution['lambdas'].tolist(),
                      base_game_stats=base.stats, status='completed')
        _save(folder/'result.json', record)
        records.append(record)
        print(json.dumps(dict(case_id=case_id, full=optimum, mixture=solution['value'],
                              deterministic=deterministic, weights=solution['lambdas'].tolist(),
                              seconds=solution['total_seconds'])), flush=True)
    for name, digest in source_hashes.items():
        assert _sha(ROOT/name) == digest, f'Source changed during supplementary run: {name}'
    for name, digest in main_artifacts.items():
        assert _sha(main_run/name) == digest, f'Primary artifact changed: {name}'
    _save(out/'results.json', records)
    _save(out/'status.json', dict(status='completed', cases=len(records),
                                  elapsed_seconds=perf_counter()-started,
                                  completed_utc=datetime.now(timezone.utc).isoformat(),
                                  role='posthoc_mechanism_diagnostic', original_artifacts_unchanged=True))
    _save(out/'artifact_manifest.json', {str(path.relative_to(out)): _sha(path)
                                         for path in sorted(out.rglob('*')) if path.is_file()})
    print((out/'status.json').read_text(encoding='utf8'), flush=True)


if __name__ == '__main__':
    main()
