"""Independent saved-trace verification for the sparse-anchor screening probe.

No new rollout or training. Recomputes dynamics, causal estimates, exact bias
identities and aggregates from immutable traces. Oracle truth is allowed only
as an audit reference; observer replay receives scheduled positions only.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DT = .05
STEPS = 400
SEEDS = list(range(26107000, 26107064))
MODELS = ('constant', 'linear_drift', 'constant_plus_white')
METHODS = ('no_query', 'one_query', 'two_query', 'oracle')
SCHEDULES = {'no_query': (), 'one_query': (80,), 'two_query': (40, 80), 'oracle': ()}
ATOL = 1e-10


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


class Audit:
    def __init__(self):
        self.count = 0
        self.max_error = {}

    def check(self, condition, label):
        self.count += 1
        if not bool(condition):
            raise AssertionError(label)

    def close(self, actual, expected, label, atol=ATOL):
        actual, expected = np.asarray(actual), np.asarray(expected)
        self.check(actual.shape == expected.shape, label + ':shape')
        error = float(np.max(np.abs(actual.astype(float) - expected.astype(float)))) if actual.size else 0.
        self.max_error[label] = max(error, self.max_error.get(label, 0.))
        self.check(np.isfinite(error) and error <= atol, f'{label}: error={error}, atol={atol}')


def independent_gain():
    # Fixed-point Riccati iteration, independently of the runner's DARE solver.
    a = np.array([[1., DT], [0., 1.]])
    b = np.array([.5 * DT * DT, DT])
    q = np.diag([1., .2]); p = q.copy()
    for _ in range(10000):
        denominator = .1 + b @ p @ b
        new_p = q + a.T @ p @ a - np.outer(a.T @ p @ b, b @ p @ a) / denominator
        if np.max(np.abs(new_p - p)) < 1e-13:
            p = new_p
            break
        p = new_p
    else:
        raise AssertionError('Independent Riccati iteration failed to converge')
    return (b @ p @ a) / (.1 + b @ p @ b)


def causal_reference(y, x, method):
    """Independent interval formula; only x[scheduled_query,position] is used."""
    times = DT * np.arange(STEPS + 1)
    q = y[0, 0] + np.r_[0., np.cumsum(DT * (y[:-1, 1] + y[1:, 1]) / 2)]
    estimate = np.column_stack([q.copy(), y[:, 1].copy()])
    if method == 'one_query':
        estimate[80:, 0] -= q[80] - x[80, 0]
    elif method == 'two_query':
        first_residual = q[40] - x[40, 0]
        second_residual = q[80] - x[80, 0]
        slope = (second_residual - first_residual) / 2.
        estimate[40:80, 0] -= first_residual
        estimate[80:, 0] -= first_residual + slope * (times[80:] - 2.)
        estimate[80:, 1] -= slope
    return estimate, q


def independent_row(x, estimate, u, queries):
    error = estimate - x
    return dict(query_count=int(np.count_nonzero(queries)),
        success=bool(np.max(np.abs(x[-60:])) <= .1),
        cost=float(DT * (np.sum(x[:-1, 0] ** 2) + .2 * np.sum(x[:-1, 1] ** 2) + .1 * np.sum(u ** 2))),
        position_rmse=float(np.sqrt(np.mean(error[:, 0] ** 2))),
        post4_position_rmse=float(np.sqrt(np.mean(error[80:, 0] ** 2))),
        post4_max_abs_position_error=float(np.max(np.abs(error[80:, 0]))),
        post4_max_abs_velocity_error=float(np.max(np.abs(error[80:, 1]))),
        final_abs_position_error=float(abs(error[-1, 0])),
        final_abs_velocity_error=float(abs(error[-1, 1])),
        final_abs_true_position=float(abs(x[-1, 0])),
        large_departure=bool(np.max(np.abs(x[:, 0])) > 8. or np.max(np.abs(x[:, 1])) > 5.))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=HERE / 'calibration_run_01')
    parser.add_argument('--output', type=Path, default=HERE / 'verify_calibration.json')
    parser.add_argument('--replace-own-report', action='store_true', help='Replace only this verifier report after an explicitly requested audit extension.')
    args = parser.parse_args(); folder = args.run.resolve()
    if args.output.exists() and not (args.replace_own_report and args.output.resolve() == (HERE/'verify_calibration.json').resolve()):
        raise FileExistsError(args.output)
    audit = Audit()
    input_paths = [p for p in folder.rglob('*') if p.is_file()] + [HERE / 'calibration_probe.py']
    before = {str(p): sha(p) for p in input_paths}
    protocol = read(folder / 'protocol.json'); manifest = read(folder / 'manifest.json')
    audit.check(protocol['source_sha256'] == sha(HERE / 'calibration_probe.py'), 'Executed source fingerprint')
    for relative, expected in manifest.items():
        audit.check(sha(folder / relative) == expected, 'Artifact hash:' + relative)
    audit.check(protocol['dt'] == DT and protocol['steps'] == STEPS, 'Fixed horizon')
    audit.check(protocol['seeds'] == SEEDS and protocol['models'] == list(MODELS) and protocol['methods'] == list(METHODS), 'Frozen cases and fresh seeds')
    audit.check(protocol['query_steps'] == {k: list(v) for k, v in SCHEDULES.items()}, 'Fixed query schedule')
    audit.check(protocol['query_latency_steps'] == protocol['query_noise'] == 0, 'Exact instantaneous query setting')
    audit.check(read(folder / 'status.json')['status'] == 'completed', 'Completed runner status')
    gain = independent_gain(); audit.close(protocol['lqr_K'], gain, 'Independent LQR gain')

    spec = importlib.util.spec_from_file_location('frozen_calibration_probe', HERE / 'calibration_probe.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    audit.check(list(inspect.signature(module.AnchorIntegrator).parameters) == ['initial_position'], 'Observer initialization boundary')
    audit.check(list(inspect.signature(module.AnchorIntegrator.update).parameters) == ['self', 't', 'observed_velocity', 'trusted_position'], 'Observer update boundary')
    tree = ast.parse((HERE / 'calibration_probe.py').read_text(encoding='utf-8'))
    observer_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'AnchorIntegrator')
    loaded_names = {n.id for n in ast.walk(observer_node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    allowed_names = {'self','float','initial_position','t','observed_velocity','trusted_position','DT','len','t1','t2','r1','r2','np'}
    audit.check(loaded_names <= allowed_names, 'Observer has no scenario/truth/model-label/global-data dependency')

    scenarios = load_npz(folder / 'scenarios.npz')
    audit.close(scenarios['x0'].shape, (64, 2), 'Scenario initial dimensions', 0.)
    for i, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        expected = dict(x0=[rng.choice([-1., 1.]) * rng.uniform(1., 3.), rng.uniform(-.3, .3)],
            b0=rng.choice([-.5, .5]), bv=rng.choice([-.02, .02]), alpha=rng.choice([-.002, .002]),
            position_sign=rng.choice([-1., 1.]), w=rng.normal(0., .1, STEPS), n=rng.normal(0., .05, STEPS + 1))
        for key, value in expected.items():
            audit.close(scenarios[key][i], value, 'Seed regeneration:' + key, 0.)

    rows = read(folder / 'episodes.json'); summaries = read(folder / 'summary.json')
    indexed = {(r['model'], r['method'], r['seed']): r for r in rows}
    audit.check(len(rows) == len(indexed) == 768, 'All 768 unique episodes')
    times = DT * np.arange(STEPS + 1)
    traces = {}; computed_rows = {}
    for model in MODELS:
        for method in METHODS:
            key = f'{model}__{method}'
            tr = load_npz(folder / 'traces' / f'{key}.npz'); traces[key] = tr
            audit.check(set(tr) == {'x','y','estimate','u','queries'}, 'Trace fields:' + key)
            audit.check(tr['x'].shape == tr['y'].shape == tr['estimate'].shape == (64,401,2), 'Complete state traces:' + key)
            audit.check(tr['u'].shape == (64,400) and tr['queries'].shape == (64,401), 'Complete action/query traces:' + key)
            group = []
            for i, seed in enumerate(SEEDS):
                x, y, estimate, u, queries = [tr[k][i] for k in ['x','y','estimate','u','queries']]
                audit.close(x[0], scenarios['x0'][i], 'Shared initial state', 0.)
                expected_queries = np.zeros(401, bool); expected_queries[list(SCHEDULES[method])] = True
                audit.close(queries, expected_queries, 'Scheduled query timing', 0.)
                alpha = scenarios['alpha'][i] if model == 'linear_drift' else 0.
                noise = scenarios['n'][i] if model == 'constant_plus_white' else np.zeros(401)
                velocity_corruption = scenarios['bv'][i] + alpha * times + noise
                position_corruption = scenarios['b0'][i] + scenarios['position_sign'][i] * np.minimum(.1 * times, .5)
                audit.close(y[:, 0] - x[:, 0], position_corruption, 'Position sensor corruption')
                audit.close(y[:, 1] - x[:, 1], velocity_corruption, 'Velocity sensor corruption')
                audit.close(u, np.clip(-(estimate[:-1] @ gain), -2., 2.), 'Estimate-only clipped LQR control')
                effective_acceleration = u + scenarios['w'][i]
                predicted = np.column_stack([x[:-1, 0] + DT * x[:-1, 1] + .5 * DT ** 2 * effective_acceleration,
                    x[:-1, 1] + DT * effective_acceleration])
                audit.close(x[1:], predicted, 'Exact ZOH with common process noise')
                audit.close(np.diff(x[:, 0]), DT * (x[:-1, 1] + x[1:, 1]) / 2., 'Exact trapezoidal identity despite process noise')
                if method == 'oracle':
                    audit.close(estimate, x, 'Oracle reference', 0.)
                else:
                    reference, raw_integral = causal_reference(y, x, method)
                    audit.close(estimate, reference, 'Independent causal interval reconstruction')
                    # Replay the actual observer with ONLY its permitted inputs.
                    actual_observer = module.AnchorIntegrator(float(y[0, 0]))
                    replayed = np.array([actual_observer.update(float(times[k]), float(y[k, 1]), float(x[k, 0]) if queries[k] else None) for k in range(401)])
                    audit.close(estimate, replayed, 'Allowed-information observer replay')
                    noise_integral = np.r_[0., np.cumsum(DT * (noise[:-1] + noise[1:]) / 2.)]
                    residual = scenarios['b0'][i] + scenarios['bv'][i] * times + .5 * alpha * times ** 2 + noise_integral
                    audit.close(raw_integral - x[:, 0], residual, 'Independent raw-integration error identity')
                    error_reference = np.column_stack([residual.copy(), velocity_corruption.copy()])
                    if method == 'one_query':
                        error_reference[80:, 0] -= residual[80]
                    elif method == 'two_query':
                        slope = (residual[80] - residual[40]) / 2.
                        error_reference[40:80, 0] -= residual[40]
                        error_reference[80:, 0] -= residual[40] + slope * (times[80:] - 2.)
                        error_reference[80:, 1] -= slope
                    audit.close(estimate - x, error_reference, 'Full-horizon analytic sensor-error identity')
                    audit.close(estimate[queries, 0], x[queries, 0], 'Query corrects contemporaneous position')
                    if method == 'two_query' and model == 'constant':
                        audit.close(estimate[80:], x[80:], 'Constant-bias exact state recovery after second query')
                    if model == 'linear_drift' and method == 'two_query':
                        audit.close((estimate-x)[80:, 0], .5 * alpha * (times[80:]-2.) * (times[80:]-4.), 'Linear drift two-query position formula')
                        audit.close((estimate-x)[80:, 1], alpha * (times[80:]-3.), 'Linear drift two-query velocity formula')
                    if model == 'linear_drift' and method == 'one_query':
                        audit.close((estimate-x)[80:, 0], (times[80:]-4.) * (scenarios['bv'][i]+.5*alpha*(times[80:]+4.)), 'Linear drift one-query cancellation formula')
                calculated = independent_row(x, estimate, u, queries)
                saved = indexed[(model, method, seed)]
                for field, value in calculated.items():
                    audit.close(saved[field], value, 'Episode metric:' + field)
                calculated['seed'] = seed; group.append(calculated)
            computed_rows[key] = group
            aggregate = dict(n=64, success_count=sum(r['success'] for r in group), success_rate=np.mean([r['success'] for r in group]),
                post4_max_abs_position_error=max(r['post4_max_abs_position_error'] for r in group),
                post4_max_abs_velocity_error=max(r['post4_max_abs_velocity_error'] for r in group),
                large_departure_count=sum(r['large_departure'] for r in group))
            for field in ['cost','position_rmse','post4_position_rmse','final_abs_position_error','final_abs_velocity_error','final_abs_true_position']:
                aggregate[field+'_mean'] = np.mean([r[field] for r in group])
            for field, value in aggregate.items():
                audit.close(summaries[key][field], value, 'Aggregate metric:' + field)

    for model in MODELS[1:]:
        for field in ['x','estimate','u']:
            audit.close(traces[model+'__oracle'][field], traces['constant__oracle'][field], 'Oracle invariant to unused sensor corruption', 0.)
    # First query does not leak backward; methods coincide until their first query.
    for model in MODELS:
        for method, end in [('one_query',80),('two_query',40)]:
            for field in ['x','y','estimate','u']:
                audit.close(traces[model+'__'+method][field][:,:end], traces[model+'__no_query'][field][:,:end], 'No anticipation before first query', 0.)

    cancellation = {}
    signs_opposite = scenarios['bv'] * scenarios['alpha'] < 0
    one_group = computed_rows['linear_drift__one_query']
    for label, mask, magnitude in [('opposite_signs',signs_opposite,.064),('same_signs',~signs_opposite,.704)]:
        subset = [row for row, keep in zip(one_group, mask) if keep]
        magnitudes = np.array([r['final_abs_position_error'] for r in subset])
        audit.close(magnitudes, np.full(len(subset), magnitude), 'Sign-conditioned cancellation:' + label)
        cancellation[label] = dict(episodes=len(subset), successes=sum(r['success'] for r in subset),
            final_abs_estimation_error_m=float(magnitudes.mean()), expected_abs_estimation_error_m=magnitude,
            seeds=[r['seed'] for r in subset])
    audit.check(cancellation['opposite_signs']['successes'] == 32 and cancellation['opposite_signs']['episodes'] == 32, 'Observed one-query successes coincide with opposite-sign cancellation')
    audit.check(cancellation['same_signs']['successes'] == 0 and cancellation['same_signs']['episodes'] == 32, 'No same-sign one-query successes')
    # Algebra only on saved TWO-query trajectories. Positions at 2,4,6 would
    # be three hypothetical exact queries; no third-query controller was run.
    anchor_indices = np.array([40,80,120]); anchor_times = times[anchor_indices]
    vandermonde = np.column_stack([np.ones(3),anchor_times,.5*anchor_times**2])
    quadratic_max = dict(coefficient_error=0.,post6_position_error=0.,post6_velocity_error=0.)
    for i in range(64):
        tr = traces['linear_drift__two_query']; x=tr['x'][i]; y=tr['y'][i]
        q = y[0,0] + np.r_[0.,np.cumsum(DT*(y[:-1,1]+y[1:,1])/2.)]
        coefficients = np.linalg.solve(vandermonde,q[anchor_indices]-x[anchor_indices,0])
        expected = np.array([scenarios[k][i] for k in ['b0','bv','alpha']])
        audit.close(coefficients,expected,'Hypothetical three-anchor quadratic coefficient recovery')
        position_error = q[120:] - (coefficients[0]+coefficients[1]*times[120:]+.5*coefficients[2]*times[120:]**2) - x[120:,0]
        velocity_error = y[120:,1] - (coefficients[1]+coefficients[2]*times[120:]) - x[120:,1]
        audit.close(position_error,np.zeros_like(position_error),'Hypothetical three-anchor post6 position algebra')
        audit.close(velocity_error,np.zeros_like(velocity_error),'Hypothetical three-anchor post6 velocity algebra')
        for key,value in [('coefficient_error',np.max(np.abs(coefficients-expected))),('post6_position_error',np.max(np.abs(position_error))),('post6_velocity_error',np.max(np.abs(velocity_error)))]:
            quadratic_max[key] = max(quadratic_max[key],float(value))
    audit.check(all(sha(Path(path)) == expected for path, expected in before.items()), 'All executed source and run inputs unchanged by audit')
    result = dict(passed=True,checks=audit.count,created_utc=datetime.now(timezone.utc).isoformat(),verifier_sha256=sha(__file__),
        source_sha256=sha(HERE/'calibration_probe.py'),run_directory=str(folder),episodes_verified=768,traces_verified=12,
        saved_artifact_hashes_verified=len(manifest),numeric_absolute_tolerance=ATOL,independent_lqr_gain=gain.tolist(),
        largest_numeric_errors=audit.max_error,observer_loaded_names=sorted(loaded_names),
        causal_information_boundary_passed=True,all_inputs_unchanged=True,
        analytic_results=dict(constant_two_query='State estimation errors after t=4 are below 1e-10 in all 64 trials; full rollout cost/trajectory need not equal oracle.',
            linear_two_query='p_hat-p=.5*alpha*(t-2)*(t-4), v_hat-v=alpha*(t-3), for t>=4.',
            linear_one_query='p_hat-p=(t-4)*(bv+.5*alpha*(t+4)), for t>=4.',
            white_two_query='With I(t)=trapezoidal integral of velocity noise, position error I(t)-I(2)-(t-2)*(I(4)-I(2))/2; velocity error n(t)-(I(4)-I(2))/2. Verified through full residual identity.'),
        linear_one_query_sign_cancellation=cancellation,
        hypothetical_three_anchor_algebra=dict(passed=True,stored_trajectories_checked=64,query_times_s=[2.,4.,6.],
            maximum_errors=quadratic_max,new_closed_loop_episodes=0,
            interpretation='Exact recovery of [b0,bv,alpha] and post6 state reconstruction on existing noiseless linear-drift TWO-query traces. True position at t=6 is used solely as a hypothetical extra query. A three-query controller was not implemented or evaluated; this is not a new success-rate result.'),
        success_counts={k:sum(r['success'] for r in group) for k,group in computed_rows.items()},
        limitations=['Saved-data/source consistency audit; no independent physical model validation.',
            'One-query success under linear drift is associated with opposite-sign finite-horizon cancellation; it is not evidence that fewer observations are intrinsically superior.',
            'Known ZOH model, exact instantaneous trusted positions, fixed schedules, scripted corruption and LQR only; no novel algorithm or learned scheduler demonstrated.'])
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['passed','checks','episodes_verified','traces_verified','success_counts']},indent=2))


if __name__ == '__main__':
    main()
