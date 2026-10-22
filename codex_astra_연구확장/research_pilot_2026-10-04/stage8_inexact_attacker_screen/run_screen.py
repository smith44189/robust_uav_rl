"""Frozen, CPU-only first screen. Exact evaluation never feeds the learners."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from games import make_game, initialize, joint_gradient, project_step, exact_br, shapley_reference

HERE = Path(__file__).resolve().parent


def update(game, x, y, eta, method):
    ratio = method['attacker_rate_ratio']
    kind = method['kind']
    if kind == 'simultaneous':
        _, gx, gy = joint_gradient(game, x, y)
        return project_step(x, gx, -eta), project_step(y, gy, eta*ratio), 1, 2
    if kind == 'extragradient':
        _, gx, gy = joint_gradient(game, x, y)
        trial_x = project_step(x, gx, -eta)
        trial_y = project_step(y, gy, eta*ratio)
        _, gx2, gy2 = joint_gradient(game, trial_x, trial_y)
        return project_step(x, gx2, -eta), project_step(y, gy2, eta*ratio), 2, 4
    if kind == 'four_attacker_updates_then_one_defender_update':
        for _ in range(4):
            _, _, gy = joint_gradient(game, x, y)
            y = project_step(y, gy, eta)
        _, gx, _ = joint_gradient(game, x, y)
        return project_step(x, gx, -eta), y, 5, 5
    raise ValueError(kind)


def diagnose(game, x, y, eta, risk=None):
    br_risk, br, _ = exact_br(game, x)
    if risk is not None:
        assert abs(risk-br_risk) < 1e-11
    joint, gx, _ = joint_gradient(game, x, y)
    _, exact_gx, _ = joint_gradient(game, x, br)
    approx_x = project_step(x, gx, -eta)
    exact_x = project_step(x, exact_gx, -eta)
    approx_risk = exact_br(game, approx_x)[0]
    exact_risk = exact_br(game, exact_x)[0]
    approx_delta = approx_risk-br_risk
    exact_delta = exact_risk-br_risk
    return {'risk': br_risk, 'joint_loss': joint, 'attacker_gap': br_risk-joint,
            'approx_step_risk_delta': approx_delta, 'exact_step_risk_delta': exact_delta,
            'lag_only_harm': bool(approx_delta > 1e-10 and exact_delta <= 1e-10),
            'both_steps_harm': bool(approx_delta > 1e-10 and exact_delta > 1e-10),
            'exact_br_step_harm': bool(exact_delta > 1e-10),
            'projected_gradient_difference_norm': float(np.linalg.norm(
                (gx[:,0]-gx[:,1])-(exact_gx[:,0]-exact_gx[:,1])))}


def run_one(game, initial, method, eta, protocol, reference, folder):
    x, y = initialize(game, initial)
    xs, ys, pre_risks, diagnostics = [x.copy()], [y.copy()], [], []
    budget = protocol['budget']['joint_policy_gradient_calls']
    interval = protocol['budget']['checkpoint_every_calls']
    calls = projections = 0
    started = time.perf_counter()
    while calls < budget:
        risk = exact_br(game, x)[0]
        pre_risks.append(risk)
        if calls % interval == 0:
            diagnostics.append({'calls': calls, 'outer_rounds': len(xs)-1,
                                **diagnose(game, x, y, eta, risk)})
        x, y, increment, projection_count = update(game, x, y, eta, method)
        calls += increment
        projections += projection_count
        xs.append(x.copy())
        ys.append(y.copy())
    assert calls == budget
    diagnostics.append({'calls': calls, 'outer_rounds': len(xs)-1, **diagnose(game, x, y, eta)})
    xs, ys = np.array(xs), np.array(ys)
    average_policy = np.mean(xs[:-1], axis=0)
    final_risk = exact_br(game, x)[0]
    avg_risk = exact_br(game, average_policy)[0]
    run_id = f'{game.name}__{initial["id"]}__eta{eta:g}__{method["id"]}'
    np.savez_compressed(folder/f'{run_id}.npz', x=xs, y=ys, pre_risks=pre_risks)
    result = {'id': run_id, 'game': game.name, 'initial': initial['id'], 'eta': eta,
              'method': method['id'], 'gradient_calls': calls, 'training_linear_solves': 2*calls,
              'policy_projection_calls': projections, 'projected_simplex_rows': projections*game.states,
              'defender_updates': len(xs)-1, 'runtime_seconds_including_evaluation': time.perf_counter()-started,
              'reference_value': reference['value'],
              'mean_preiterate_robust_risk': float(np.mean(pre_risks)),
              'mean_preiterate_exploitability': float(np.mean(pre_risks)-reference['value']),
              'final_robust_risk': final_risk, 'final_exploitability': final_risk-reference['value'],
              'mean_stationary_policy_robust_risk': avg_risk,
              'mean_stationary_policy_exploitability': avg_risk-reference['value'],
              'diagnostics': diagnostics}
    (folder/f'{run_id}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def main():
    protocol = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    folder = HERE/'run_01'
    folder.mkdir(exist_ok=False)
    manifest = {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                for name in ['protocol.json', 'games.py', 'run_screen.py']}
    (folder/'input_hashes.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    results, references = [], {}
    started = time.perf_counter()
    for spec in protocol['games']:
        game = make_game(spec)
        reference = shapley_reference(game)
        references[game.name] = reference
        np.savez_compressed(folder/f'game__{game.name}.npz', reward=game.reward,
                            transition=game.transition, rho=game.rho, gamma=game.gamma)
        for initial in protocol['initializations']:
            for eta in protocol['defender_step_sizes']:
                for method in protocol['methods']:
                    results.append(run_one(game, initial, method, eta, protocol, reference, folder))
        print(json.dumps({'completed_game': game.name, 'runs': len(results),
                          'elapsed_seconds': time.perf_counter()-started}), flush=True)
    (folder/'references.json').write_text(json.dumps(references, indent=2), encoding='utf-8')
    summary = {'completed': len(results), 'failed': 0, 'elapsed_seconds': time.perf_counter()-started,
               'input_sha256': manifest, 'runs': results}
    (folder/'all_results.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({'completed': len(results), 'elapsed_seconds': summary['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
