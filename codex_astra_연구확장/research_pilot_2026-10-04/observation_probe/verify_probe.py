"""Independent saved-trace and original-evaluator checks for the observation pilot."""
import os
import sys
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
import json
from pathlib import Path
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from robust_uav_rl.eval.mission_phase6 import evaluate_checkpoint
from run_probe import CausalVelocityObserver, digest, dump


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    rows = json.loads((OUT / "episodes.json").read_text(encoding="utf-8"))
    max_reintegration_error = 0.0
    trace_episode_count = 0
    for path in OUT.glob("traces_*.npz"):
        with np.load(path) as trace:
            for seed in config["seeds"]:
                prefix = str(seed) + "_"
                ev = trace[prefix + "ev_observed"].astype(np.float64)
                initial_ev = trace[prefix + "initial_ev"].astype(np.float64)
                increments = 0.5 * float(trace[prefix + "dt"]) * (np.vstack([initial_ev, ev[:-1]]) + ev)
                reconstructed = trace[prefix + "initial_ep"].astype(np.float64) + np.cumsum(increments, axis=0)
                err = float(np.max(np.abs(reconstructed - trace[prefix + "ep_integrated"])))
                max_reintegration_error = max(max_reintegration_error, err)
                trace_episode_count += 1
    assert trace_episode_count == len(rows) and max_reintegration_error < 1e-10

    # Policy sees exactly the same corrected observations under every position-only attack.
    invariant_count, max_action_delta, max_position_delta = 0, 0.0, 0.0
    for policy in config["policies"]:
        with np.load(OUT / f"traces_{policy['id']}_clean_integrated.npz") as clean:
            for scenario in ("uniform", "delayed", "reverse"):
                with np.load(OUT / f"traces_{policy['id']}_{scenario}_integrated.npz") as attacked:
                    for seed in config["seeds"]:
                        for suffix in ("action", "position"):
                            key = str(seed) + "_" + suffix
                            assert attacked[key].shape == clean[key].shape
                            delta = float(np.max(np.abs(attacked[key] - clean[key])))
                            if suffix == "action":
                                max_action_delta = max(max_action_delta, delta)
                            else:
                                max_position_delta = max(max_position_delta, delta)
                        invariant_count += 1
    assert max_action_delta == 0.0 and max_position_delta == 0.0

    # Perturbing only position observations after initialization cannot affect this observer.
    rng = np.random.default_rng(261004)
    initial = rng.normal(size=52).astype(np.float32)
    a, b = CausalVelocityObserver(initial, 1/30), CausalVelocityObserver(initial, 1/30)
    for _ in range(100):
        obs = rng.normal(size=(4, 13)).astype(np.float32)
        altered = obs.copy()
        altered[:, :3] += rng.normal(0, 100, size=(4, 3))
        assert np.array_equal(a.step(obs.reshape(-1)), b.step(altered.reshape(-1)))

    reference_policy = config["policies"][-1]
    check_seeds = config["seeds"][:2]
    reference = evaluate_checkpoint(reference_policy["checkpoint"], scenarios=("clean", "uniform"), seeds=check_seeds)
    reference_rows = reference["episodes"]
    ref_errors = []
    for expected in reference_rows:
        actual = next(x for x in rows if x["policy"] == reference_policy["id"] and x["mode"] == "raw"
                      and x["scenario"] == expected["scenario"] and x["seed"] == expected["seed"])
        for metric in ("J_user", "mean_error_m", "mission_success", "duration_s"):
            ref_errors.append(abs(float(actual[metric]) - float(expected[metric])))
    assert max(ref_errors) < 1e-7

    attack_raw = [x for x in rows if x["mode"] == "raw" and x["scenario"] != "clean"]
    result = dict(passed=True, checked_trace_episodes=trace_episode_count,
                  independent_reintegration_max_abs_error_m=max_reintegration_error,
                  integrated_attack_invariance_pairs=invariant_count,
                  integrated_attack_max_action_delta=max_action_delta,
                  integrated_attack_max_position_delta_m=max_position_delta,
                  observation_position_perturbation_invariance=True,
                  original_evaluator_comparison_episodes=len(reference_rows),
                  original_evaluator_max_metric_difference=max(ref_errors),
                  raw_attack_episode_mean_observation_rmse_m=float(np.mean([x["raw_observation_rmse_m"] for x in attack_raw])),
                  raw_attack_episode_mean_integrator_rmse_m=float(np.mean([x["observer_rmse_m"] for x in attack_raw])),
                  strict_mission_successes=sum(x["mission_success"] for x in rows),
                  total_episodes=len(rows), verifier_sha256=digest(__file__))
    dump(OUT / "verification.json", result)
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    manifest["verification"] = dict(passed=True, script=str(Path(__file__).resolve()),
                                    script_sha256=digest(__file__),
                                    results_sha256=digest(OUT / "verification.json"))
    manifest["trace_sha256"] = {x.name: digest(x) for x in sorted(OUT.glob("traces_*.npz"))}
    dump(OUT / "manifest.json", manifest)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
