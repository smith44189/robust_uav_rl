"""Small, causal Phase-6 observation diagnostic; no training or checkpoint selection.

The observer sees reset observation and subsequent observed velocity errors only.
Simulation truth is used exclusively for measurement, after the action is chosen.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import gym_pybullet_drones
from robust_uav_rl.eval.mission_phase6 import BASE_ENV, load_actor, mission_metrics
from robust_uav_rl.envs import JammingDroneEnv


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


class CausalVelocityObserver:
    """e_p_dot = e_v for a static target; trapezoid uses past/current observations."""

    def __init__(self, initial_observation, dt):
        frames = np.asarray(initial_observation).reshape(4, 13)
        self.dt = float(dt)
        self.ep = frames[-1, :3].astype(np.float64).copy()
        self.previous_ev = frames[-1, 3:6].astype(np.float64).copy()
        self.frames = deque((x.copy() for x in frames), maxlen=4)

    def step(self, observation):
        frame = np.asarray(observation).reshape(4, 13)[-1].copy()
        ev = frame[3:6].astype(np.float64)
        self.ep = self.ep + 0.5 * self.dt * (self.previous_ev + ev)
        self.previous_ev = ev.copy()
        frame[:3] = self.ep
        self.frames.append(frame)
        return np.concatenate(self.frames).astype(np.float32)


def observer_check():
    frame = np.zeros(13, dtype=np.float32)
    frame[:3] = [2, -1, 4]
    frame[3:6] = [-0.5, 0.2, 1]
    observer = CausalVelocityObserver(np.tile(frame, 4), 0.1)
    for _ in range(20):
        output = observer.step(np.tile(frame, 4))
    expected = frame[:3].astype(float) + 2.0 * frame[3:6]
    err = float(np.max(np.abs(observer.ep - expected)))
    assert err < 1e-6 and output.shape == (52,)
    assert np.array_equal(output.reshape(4, 13)[:, 3:6], np.tile(frame[3:6], (4, 1)))
    return {"constant_velocity_signed_integration_max_error": err, "passed": True}


def evaluate_job(job):
    if not globals().get("_TORCH_CONFIGURED", False):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        globals()["_TORCH_CONFIGURED"] = True
    policy, scenario, mode, seeds, save_traces = job
    actor, _ = load_actor(policy["checkpoint"])
    if actor.net[0].in_features != 52:
        raise ValueError("Expected original 52-dimensional Phase6 actor")
    rows, traces = [], {}
    kw = dict(BASE_ENV, sensor_noise_p=0.0, gui=False, record=False)
    with contextlib.redirect_stdout(io.StringIO()):
        env = JammingDroneEnv(target_pos=np.array([0., 0., 1.], np.float32), **kw)
    assert not env._sensor_on and env._n_frames == 4
    try:
        for seed in seeds:
            state, observation, _ = env.reset(seed=int(seed))
            initial = env._getDroneStateVector(0)[:3].copy()
            observer = CausalVelocityObserver(observation, env._ctrl_dt)
            policy_input = observation.copy()
            rng = np.random.RandomState(int(seed) + 12345)
            direction = rng.normal(size=3)
            direction = (direction / np.linalg.norm(direction)).astype(np.float32)
            onset = float(rng.uniform(3., 8.)) if scenario == "delayed" else 0.
            positions, velocities, errors = [], [], []
            ep_truth, ep_raw, ep_est, ev_observed, actions, mus = [], [], [], [], [], []
            j_user = j_track = 0.0
            terminated = truncated = False
            start_ep = observation.reshape(4, 13)[-1, :3].copy()
            start_ev = observation.reshape(4, 13)[-1, 3:6].copy()
            for k in range(int(kw["episode_len_sec"] * env.CTRL_FREQ) + 2):
                with torch.inference_mode():
                    action = actor(torch.from_numpy(policy_input).unsqueeze(0)).numpy()[0]
                request = direction.copy()
                if scenario == "clean" or k * env._ctrl_dt < onset:
                    request[:] = 0.
                elif scenario == "reverse" and k * env._ctrl_dt >= 10.:
                    request *= -1.
                state, observation, _, terminated, truncated, info = env.step(action, request)
                # Observer uses observation only. No state, mu, target, or position is passed.
                corrected = observer.step(observation)
                policy_input = corrected if mode == "integrated" else observation
                truth = env._getDroneStateVector(0)
                true_ep = env.target_pos - truth[:3]
                positions.append(truth[:3].copy())
                velocities.append(truth[10:13].copy())
                errors.append(float(np.linalg.norm(true_ep)))
                ep_truth.append(true_ep.copy())
                ep_raw.append(observation.reshape(4, 13)[-1, :3].copy())
                ep_est.append(observer.ep.copy())
                ev_observed.append(observation.reshape(4, 13)[-1, 3:6].copy())
                actions.append(action.copy())
                mus.append(np.asarray(info["mu"]).copy())
                j_user += float(env._last_c_user)
                j_track += float(env._last_c_track)
                if terminated or truncated:
                    break
            if not (terminated or truncated):
                raise RuntimeError("Episode did not terminate at declared horizon")
            truth_arr, raw_arr, est_arr = map(np.asarray, (ep_truth, ep_raw, ep_est))
            estimate_error = np.linalg.norm(est_arr - truth_arr, axis=1)
            raw_error = np.linalg.norm(raw_arr - truth_arr, axis=1)
            row = mission_metrics(positions, velocities, errors, initial, env.target_pos,
                                  env._ctrl_dt, terminated, truncated)
            row.update(policy=policy["id"], scenario=scenario, mode=mode, seed=int(seed),
                       target=env.target_pos.tolist(), direction=direction.tolist(),
                       delayed_onset_s=onset, J_user=j_user, J_track=j_track,
                       operational_failure=bool(terminated or not row["took_off"]),
                       observer_rmse_m=float(np.sqrt(np.mean(estimate_error ** 2))),
                       observer_final_error_m=float(estimate_error[-1]),
                       observer_max_error_m=float(estimate_error.max()),
                       raw_observation_rmse_m=float(np.sqrt(np.mean(raw_error ** 2))),
                       n_steps=len(errors))
            rows.append(row)
            if save_traces:
                prefix = str(seed)
                for name, values in dict(ep_true=truth_arr, ep_raw=raw_arr, ep_integrated=est_arr,
                                         ev_observed=ev_observed, action=actions, mu=mus,
                                         initial_ep=start_ep, initial_ev=start_ev,
                                         position=positions, velocity=velocities).items():
                    traces[prefix + "_" + name] = np.asarray(values)
                traces[prefix + "_dt"] = np.asarray(env._ctrl_dt)
    finally:
        env.close()
    return policy["id"], scenario, mode, rows, traces


def aggregate(rows):
    metrics = ("J_user", "J_track", "mission_success", "operational_failure", "mean_error_m",
               "duration_s", "observer_rmse_m", "observer_final_error_m", "observer_max_error_m",
               "raw_observation_rmse_m")
    groups = []
    for policy in sorted(set(x["policy"] for x in rows)):
        for scenario in ("clean", "uniform", "delayed", "reverse"):
            selected = [x for x in rows if x["policy"] == policy and x["scenario"] == scenario]
            modes = {}
            for mode in ("raw", "integrated"):
                subset = [x for x in selected if x["mode"] == mode]
                modes[mode] = {m: float(np.mean([x[m] for x in subset])) for m in metrics}
                modes[mode]["episodes"] = len(subset)
            paired = []
            for seed in sorted(set(x["seed"] for x in selected)):
                raw = next(x for x in selected if x["seed"] == seed and x["mode"] == "raw")
                integrated = next(x for x in selected if x["seed"] == seed and x["mode"] == "integrated")
                assert raw["target"] == integrated["target"]
                paired.append(integrated["J_user"] - raw["J_user"])
            groups.append(dict(policy=policy, scenario=scenario, modes=modes,
                               paired_delta_J_user_mean=float(np.mean(paired)),
                               paired_cost_improvements=sum(x < 0 for x in paired)))
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed-start", type=int, default=26100400)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bridge_path = ROOT / "research_review_2026-09-09/phase6_followup/bridge_results_2026-09-14/results.json"
    bridge = json.loads(bridge_path.read_text(encoding="utf-8"))
    policies = []
    for arm in ("clean", "dr_only", "rddpg_dr"):
        item = next(x for x in bridge if x["era"] == "current" and x["stage"] == "selected"
                    and x["seed"] == 1 and x["arm"] == arm)
        policies.append({"id": "current_" + arm + "_s1", "checkpoint": item["checkpoint"],
                         "sha256": digest(item["checkpoint"]),
                         "selection": "pre-existing bridge selected checkpoint; seed1 chosen before pilot"})
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    source_paths = [Path(__file__), bridge_path] + [ROOT / x for x in (
        "robust_uav_rl/eval/mission_phase6.py", "robust_uav_rl/envs/jamming_drone_env.py",
        "robust_uav_rl/algos/networks.py", "robust_uav_rl/action_constraints.py")]
    sim_root = Path(gym_pybullet_drones.__file__).resolve().parent
    source_paths += sorted(sim_root.rglob("*.py")) + sorted(sim_root.rglob("*.urdf"))
    source_hashes = {str(x): digest(x) for x in source_paths}
    config = dict(episodes_per_cell=args.episodes, workers=args.workers, seeds=seeds,
                  scenarios=["clean", "uniform", "delayed", "reverse"], modes=["raw", "integrated"],
                  env=dict(BASE_ENV, sensor_noise_p=0.0, gui=False, record=False), policies=policies,
                  observer="ep_t=ep_(t-1)+dt*(observed_ev_(t-1)+observed_ev_t)/2; reset ep from obs0",
                  policy_input="4 causal frames, replacing ep only with integrated ep",
                  scope="Mechanism diagnostic, 3 fixed policies from one training seed; no training, no selection",
                  limitations=["Assumes clean initial position error and clean velocity at every step",
                               "Correction changes policy input distribution",
                               "Numerical integration can drift; this is not exact oracle state",
                               "Episode counts do not replace independent training seeds",
                               "Only scripted attacks; no adaptive worst-case guarantee"])
    dump(OUT / "config.json", config)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), interpreter=sys.executable,
                    python=sys.version, platform=platform.platform(), numpy=np.__version__, torch=torch.__version__,
                    device="cpu", simulator_root=str(sim_root),
                    simulator_git_commit="unavailable: vendored directory has no independent .git metadata",
                    root_git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    pybullet=importlib.metadata.version("pybullet"), source_sha256=source_hashes,
                    checkpoints=policies, observer_self_check=observer_check())
    dump(OUT / "manifest.json", manifest)
    jobs = [(p, s, m, seeds, True) for p in policies for s in config["scenarios"] for m in config["modes"]]
    rows = []
    started = time.perf_counter()
    dump(OUT / "status.json", {"status": "running", "completed_jobs": 0, "total_jobs": len(jobs)})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(evaluate_job, x) for x in jobs]):
            policy, scenario, mode, new_rows, traces = future.result()
            rows.extend(new_rows)
            np.savez_compressed(OUT / f"traces_{policy}_{scenario}_{mode}.npz", **traces)
            done = len(rows) // args.episodes
            dump(OUT / "episodes.partial.json", rows)
            dump(OUT / "status.json", {"status": "running", "completed_jobs": done,
                                      "total_jobs": len(jobs), "elapsed_s": time.perf_counter() - started})
            print(f"completed {done}/{len(jobs)} {policy} {scenario} {mode}", flush=True)
    rows.sort(key=lambda x: (x["policy"], x["scenario"], x["mode"], x["seed"]))
    dump(OUT / "episodes.json", rows)
    summary = dict(groups=aggregate(rows), total_episodes=len(rows), elapsed_s=time.perf_counter() - started,
                   interpretation=config["scope"], limitations=config["limitations"])
    dump(OUT / "summary.json", summary)
    changed = [p for p, before in source_hashes.items() if digest(p) != before]
    changed += [p["checkpoint"] for p in policies if digest(p["checkpoint"]) != p["sha256"]]
    manifest["source_and_checkpoints_unchanged"] = not changed
    manifest["changed_inputs"] = changed
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["output_sha256"] = {x.name: digest(x) for x in sorted(OUT.glob("*.json"))
                                if x.name not in ("manifest.json", "status.json", "episodes.partial.json")}
    dump(OUT / "manifest.json", manifest)
    dump(OUT / "status.json", dict(status="complete", total_episodes=len(rows),
                                  elapsed_s=summary["elapsed_s"], inputs_unchanged=not changed))
    assert not changed, "Input files changed during execution"
    print(json.dumps({"total_episodes": len(rows), "elapsed_s": summary["elapsed_s"], "output": str(OUT)}))


if __name__ == "__main__":
    main()
