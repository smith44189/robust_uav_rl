"""Phase 6 waypoint-and-hold evaluation, with separate mission/game costs.

Policies see only spoofed observations. Metrics use simulation truth. This is
an evaluation task definition, not a claim of a flight-qualified system.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
import torch

from robust_uav_rl.algos.networks import Actor
from robust_uav_rl.envs import JammingDroneEnv


BASE_ENV = dict(randomize_target=True, target_xy_range=6., target_z_range=(1., 3.),
                fail_radius=14., episode_len_sec=20., zeta=28000., eta=2.,
                mu_max_xy=1., mu_max_z=.3, pull_rate=1., adv_action_mode="velocity")
MISSION = dict(radius_m=1., speed_mps=.5, hold_seconds=3., min_altitude_m=.2)
BASE_SCENARIOS = ("clean", "uniform", "delayed", "reverse", "horizontal", "vertical_up", "vertical_down")
# Fixed absolute boxes allow policies trained with different bounds to be compared.
SENSITIVITY_SCENARIOS = ("box_half", "box_double", "box_isotropic", "box_legacy")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_actor(path, key=None, scale=1.):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    key = key or ("user_actor" if "user_actor" in ck else "actor")
    sd = ck[key]
    actor = Actor(sd["net.0.weight"].shape[1], sd["net.4.bias"].shape[0],
                  scale, sd["net.0.weight"].shape[0])
    actor.load_state_dict(sd)
    actor.eval()
    return actor, ck


def mission_metrics(pos, vel, errors, initial_pos, target, dt, terminated, truncated):
    pos, vel, errors = np.asarray(pos), np.asarray(vel), np.asarray(errors)
    speed = np.linalg.norm(vel, axis=1)
    airborne = pos[:, 2] >= MISSION["min_altitude_m"]
    inside = ((errors <= MISSION["radius_m"]) & (speed <= MISSION["speed_mps"]) & airborne)
    streak = longest = 0
    first_hold = None
    for i, good in enumerate(inside):
        streak = streak + 1 if good else 0
        longest = max(longest, streak)
        if first_hold is None and streak * dt >= MISSION["hold_seconds"] - 1e-9:
            first_hold = (i + 1) * dt
    route = np.asarray(target) - initial_pos
    projection = np.clip((pos - initial_pos) @ route / max(float(route @ route), 1e-12), 0., 1.)
    off_route = np.linalg.norm(pos - (initial_pos + projection[:, None] * route), axis=1)
    return dict(mission_success=bool(not terminated and truncated and
                                    streak * dt >= MISSION["hold_seconds"] - 1e-9),
                ever_held=first_hold is not None, first_hold_s=first_hold,
                longest_hold_s=longest * dt, final_hold_s=streak * dt,
                terminated=bool(terminated), truncated=bool(truncated),
                took_off=bool(airborne.any()), final_error_m=float(errors[-1]),
                mean_error_m=float(errors.mean()), max_error_m=float(errors.max()),
                max_off_route_m=float(off_route.max()),
                mean_alt_ratio=float(pos[:, 2].mean() / target[2]),
                ground_time_after_2s=float((~airborne[int(2/dt):]).sum() * dt),
                duration_s=len(pos) * dt)


def evaluate_checkpoint(path, scenarios=BASE_SCENARIOS, seeds=range(720000, 720020),
                        attacker_path=None, env_overrides=None):
    actor, ck = load_actor(path)
    if actor.net[0].in_features != 52:
        raise ValueError("This Phase 6 protocol requires the original 52-dimensional actor")
    attacker = None
    if attacker_path:
        attacker, ack = load_actor(attacker_path, "adv_actor", np.ones(3, np.float32))
        if ack.get("adv_action_mode") != "velocity" or ack.get("adv_stochastic", False):
            raise ValueError("BR evaluation currently requires a deterministic velocity attacker")
        if attacker.net[0].in_features != 55:
            raise ValueError("BR attacker must consume [true state (52), previous mu (3)]")
    rows = []
    for scenario in scenarios:
        kw = dict(BASE_ENV, **(env_overrides or {}))
        if scenario == "box_half":
            kw.update(mu_max_xy=.5, mu_max_z=.15)
        elif scenario == "box_double":
            kw.update(mu_max_xy=2., mu_max_z=.6)
        elif scenario == "box_isotropic":
            kw.update(mu_max_xy=1., mu_max_z=1.)
        elif scenario == "box_legacy":
            kw.update(mu_max_xy=1., mu_max_z=.3)
        if scenario == "br" and attacker is None:
            raise ValueError("br scenario requires --attacker")
        with contextlib.redirect_stdout(io.StringIO()):
            env = JammingDroneEnv(target_pos=np.array([0., 0., 1.], np.float32), **kw)
        try:
            for seed in seeds:
                state, obs, info = env.reset(seed=int(seed))
                initial = env._getDroneStateVector(0)[:3].copy()
                rng = np.random.RandomState(int(seed) + 12345)
                direction = rng.normal(size=3)
                if scenario == "horizontal":
                    direction[2] = 0.
                if scenario in ("vertical_up", "vertical_down"):
                    direction = np.array([0., 0., 1. if scenario == "vertical_up" else -1.])
                direction = (direction / np.linalg.norm(direction)).astype(np.float32)
                onset = float(rng.uniform(3., 8.)) if scenario == "delayed" else 0.
                pos, vel, errors, yaw, inference_ns = [], [], [], [], []
                j_user = j_game = energy = 0.
                rate_hits = wall_hits = z_hits = 0
                term = trunc = False
                for k in range(int(kw["episode_len_sec"] * env.CTRL_FREQ) + 2):
                    t0 = time.perf_counter_ns()
                    with torch.no_grad():
                        u = actor(torch.as_tensor(obs).unsqueeze(0)).numpy()[0]
                    inference_ns.append(time.perf_counter_ns() - t0)
                    mu_request = direction.copy()
                    if scenario == "clean" or k * env._ctrl_dt < onset:
                        mu_request[:] = 0.
                    elif scenario == "reverse" and k * env._ctrl_dt >= 10.:
                        mu_request *= -1.
                    elif scenario == "br":
                        with torch.no_grad():
                            inp = torch.as_tensor(np.concatenate([state, env._mu]))
                            mu_request = attacker(inp.unsqueeze(0)).numpy()[0]
                    state, obs, game, term, trunc, info = env.step(u, mu_request)
                    truth = env._getDroneStateVector(0)
                    pos.append(np.asarray(info["pos"]))
                    vel.append(truth[10:13].copy())
                    errors.append(float(np.linalg.norm(info["pos_error"])))
                    yaw.append(abs(float(truth[15])))
                    j_user += float(env._last_c_user)
                    j_game += float(game)
                    mu = np.asarray(info["mu"])
                    energy += float(mu @ mu) * env._ctrl_dt
                    rate_hits += int(np.linalg.norm(info["mu_dot"]) >= env._pull_rate - 1e-5)
                    hit = np.abs(mu) >= env._mu_max_vec - 1e-5
                    wall_hits += int(hit.any())
                    z_hits += int(hit[2])
                    if term or trunc:
                        break
                if not (term or trunc):
                    raise RuntimeError("episode exceeded its declared horizon")
                row = mission_metrics(pos, vel, errors, initial, env.target_pos,
                                      env._ctrl_dt, term, trunc)
                row.update(scenario=scenario, seed=int(seed), target=env.target_pos.tolist(),
                           J_user=j_user, J_game=j_game, mu_energy_m2s=energy,
                           rate_saturation_fraction=rate_hits/len(pos),
                           box_saturation_fraction=wall_hits/len(pos),
                           z_saturation_fraction=z_hits/len(pos),
                           mean_abs_yaw_rate=float(np.mean(yaw)),
                           inference_p50_ms=float(np.median(inference_ns)/1e6),
                           inference_p95_ms=float(np.percentile(inference_ns, 95)/1e6))
                rows.append(row)
        finally:
            env.close()
    summary = {}
    for scenario in scenarios:
        group = [r for r in rows if r["scenario"] == scenario]
        keys = ("mission_success", "terminated", "took_off", "J_user", "J_game",
                "mean_error_m", "final_error_m", "max_off_route_m", "final_hold_s")
        summary[scenario] = {key: float(np.mean([r[key] for r in group])) for key in keys}
        summary[scenario]["episodes"] = len(group)
    return dict(checkpoint=str(Path(path).resolve()), checkpoint_sha256=sha256(path),
                training_updates=ck.get("total_it"), protocol=dict(env=dict(BASE_ENV, **(env_overrides or {})),
                mission=MISSION, scenarios=list(scenarios), seeds=list(seeds),
                scenario_overrides={"box_half": [.5, .5, .15], "box_double": [2., 2., .6],
                                    "box_isotropic": [1., 1., 1.], "box_legacy": [1., 1., .3]},
                note="Script suite is not a worst-case certificate; latency is local CPU only"),
                attacker_sha256=sha256(attacker_path) if attacker_path else None,
                summary=summary, episodes=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=720000)
    p.add_argument("--scenarios", nargs="+", default=list(BASE_SCENARIOS),
                   choices=list(BASE_SCENARIOS + SENSITIVITY_SCENARIOS) + ["br"])
    p.add_argument("--attacker")
    a = p.parse_args()
    if a.episodes < 1:
        p.error("episodes must be positive")
    output = Path(a.output)
    if output.exists():
        p.error("output exists; choose a new result path")
    torch.set_num_threads(1)
    result = evaluate_checkpoint(a.checkpoint, a.scenarios,
                                 range(a.seed, a.seed+a.episodes), a.attacker)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
