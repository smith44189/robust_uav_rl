"""Clean-flight settling diagnostics for selected Phase 6 policies.

The diagnostic separates body yaw rotation, horizontal motion around the target,
and failure to reduce translational speed.  It does not change or retrain a
policy.  All quantities are computed from simulator truth.
"""
from __future__ import annotations

import contextlib
import io
import math
from pathlib import Path
import time

import numpy as np
import torch

from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.mission_phase6 import BASE_ENV, MISSION, load_actor, mission_metrics, sha256


TAIL_SECONDS = 5.0
ENTRY_RADIUS_M = 1.0
ORBIT_MIN_RADIUS_M = 0.20
BODY_SPIN_RATE_RADPS = 0.50
BODY_SPIN_TURNS = 0.40
ORBIT_TURNS = 0.25


def _angular_travel_turns(xy: np.ndarray, min_radius: float) -> tuple[float, float]:
    """Return absolute and net horizontal angular travel around the target."""
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 2:
        return 0.0, 0.0
    r = np.linalg.norm(xy, axis=1)
    keep = (r[:-1] >= min_radius) & (r[1:] >= min_radius)
    a, b = xy[:-1][keep], xy[1:][keep]
    if not len(a):
        return 0.0, 0.0
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dot = np.sum(a * b, axis=1)
    increments = np.arctan2(cross, dot)
    return (float(np.sum(np.abs(increments)) / (2.0 * np.pi)),
            float(abs(np.sum(increments)) / (2.0 * np.pi)))


def _transitions(mask: np.ndarray) -> tuple[int, int]:
    if len(mask) < 2:
        return 0, 0
    delta = np.diff(mask.astype(np.int8))
    return int(np.sum(delta == 1)), int(np.sum(delta == -1))


def rollout_chunk(checkpoint: str, seeds: list[int], env_overrides: dict | None = None,
                  attack_spec: dict | None = None, record_trajectory: bool = False) -> dict:
    """Evaluate a checkpoint on clean episodes and return episode diagnostics."""
    torch.set_num_threads(1)
    actor, ck = load_actor(checkpoint)
    if actor.net[0].in_features != 52:
        raise ValueError("Phase 6 settling diagnostic requires a 52-dimensional actor")
    kw = dict(BASE_ENV, **(env_overrides or {}))
    spec = dict(attack_spec or {"kind": "clean"})
    adversary = None
    if spec["kind"] == "neural":
        adversary, ack = load_actor(spec["checkpoint"], "adv_actor", np.ones(3, np.float32))
        if ack.get("adv_action_mode") != "velocity" or ack.get("adv_stochastic", False):
            raise ValueError("Unsupported neural attacker")
        if adversary.net[0].in_features != 55:
            raise ValueError("Neural attacker must consume [state, previous mu]")
    with contextlib.redirect_stdout(io.StringIO()):
        env = JammingDroneEnv(target_pos=np.array([0., 0., 1.], np.float32), **kw)
    rows = []
    try:
        for seed in seeds:
            state, obs, info = env.reset(seed=int(seed))
            del info
            rng = np.random.RandomState(int(seed) + 12345)
            direction = rng.normal(size=3)
            direction = direction / np.linalg.norm(direction)
            onset = float(rng.uniform(3., 8.))
            requested_target = np.zeros(3, dtype=np.float32)
            totals = dict(J_user=0., J_game=0., discounted_J_user=0.,
                          sum_mu2=0., discounted_sum_mu2=0., mu_energy_m2s=0.)
            wall = z_wall = rate_hit = 0
            sum_mu = sum_request = sum_rate = 0.
            initial = env._getDroneStateVector(0)[:3].copy()
            initial_rpy = env._getDroneStateVector(0)[7:10].copy() if record_trajectory else None
            trace_mu = []
            pos, vel, omega, rpy, actions, rpms, errors, inference_ns = ([] for _ in range(8))
            term = trunc = False
            for k in range(int(kw["episode_len_sec"] * env.CTRL_FREQ) + 2):
                t0 = time.perf_counter_ns()
                with torch.no_grad():
                    u = actor(torch.as_tensor(obs).unsqueeze(0)).numpy()[0]
                inference_ns.append(time.perf_counter_ns() - t0)
                kind = spec["kind"]
                request = np.zeros(3, dtype=np.float32)
                if kind == "neural":
                    with torch.no_grad():
                        request = adversary(torch.as_tensor(np.concatenate([state, env._mu])).unsqueeze(0)).numpy()[0]
                elif kind in ("uniform", "delayed", "reverse"):
                    request = direction.astype(np.float32)
                    if kind == "delayed" and k * env._ctrl_dt < onset:
                        request[:] = 0.
                    if kind == "reverse" and k * env._ctrl_dt >= 10.:
                        request *= -1.
                elif kind == "velocity":
                    request = np.asarray(spec["direction"], np.float32) * float(spec.get("rate", 1.))
                elif kind == "ramp_hold":
                    cap = env._mu_max_vec * float(spec["amplitude_fraction"])
                    requested_target = np.clip(requested_target + np.asarray(spec["direction"], np.float32)
                                               * float(spec["rate"]) * env._ctrl_dt, -cap, cap)
                    request = env.mu_dot_from_target(requested_target)
                elif kind != "clean":
                    raise ValueError(f"Unknown attack kind: {kind}")
                state, obs, game, term, trunc, info = env.step(u, request)
                mu = np.asarray(info["mu"], dtype=np.float64)
                if record_trajectory:
                    trace_mu.append(mu.copy())
                mu2 = float(mu @ mu)
                totals["J_user"] += float(env._last_c_user)
                totals["J_game"] += float(game)
                totals["discounted_J_user"] += .99 ** k * float(env._last_c_user)
                totals["sum_mu2"] += mu2
                totals["discounted_sum_mu2"] += .99 ** k * mu2
                totals["mu_energy_m2s"] += mu2 * env._ctrl_dt
                hits = np.abs(mu) >= env._mu_max_vec - 1e-5
                wall += int(hits.any())
                z_wall += int(hits[2])
                actual_rate = float(np.linalg.norm(info["mu_dot"]))
                rate_hit += int(actual_rate >= env._pull_rate - 1e-5)
                sum_mu += float(np.linalg.norm(mu))
                sum_request += float(np.linalg.norm(request))
                sum_rate += actual_rate
                truth = env._getDroneStateVector(0)
                p = truth[0:3].copy()
                pos.append(p)
                vel.append(truth[10:13].copy())
                omega.append(truth[13:16].copy())
                rpy.append(truth[7:10].copy())
                rpms.append(truth[16:20].copy())
                actions.append(np.asarray(u, dtype=np.float64).copy())
                errors.append(float(np.linalg.norm(env.target_pos - p)))
                if term or trunc:
                    break
            if not (term or trunc):
                raise RuntimeError("episode exceeded its declared horizon")

            pos = np.asarray(pos)
            vel = np.asarray(vel)
            omega = np.asarray(omega)
            rpy = np.asarray(rpy)
            actions = np.asarray(actions)
            rpms = np.asarray(rpms)
            errors = np.asarray(errors)
            dt = float(env._ctrl_dt)
            tail_n = max(1, min(len(pos), int(round(TAIL_SECONDS / dt))))
            sl = slice(len(pos) - tail_n, len(pos))
            speed = np.linalg.norm(vel, axis=1)
            airborne = pos[:, 2] >= MISSION["min_altitude_m"]
            inside_radius = (errors <= ENTRY_RADIUS_M) & airborne
            entries, exits = _transitions(inside_radius)
            indices = np.flatnonzero(inside_radius)
            first_entry_s = None if not len(indices) else float((indices[0] + 1) * dt)
            after = inside_radius[indices[0]:] if len(indices) else np.zeros(0, dtype=bool)

            rel_xy = pos[sl, :2] - np.asarray(env.target_pos[:2])
            radius_xy = np.linalg.norm(rel_xy, axis=1)
            orbit_abs, orbit_net = _angular_travel_turns(rel_xy, ORBIT_MIN_RADIUS_M)
            yaw_abs_turns = float(np.sum(np.abs(omega[sl, 2])) * dt / (2.0 * np.pi))
            yaw_net_turns = float(abs(np.sum(omega[sl, 2])) * dt / (2.0 * np.pi))
            yaw_angle_increments = np.angle(np.exp(1j * np.diff(rpy[sl, 2])))
            yaw_angle_abs_turns = float(np.sum(np.abs(yaw_angle_increments)) / (2.0 * np.pi))
            yaw_angle_net_turns = float(abs(np.sum(yaw_angle_increments)) / (2.0 * np.pi))
            mean_abs_yaw_rate = float(np.mean(np.abs(omega[sl, 2])))
            body_spin_like = bool(mean_abs_yaw_rate >= BODY_SPIN_RATE_RADPS or
                                  yaw_abs_turns >= BODY_SPIN_TURNS)
            position_orbit_like = bool(orbit_abs >= ORBIT_TURNS and
                                       float(np.mean(radius_xy)) >= ORBIT_MIN_RADIUS_M)

            base = mission_metrics(pos, vel, errors, initial, env.target_pos, dt, term, trunc)
            operational_failure = bool(term or not base["took_off"])
            if operational_failure:
                failure_type = "operational_failure"
            elif base["mission_success"]:
                failure_type = "success"
            elif not len(indices):
                failure_type = "never_entered_1m"
            elif errors[-1] > ENTRY_RADIUS_M:
                failure_type = "left_after_entry"
            elif float(np.mean(speed[sl])) > MISSION["speed_mps"]:
                failure_type = "moving_near_target"
            else:
                failure_type = "intermittent_hold"

            row = dict(base, seed=int(seed), target=env.target_pos.tolist(),
                       operational_failure=operational_failure,
                       failure_type=failure_type,
                       entered_1m=bool(len(indices)), first_entry_s=first_entry_s,
                       entries_1m=entries + int(bool(inside_radius[0])), exits_1m=exits,
                       dwell_1m_s=float(np.sum(inside_radius) * dt),
                       dwell_after_entry_fraction=float(np.mean(after)) if len(after) else 0.0,
                       final5_error_m=float(np.mean(errors[sl])),
                       final5_speed_mps=float(np.mean(speed[sl])),
                       final5_speed_p95_mps=float(np.percentile(speed[sl], 95)),
                       final5_within_1m_fraction=float(np.mean(inside_radius[sl])),
                       final5_below_speed_fraction=float(np.mean(speed[sl] <= MISSION["speed_mps"])),
                       final5_xy_radius_m=float(np.mean(radius_xy)),
                       final5_xy_radius_std_m=float(np.std(radius_xy)),
                       final5_path_length_m=float(np.sum(np.linalg.norm(np.diff(pos[sl], axis=0), axis=1))),
                       final5_orbit_abs_turns=orbit_abs, final5_orbit_net_turns=orbit_net,
                       final5_mean_abs_yaw_rate_radps=mean_abs_yaw_rate,
                       final5_yaw_abs_turns=yaw_abs_turns, final5_yaw_net_turns=yaw_net_turns,
                       final5_yaw_angle_abs_turns=yaw_angle_abs_turns,
                       final5_yaw_angle_net_turns=yaw_angle_net_turns,
                       final5_mean_abs_roll_pitch_rate_radps=float(np.mean(np.linalg.norm(omega[sl, :2], axis=1))),
                       final5_mean_abs_roll_pitch_rad=float(np.mean(np.linalg.norm(rpy[sl, :2], axis=1))),
                       final5_action_motor_spread=float(np.mean(np.std(actions[sl], axis=1))),
                       final5_action_variation=float(np.mean(np.linalg.norm(np.diff(actions[sl], axis=0), axis=1))) if tail_n > 1 else 0.0,
                       final5_rpm_motor_spread=float(np.mean(np.std(rpms[sl], axis=1))),
                       final5_rpm_variation=float(np.mean(np.linalg.norm(np.diff(rpms[sl], axis=0), axis=1))) if tail_n > 1 else 0.0,
                       body_spin_like=body_spin_like, position_orbit_like=position_orbit_like,
                       both_spin_and_orbit=bool(body_spin_like and position_orbit_like),
                       inference_p50_ms=float(np.median(inference_ns) / 1e6),
                       inference_p95_ms=float(np.percentile(inference_ns, 95) / 1e6))
            row.update(totals)
            n = len(pos)
            row.update(box_saturation_fraction=wall / n, z_saturation_fraction=z_wall / n,
                       rate_saturation_fraction=rate_hit / n, mean_mu_m=sum_mu / n,
                       mean_request_rate_mps=sum_request / n, mean_executed_rate_mps=sum_rate / n)
            if abs(row["J_user"] - row["J_game"] - kw["eta"] ** 2 * row["sum_mu2"]) > .02:
                raise ValueError("Game/energy identity mismatch")
            if record_trajectory:
                row["trajectory"] = dict(dt=dt, initial_position=initial.tolist(),
                    initial_rpy=initial_rpy.tolist(), position=pos.tolist(), velocity=vel.tolist(),
                    rpy=rpy.tolist(), mu=np.asarray(trace_mu).tolist(),
                    observed_position=(pos - np.asarray(trace_mu)).tolist(),
                    observed_position_definition="Position implied by corrupted error e+mu: p-mu; next observation timing",
                    error=errors.tolist(), actions=actions.tolist())
            rows.append(row)
    finally:
        env.close()
    return dict(checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=sha256(checkpoint),
                training_updates=ck.get("total_it"), seeds=list(map(int, seeds)), episodes=rows,
                environment=kw, attack=spec)
