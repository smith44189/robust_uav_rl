"""Offline sensitivity of saved BR critic targets to noise on the frozen victim.

No environment stepping, optimization, checkpoint modification, or policy selection.
Paired comparisons use identical adversary-target noise and differ only in victim
target-action noise. This measures critic sensitivity, not the cause of BR weakness.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
FROZEN = ROOT / "experiments/phase6_stage23_s1s2_20260916/source"
sys.path.insert(0, str(FROZEN))
from robust_uav_rl.algos.networks import Actor, TwinCritic
from robust_uav_rl.action_constraints import integrate_velocity_torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def actor_from(weights, scale):
    actor = Actor(weights["net.0.weight"].shape[1], weights["net.4.bias"].shape[0],
                  scale, weights["net.0.weight"].shape[0])
    actor.load_state_dict(weights)
    actor.eval()
    return actor


def source_audit():
    prefix = FROZEN / "robust_uav_rl"
    claims = [
        ("deterministic_victim_during_data_collection", "train_best_response.py",
         "u  = agent.select_user_action(obs, add_noise=False)"),
        ("target_victim_noise_draw", "algos/rddpg_asym.py", "noise_u = (torch.randn_like(u)"),
        ("target_victim_noise_added_without_freeze_user_guard", "algos/rddpg_asym.py",
         "u_tilde = (self._user_policy(next_obs, target=True) + noise_u)"),
        ("default_target_noise_sd", "algos/rddpg_asym.py", "target_noise: float"),
        ("default_target_noise_clip", "algos/rddpg_asym.py", "target_noise_clip: float"),
        ("BR_uses_constructor_defaults_for_target_noise", "train_best_response.py", "agent = RDDPGAsym("),
        ("replay_masks_true_termination_only", "train_best_response.py", "agent.store(state, obs, u, mu_exec, c, ns, no, float(term)"),
        ("Bellman_target", "algos/rddpg_asym.py", "target_q = cost + (1.0 - done) * self.gamma * q_next"),
        ("actor_target_executed_action_projection", "algos/rddpg_asym.py", "executed, mu_next = integrate_velocity_torch("),
        ("BR_track_selection_undiscounted", "tools/run_phase6_stage23.py", "score_key = 'J_user' if objective == 'track'"),
    ]
    result = []
    for finding, relative, needle in claims:
        path = prefix / relative
        lines = path.read_text(encoding="utf-8").splitlines()
        matches = [i + 1 for i, line in enumerate(lines) if needle in line]
        assert matches, (finding, needle)
        result.append(dict(finding=finding, path=str(path.relative_to(ROOT)), lines=matches,
                           source_sha256=sha(path)))
    return result


def analyze_victim(victim, trace_paths, transitions, draws, rng):
    ck_path = Path(victim["br_checkpoint"])
    victim_path = Path(victim["checkpoint"])
    checkpoint = torch.load(ck_path, map_location="cpu", weights_only=False)
    victim_checkpoint = torch.load(victim_path, map_location="cpu", weights_only=False)
    assert checkpoint["critic_mode"] == "both"
    assert checkpoint["twin_reduce"] == "min"
    assert checkpoint["critic_adv_projection"] == "projected"
    assert checkpoint["adv_action_mode"] == "velocity"
    assert not checkpoint.get("adv_stochastic", False)
    assert not checkpoint.get("adv_episode_z", False)
    assert checkpoint.get("actor_residual_scale", 1.) == 1.
    victim_weights = victim_checkpoint.get("user_actor", victim_checkpoint.get("actor"))
    for name in ("user_actor", "user_actor_target", "user_actor_anchor"):
        assert all(torch.equal(v, checkpoint[name][k]) for k, v in victim_weights.items()), name
    user_target = actor_from(checkpoint["user_actor_target"], 1.)
    adversary_target = actor_from(checkpoint["adv_actor_target"], np.ones(3, np.float32))
    adversary_online = actor_from(checkpoint["adv_actor"], np.ones(3, np.float32))
    critic = TwinCritic(104, 4, 6, checkpoint["critic_target"]["q1.0.weight"].shape[0])
    critic.load_state_dict(checkpoint["critic_target"])
    critic.eval()
    rows, trace_checks = [], []
    for path in trace_paths:
        with np.load(path) as trace:
            state = torch.as_tensor(trace["state"], dtype=torch.float32)
            obs = torch.as_tensor(trace["obs"], dtype=torch.float32)
            mu = torch.as_tensor(trace["mu"], dtype=torch.float32)
            n = len(trace["user_action"])
            assert state.shape == obs.shape == (n + 1, 52) and mu.shape == (n + 1, 3)
            dt = float(trace["dt"])
            assert abs(dt - 1/30) < 1e-8
            with torch.inference_mode():
                user_now = user_target(obs[:-1])
                adversary_now = adversary_online(torch.cat([state[:-1], mu[:-1]], dim=-1))
                request = torch.as_tensor(trace["request"], dtype=torch.float32)
                projected, mu_next = integrate_velocity_torch(mu[:-1], request, dt, 1., [1., 1., .3])
            user_error = float(np.max(np.abs(user_now.numpy() - trace["user_action"])))
            attack_error = float(np.max(np.abs(adversary_now.numpy() - trace["attack_raw"])))
            worst_user_row = int(np.argmax(np.max(np.abs(user_now.numpy() - trace["user_action"]), axis=1)))
            worst_attack_row = int(np.argmax(np.max(np.abs(adversary_now.numpy() - trace["attack_raw"]), axis=1)))
            with torch.inference_mode():
                single_user = user_target(obs[worst_user_row:worst_user_row + 1]).numpy()[0]
                single_attack_input = torch.cat([state[worst_attack_row], mu[worst_attack_row]]).unsqueeze(0)
                single_attack = adversary_online(single_attack_input).numpy()[0]
            user_single_error = float(np.max(np.abs(single_user - trace["user_action"][worst_user_row])))
            attack_single_error = float(np.max(np.abs(single_attack - trace["attack_raw"][worst_attack_row])))
            assert max(user_single_error, attack_single_error) < 1e-6
            projection_error = float(np.max(np.abs(projected.numpy() - trace["executed"])))
            mu_error = float(torch.max(torch.abs(mu_next - mu[1:])))
            history_error = 0.
            for frame in range(4):
                history_index = np.maximum(np.arange(n + 1) - 3 + frame, 0)
                difference = obs[:, frame * 13:frame * 13 + 3] - state[:, frame * 13:frame * 13 + 3]
                history_error = max(history_error, float(torch.max(torch.abs(difference - mu[history_index]))))
            # Batched and original single-row float32 GEMM can differ at about 1e-5.
            assert max(user_error, attack_error) < 1e-4, (path.name, user_error, attack_error)
            assert max(projection_error, mu_error, history_error) < 1e-5, (path.name, projection_error, mu_error, history_error)
            trace_checks.append(dict(trace=str(path), sha256=sha(path), transitions=n,
                                     user_action_max_error=user_error, attack_raw_max_error=attack_error,
                                     worst_row_single_user_max_error=user_single_error,
                                     worst_row_single_attack_max_error=attack_single_error,
                                     executed_projection_max_error=projection_error, mu_update_max_error=mu_error,
                                     observation_history_max_error=history_error,
                                     float32_actor_tolerance=1e-4, projection_history_tolerance=1e-5))
            indices = np.unique(np.linspace(0, n - 1, min(transitions, n), dtype=int))
            next_state = state[indices + 1].repeat_interleave(draws, dim=0)
            next_obs = obs[indices + 1].repeat_interleave(draws, dim=0)
            next_mu = mu[indices + 1].repeat_interleave(draws, dim=0)
            shape = (len(indices) * draws,)
            noise_adv = torch.as_tensor(np.clip(rng.normal(0., .2, shape + (3,)), -.5, .5), dtype=torch.float32)
            noise_user = torch.as_tensor(np.clip(rng.normal(0., .2, shape + (4,)), -.5, .5), dtype=torch.float32)
            with torch.inference_mode():
                deterministic_u = user_target(next_obs)
                noisy_u = (deterministic_u + noise_user).clamp(-1., 1.)
                next_adv = (adversary_target(torch.cat([next_state, next_mu], dim=-1)) + noise_adv).clamp(-1., 1.)
                adv_velocity, adv_mu = integrate_velocity_torch(next_mu, next_adv, dt, 1., [1., 1., .3])
                critic_state = torch.cat([next_state, next_obs], dim=-1)
                critic_action = torch.cat([adv_velocity, adv_mu], dim=-1)
                q0a, q0b = critic(critic_state, deterministic_u, critic_action)
                q1a, q1b = critic(critic_state, noisy_u, critic_action)
                q0 = torch.minimum(q0a, q0b).reshape(len(indices), draws).numpy()
                q1 = torch.minimum(q1a, q1b).reshape(len(indices), draws).numpy()
                action_delta = (noisy_u - deterministic_u).reshape(len(indices), draws, 4).numpy()
            for j, step in enumerate(indices):
                terminated = bool(trace["terminated"][step])
                truncated = bool(trace["truncated"][step])
                delta = .99 * (not terminated) * (q1[j] - q0[j])
                rows.append(dict(trace=path.name, step=int(step), terminated=terminated, truncated=truncated,
                                 deterministic_user_Q_mean=float(q0[j].mean()),
                                 noisy_user_Q_mean=float(q1[j].mean()),
                                 paired_Bellman_target_shift_mean=float(delta.mean()),
                                 paired_Bellman_target_shift_abs_mean=float(np.abs(delta).mean()),
                                 paired_Bellman_target_shift_sd=float(delta.std(ddof=1)),
                                 paired_Bellman_target_shift_abs_max=float(np.abs(delta).max()),
                                 user_action_perturbation_rms=float(np.sqrt(np.mean(action_delta[j] ** 2))),
                                 target_shift_relative_to_Q_abs=float(np.abs(delta).mean() / max(np.abs(q0[j]).mean(), 1e-9))))
    active = [r for r in rows if not r["terminated"]]
    summary = {k: float(np.mean([r[k] for r in active])) for k in (
        "deterministic_user_Q_mean", "paired_Bellman_target_shift_mean", "paired_Bellman_target_shift_abs_mean",
        "paired_Bellman_target_shift_sd", "user_action_perturbation_rms", "target_shift_relative_to_Q_abs")}
    return dict(victim=victim["id"], victim_checkpoint=str(victim_path), br_checkpoint=str(ck_path),
                victim_sha256=sha(victim_path), br_sha256=sha(ck_path),
                frozen_user_networks_equal=True, trace_checks=trace_checks,
                sampled_transitions=len(rows), sampled_nonterminal_transitions=len(active),
                noise_draws_per_transition=draws, summary_over_nonterminal_states=summary,
                timeout_transitions=[r for r in rows if r["truncated"]], state_diagnostics=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=BASE / "run_01/protocol.json")
    parser.add_argument("--trace-dir", type=Path, default=BASE / "run_01/test/traces")
    parser.add_argument("--transitions", type=int, default=24)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--rng-seed", type=int, default=261004303)
    parser.add_argument("--output", type=Path, default=BASE / "target_action_probe_results.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = json.loads(args.protocol.read_text(encoding="utf-8"))
    rng = np.random.default_rng(args.rng_seed)
    all_results = []
    for victim in cfg["victims"]:
        paths = sorted(args.trace_dir.glob(victim["id"] + "__br_identity__*.npz"))
        if len(paths) != len(cfg["trace_test_seeds"]):
            raise FileNotFoundError(f"Incomplete baseline BR traces for {victim['id']}: {len(paths)}")
        assert sha(victim["checkpoint"]) == victim["checkpoint_sha256"]
        assert sha(victim["br_checkpoint"]) == victim["br_checkpoint_sha256"]
        all_results.append(analyze_victim(victim, paths, args.transitions, args.draws, rng))
    result = dict(status="completed", interpretation="Offline perturbation of a saved critic's Bellman target; not a causal test of training quality or actual-return improvement.",
                  setting=dict(gamma=.99, target_noise_sd=.2, target_noise_clip=.5, victim_action_clip=[-1., 1.],
                               attack_noise="same draws in both paired evaluations", rng_seed=args.rng_seed,
                               transition_selection=f"uniform deterministic grid of up to {args.transitions} steps per baseline BR trace",
                               timeout_handling="saved terminated mask only, exactly as original BR; truncation retains bootstrap",
                               immediate_cost="identical in both arms and cancels from the reported target difference"),
                  source_audit=source_audit(), results=all_results,
                  input_protocol=str(args.protocol), input_protocol_sha256=sha(args.protocol),
                  script_sha256=sha(__file__),
                  limitations=["Replay buffer was not saved; current BR test trajectories proxy the input distribution.",
                               "Critic value changes do not establish the direction of real return changes.",
                               "Learned weights are fixed; disabling smoothing at evaluation does not repair past training.",
                               "The alternate deterministic-user target still shares TD3 adversary target smoothing.",
                               "No optimization, new checkpoint selection, or training performed."])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "results": [{"victim": r["victim"],
                     "sampled_transitions": r["sampled_transitions"], **r["summary_over_nonterminal_states"]}
                    for r in all_results]}, indent=2))


if __name__ == "__main__":
    main()
