"""Semantic regression tests for constrained actions and matched baselines.

Run: python -m robust_uav_rl.tools.check_phase6_followup
"""
import tempfile
import unittest
import json
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from robust_uav_rl.action_constraints import integrate_velocity_torch
from robust_uav_rl.algos.rddpg_asym import RDDPGAsym
from robust_uav_rl.algos.td3_baseline import TD3
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.training_dr import episode_spoofer
from robust_uav_rl.eval.mission_phase6 import mission_metrics
from robust_uav_rl.eval import followup_pipeline

torch.set_num_threads(1)


def small_rddpg(**kw):
    return RDDPGAsym(state_dim=8, obs_dim=8, user_dim=4, adv_dim=3,
                     adv_max_action=[1., 1., 1.], adv_action_mode="velocity",
                     dt=1 / 30, mu_box=[1., 1., .3], hidden_dim=16,
                     buffer_size=32, batch_size=8, device="cpu", **kw)


class ActionChecks(unittest.TestCase):
    def test_legacy_and_projected_q_actions_are_distinct(self):
        prev = torch.tensor([[0., 0., 0.]], dtype=torch.float32)
        request = torch.tensor([[1., 1., 1.]], dtype=torch.float32, requires_grad=True)
        projected = small_rddpg(critic_adv_projection="projected")
        legacy = small_rddpg(critic_adv_projection="legacy")
        got_projected = projected._critic_adv(request, prev)
        got_legacy = legacy._critic_adv(request, prev)
        self.assertLessEqual(got_projected[0, :3].norm().item(), 1.00001)
        self.assertGreater(got_legacy[0, :3].norm().item(), 1.7)
        self.assertFalse(torch.allclose(got_projected[0, 3:].detach(),
                                        got_legacy[0, 3:].detach()))

    def test_cube_vertical_attack_and_dr_are_not_clipped_at_point_three(self):
        env = SimpleNamespace(_mu=np.zeros(3, np.float32), _ctrl_dt=1/30,
                              _pull_rate=1., _mu_clip=True, _mu_max_vec=np.ones(3, np.float32),
                              _mu_max_xy=1., _mu_max_z=1., CTRL_FREQ=30)
        spoofer = episode_spoofer(env, 1, 0, 1., True)
        spoofer._dir = np.array([0., 0., 1.], np.float32)
        for _ in range(60):
            prev = env._mu.copy()
            env._mu = JammingDroneEnv._integrate_mu(env, np.array([0., 0., 1.], np.float32))
            _, projected = integrate_velocity_torch(torch.tensor(prev),
                torch.tensor([0., 0., 1.]), 1/30, 1., [1., 1., 1.])
            np.testing.assert_allclose(env._mu, projected.numpy(), atol=1e-6)
            np.testing.assert_allclose(spoofer.step(), env._mu, atol=1e-6)
        self.assertAlmostEqual(float(env._mu[2]), 1.)

    def test_environment_matches_critic(self):
        rng = np.random.RandomState(42)
        agent = small_rddpg()
        box = np.array([1., 1., .3], np.float32)
        cases = [(np.zeros(3), np.ones(3)), (box, np.ones(3)),
                 (box, -np.ones(3)), (np.zeros(3), np.zeros(3))]
        cases += [(rng.uniform(-box, box), rng.uniform(-2, 2, 3)) for _ in range(400)]
        for clipped in (True, False):
            bound = box if clipped else np.full(3, 1e8, np.float32)
            agent._adv_box_t = torch.tensor(bound)
            for prev, request in cases:
                prev, request = np.asarray(prev, np.float32), np.asarray(request, np.float32)
                env = SimpleNamespace(_mu=prev, _ctrl_dt=1 / 30, _pull_rate=1.,
                                      _mu_clip=clipped, _mu_max_vec=box)
                nxt = JammingDroneEnv._integrate_mu(env, request)
                got = agent._critic_adv(torch.tensor(request), torch.tensor(prev)).numpy()
                np.testing.assert_allclose(got[3:], nxt, atol=2e-7, rtol=0)
                np.testing.assert_allclose(got[:3], (nxt - prev) * 30, atol=4e-6, rtol=0)
                self.assertLessEqual(np.linalg.norm(got[:3]), 1.00001)

    def test_projection_gradients(self):
        # Finite differences away from the nonsmooth boundaries.
        for prev, req in [([0., 0., 0.], [.1, .2, .1]),
                          ([0., 0., 0.], [1., 1., .5]),
                          ([1., 0., 0.], [.2, .3, .1])]:
            prev = torch.tensor([prev], dtype=torch.double)
            req = torch.tensor([req], dtype=torch.double, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(
                lambda x: torch.cat(integrate_velocity_torch(
                    prev, x, 1/30, 1., [1., 1., .3]), dim=-1), (req,)))

    def test_target_and_actor_receive_executed_actions(self):
        for loss in ("mse", "logbarrier"):
            for update in ("simultaneous", "alternating"):
                agent = small_rddpg(critic_loss=loss, actor_update=update)
                rng = np.random.RandomState(7)
                for _ in range(16):
                    s, o = rng.randn(8), rng.randn(8)
                    agent.store(s, o, rng.randn(4), np.zeros(3), 1., s*.9, o*.9,
                                0., adv_mu_prev=np.array([1., 1., .3]))
                seen = []
                def check(module, args):
                    action = args[2].detach()
                    self.assertEqual(action.shape[-1], 6)
                    self.assertLessEqual(action[:, :3].norm(dim=-1).max().item(), 1.00001)
                    seen.append(action)
                handle = agent.critic_target.register_forward_pre_hook(check)
                # Force a diagonal, outward request at the box corner.
                for net in (agent.adv_actor, agent.adv_actor_target):
                    for p in net.parameters():
                        p.data.zero_()
                    net.net[4].bias.data.fill_(4.)
                agent.target_noise = 0.
                metrics = agent.train()
                metrics.update(agent.train())
                handle.remove()
                self.assertTrue(seen)
                np.testing.assert_allclose(seen[0][:, :3].numpy(), 0., atol=1e-6)
                self.assertTrue(all(np.isfinite(v) for v in metrics.values()))


class BaselineChecks(unittest.TestCase):
    def test_user_initialization_is_shared(self):
        torch.manual_seed(123)
        td3 = TD3(8, 4, hidden_dim=16, buffer_size=32, device="cpu")
        torch.manual_seed(123)
        rddpg = small_rddpg()
        for key, value in td3.actor.state_dict().items():
            self.assertTrue(torch.equal(value, rddpg.user_actor.state_dict()[key]))

    def test_td3_heads_and_actor_observations(self):
        for mode in ("obs", "true", "both"):
            for reduce in ("none", "min", "max"):
                torch.manual_seed(4)
                agent = TD3(8, 4, hidden_dim=16, batch_size=8, buffer_size=32,
                            critic_mode=mode, twin_reduce=reduce, device="cpu")
                for i in range(16):
                    o = np.full(8, i*.01, np.float32)
                    agent.store(o, np.zeros(4), 1., o*.9, 0.,
                                true_state=o+10., next_true_state=o*.9+10.)
                observed = []
                h = agent.actor.register_forward_pre_hook(
                    lambda mod, args: observed.append(args[0].detach().clone()))
                before = [p.detach().clone() for p in agent.critic.q2.parameters()]
                agent.train()
                metrics = agent.train()
                h.remove()
                changed = any(not torch.equal(a, b) for a, b in
                              zip(before, agent.critic.q2.parameters()))
                self.assertEqual(changed, reduce != "none")
                self.assertTrue(observed and observed[0].max() < 1.)
                self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
                with tempfile.TemporaryDirectory() as tmp:
                    path = str(Path(tmp) / "agent.pt")
                    agent.save(path)
                    clone = TD3(8, 4, hidden_dim=16, buffer_size=32,
                                critic_mode=mode, twin_reduce=reduce, device="cpu")
                    clone.load(path)
                    np.testing.assert_array_equal(agent.select_action(o, False),
                                                  clone.select_action(o, False))

    def test_episode_dr_is_reproducible_and_seeded(self):
        env = SimpleNamespace(_mu_max_xy=1., _mu_max_z=.3, _pull_rate=1., CTRL_FREQ=30)
        for uniform in (True, False):
            selected = 0
            for ep in range(100):
                a = episode_spoofer(env, 1, ep, .3, uniform)
                np.random.randn(100)  # unrelated training RNG use cannot change DR
                b = episode_spoofer(env, 1, ep, .3, uniform)
                self.assertEqual(a is None, b is None)
                if a is not None:
                    selected += 1
                    for _ in range(4):
                        np.testing.assert_array_equal(a.step(), b.step())
            self.assertTrue(10 < selected < 50)


class MissionChecks(unittest.TestCase):
    def test_operational_failure_counts_no_takeoff(self):
        result = {"episodes": [
            dict(terminated=False, took_off=False),
            dict(terminated=True, took_off=True),
            dict(terminated=False, took_off=True),
        ]}
        self.assertAlmostEqual(followup_pipeline.operational_failure_rate(result), 2 / 3)

    def test_selection_and_test_keep_training_box(self):
        # A default-bound evaluation can look valid while testing the wrong threat.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "runs" / "cube_s1" / "checkpoints" / "policy.pt"
            ckpt.parent.mkdir(parents=True)
            torch.save({"total_it": 100}, ckpt)
            overrides = dict(mu_max_xy=1., mu_max_z=1., pull_rate=1.)
            plan = dict(protocol=dict(evaluation_env_overrides=overrides), runs=[
                dict(name="cube_s1", arm="rddpg30", seed=1, status="completed")])
            (root / "experiment.json").write_text(json.dumps(plan), encoding="utf-8")
            def evaluate(path, scenarios, seeds, **kwargs):
                self.assertEqual(kwargs["env_overrides"], overrides)
                return dict(checkpoint=str(path), checkpoint_sha256=followup_pipeline.sha256(path),
                            summary={s: dict(mission_success=0., terminated=0., took_off=1., J_user=1.)
                                     for s in scenarios})
            with patch.object(followup_pipeline, "evaluate_checkpoint", side_effect=evaluate) as mock:
                out = root / "evaluation"
                followup_pipeline.select(root, out, 1, 1000)
                followup_pipeline.test(out / "selection.json", out, 1, True, 2000)
                self.assertEqual(mock.call_count, 2)
                self.assertIn("box_legacy", mock.call_args.args[1])

    def test_ground_and_crash_are_not_success(self):
        n = 600
        target = np.array([0., 0., 1.])
        stationary = np.tile(target, (n, 1))
        v = np.zeros_like(stationary)
        common = dict(initial_pos=np.zeros(3), target=target, dt=1/30)
        good = mission_metrics(stationary, v, np.zeros(n), terminated=False,
                               truncated=True, **common)
        self.assertTrue(good["mission_success"])
        ground = mission_metrics(stationary * 0., v, np.ones(n), terminated=False,
                                 truncated=True, **common)
        self.assertFalse(ground["mission_success"])
        crash = mission_metrics(stationary, v, np.zeros(n), terminated=True,
                                truncated=False, **common)
        self.assertFalse(crash["mission_success"])
        errors = np.zeros(n)
        errors[-30] = 2.
        broken = mission_metrics(stationary, v, errors, terminated=False,
                                 truncated=True, **common)
        self.assertFalse(broken["mission_success"])
        self.assertTrue(broken["ever_held"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
