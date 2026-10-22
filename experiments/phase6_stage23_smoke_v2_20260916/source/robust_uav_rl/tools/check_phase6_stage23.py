"""Independent rollout parity and eta/discount semantics before long BR runs."""
import contextlib
import io
from pathlib import Path
import unittest

import numpy as np
import torch

from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.mission_phase6 import BASE_ENV, evaluate_checkpoint, load_actor
from robust_uav_rl.eval.worst_script_phase6 import rollout

ROOT=Path(__file__).resolve().parents[2]


class AttackChecks(unittest.TestCase):
    def test_neural_attack_matches_mission_evaluator_including_first_action(self):
        torch.set_num_threads(1)
        victim=ROOT/'experiments/phase6_fourarm_full_s1_20260911/runs/dr30_sq_s1/checkpoints/td3_s2000k.pt'
        adversary=ROOT/'experiments/phase6_fourarm_full_s1_20260911/runs/rddpg30_s1/checkpoints/rddpg_asym_final.pt'
        seeds=[11010001,11010002]
        actor,_=load_actor(victim)
        attacker,_=load_actor(adversary,'adv_actor',np.ones(3,np.float32))
        reference=evaluate_checkpoint(victim,['br'],seeds,str(adversary))
        outputs={}
        for eta in (0.,2.):
            with contextlib.redirect_stdout(io.StringIO()):
                env=JammingDroneEnv(target_pos=np.array([0.,0.,1.],np.float32),**dict(BASE_ENV,eta=eta))
            try:
                outputs[eta]=rollout(env,actor,None,seeds,attacker=attacker,gamma=1.)
            finally:
                env.close()
        for expected, actual, zero in zip(reference['episodes'],outputs[2.]['episodes'],outputs[0.]['episodes']):
            for key in ('J_user','J_game','duration_s','mission_success','terminated','mean_error_m','mu_energy_m2s'):
                self.assertAlmostEqual(expected[key],actual[key],places=6,msg=key)
            self.assertAlmostEqual(actual['J_user'],actual['discounted_J_user'],places=7)
            self.assertAlmostEqual(actual['J_game'],actual['discounted_J_game'],places=7)
            self.assertAlmostEqual(zero['J_game'],zero['J_user'],places=7)
            self.assertAlmostEqual(zero['J_user'],actual['J_user'],places=7)
            self.assertEqual(zero['target'],actual['target'])
            self.assertAlmostEqual(zero['mean_error_m'],actual['mean_error_m'],places=7)


if __name__=='__main__':
    unittest.main()
