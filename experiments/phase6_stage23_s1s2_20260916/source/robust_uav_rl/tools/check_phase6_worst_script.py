"""Check the new search against the historical rollout and mission evaluator."""
import contextlib
import io
import json
from pathlib import Path
import time
import unittest

import numpy as np
import torch

from robust_uav_rl.envs import JammingDroneEnv, SlowDriftSpoofer
from robust_uav_rl.eval.mission_phase6 import BASE_ENV, evaluate_checkpoint, load_actor
from robust_uav_rl.eval.worst_script_phase6 import candidates, rollout

ROOT = Path(__file__).resolve().parents[2]
torch.set_num_threads(1)


class SearchChecks(unittest.TestCase):
    def test_grid(self):
        grid = candidates()
        self.assertEqual(len(grid), 108)
        self.assertEqual(len({c['id'] for c in grid}), 108)
        self.assertEqual({c['rate'] for c in grid}, {.05,.105,.15,.2,.3,1.})
        for c in grid:
            self.assertAlmostEqual(float(np.linalg.norm(c['direction'])), 1.)

    def test_rollout_matches_existing_evaluators(self):
        # One historical policy and one failed current policy exercise both
        # time-limit completion and early termination. No model selection here.
        paths = [ROOT/'robust_uav_rl/logs/long5_druni_s1/checkpoints/selected.pt',
                 ROOT/'experiments/phase6_fourarm_full_s2_20260911/runs/rddpg30_s2/checkpoints/rddpg_asym_final.pt']
        timings = []
        for path in paths:
            actor, _ = load_actor(path)
            with contextlib.redirect_stdout(io.StringIO()):
                env = JammingDroneEnv(target_pos=np.array([0.,0.,1.],np.float32), **BASE_ENV)
            try:
                seeds = [1720000,1720001]
                clean = rollout(env, actor, None, seeds)
                reference = evaluate_checkpoint(str(path), ['clean'], seeds)
                for a,b in zip(clean['episodes'], reference['episodes']):
                    for key in ('J_user','J_game','mission_success','duration_s','terminated','took_off','final_error_m'):
                        self.assertAlmostEqual(a[key], b[key], places=7, msg=key)
                for candidate in [candidates()[0], candidates()[-1]]:
                    start = time.time()
                    result = rollout(env, actor, candidate, seeds)
                    timings.append((time.time()-start)/len(seeds))
                    # Historical worst_v2.py loop, retaining its independent
                    # accumulation of costs and per-step track costs.
                    for row, seed in zip(result['episodes'],seeds):
                        _, obs, _ = env.reset(seed=seed)
                        sp = SlowDriftSpoofer(mu_max_xy=1.,mu_max_z=.3,
                             drift_rate=candidate['rate'],ctrl_freq=int(env.CTRL_FREQ),
                             direction=np.array(candidate['direction']))
                        sp.reset()
                        c = t = 0.
                        n = 0
                        while True:
                            with torch.no_grad():
                                action = actor(torch.as_tensor(obs).unsqueeze(0)).numpy()[0]
                            _,obs,_,term,trunc,_ = env.step(action,env.mu_dot_from_target(sp.step()))
                            c += env._last_c_user
                            t += env._last_c_track
                            n += 1
                            if term or trunc:
                                break
                        self.assertAlmostEqual(c,row['J_user'],places=7)
                        self.assertAlmostEqual(t/n,row['track_per_step'],places=7)
                        self.assertEqual(n,row['steps'])
                        self.assertEqual(bool(term),row['terminated'])
            finally:
                env.close()
        print(json.dumps(dict(rollout_seconds_per_episode=timings)),flush=True)


if __name__ == '__main__':
    unittest.main()
