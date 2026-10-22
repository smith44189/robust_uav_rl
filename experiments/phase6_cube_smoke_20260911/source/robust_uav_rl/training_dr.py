"""Episode-indexed attack DR shared by the adversarial and TD3 trainers."""
import numpy as np
from robust_uav_rl.envs import CornerSpoofer, SlowDriftSpoofer


def episode_spoofer(env, seed, episode, probability, uniform):
    if not 0.0 <= probability <= 1.0:
        raise ValueError("DR probability must be in [0, 1]")
    # Independent of replay sampling, exploration, and episode duration.
    rng = np.random.RandomState(np.random.SeedSequence(
        [int(seed), int(episode), 6009]).generate_state(1)[0])
    if rng.rand() >= probability:
        return None
    common = dict(mu_max_xy=env._mu_max_xy, mu_max_z=env._mu_max_z, rng=rng)
    if uniform:
        return SlowDriftSpoofer(drift_rate=env._pull_rate,
                               ctrl_freq=int(env.CTRL_FREQ), **common)
    return CornerSpoofer(**common)
