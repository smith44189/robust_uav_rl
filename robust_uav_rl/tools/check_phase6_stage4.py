"""Check protocol compatibility, energy identity, and holdout separation."""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.mission_phase6 import BASE_ENV, load_actor
from robust_uav_rl.eval.settling_phase6 import rollout_chunk
from robust_uav_rl.eval.worst_script_phase6 import rollout


def check(output):
    torch.set_num_threads(1)
    plan = json.loads((output / "plan.json").read_text(encoding="utf8"))
    assert not (set(plan["attack_validation_seeds"]) & set(plan["attack_test_seeds"]))
    p = plan["policies"][0]
    direction = np.array([-1., 1., .3]); direction /= np.linalg.norm(direction)
    seeds = plan["attack_test_seeds"][:2]
    attack = dict(kind="velocity", direction=direction.tolist(), rate=1.)
    current = rollout_chunk(p["checkpoint"], seeds, dict(BASE_ENV), attack)
    actor, _ = load_actor(p["checkpoint"])
    with contextlib.redirect_stdout(io.StringIO()):
        env = JammingDroneEnv(target_pos=np.array([0., 0., 1.], np.float32), **BASE_ENV)
    try:
        historical = rollout(env, actor, dict(direction=direction.tolist(), rate=1.), seeds)
    finally:
        env.close()
    diff = max(abs(a["J_user"] - b["J_user"]) for a, b in
               zip(current["episodes"], historical["episodes"]))
    assert diff < .1, diff
    no_penalty = rollout_chunk(p["checkpoint"], seeds, dict(BASE_ENV, eta=0.), attack)
    assert all(abs(a["J_user"] - b["J_user"]) < 1e-6 for a, b in
               zip(current["episodes"], no_penalty["episodes"]))
    max_error, count = 0., 0
    for f in output.glob("*/chunks/*.json"):
        r = json.loads(f.read_text(encoding="utf8"))
        box = np.array([r["environment"]["mu_max_xy"], r["environment"]["mu_max_xy"],
                        r["environment"]["mu_max_z"]])
        cap = np.linalg.norm(box) * r["attack"].get("amplitude_fraction", 1.)
        assert len({e["seed"] for e in r["episodes"]}) == len(r["seeds"])
        for e in r["episodes"]:
            count += 1
            assert e["mean_mu_m"] <= cap + 1e-4
            error = abs(e["J_user"] - e["J_game"] -
                        r["environment"]["eta"] ** 2 * e["sum_mu2"])
            max_error = max(max_error, error)
            assert error < .02
    report = dict(historical_baseline_max_J_difference=diff, checked_episodes=count,
                  max_game_energy_identity_error=max_error,
                  eta_does_not_change_frozen_rollout=True, validation_test_disjoint=True,
                  amplitude_caps_respected=True)
    (output / "protocol_check.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    check(Path(p.parse_args().output))
