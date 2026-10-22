"""Small held-out clean-flight diagnostic; not a final algorithm benchmark."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from robust_uav_rl.algos.networks import Actor
from robust_uav_rl.envs.jamming_drone_env import JammingDroneEnv
torch.set_num_threads(1)

def env_for(sensor=True, estimator="rhofree", noise=1.):
    kw = dict(sensor_noise_p=noise, sensor_noise_v=.05, imu_noise=.02,
              imu_bias_sd=.002, baro_noise=.2, spoof_velocity="random",
              estimator=estimator, kf_q_mudot=1e-4, q_nu_ddot=1e-4,
              estimator_box=False) if sensor else {}
    with contextlib.redirect_stdout(io.StringIO()):
        return JammingDroneEnv(target_pos=np.array([0., 0., 1.], dtype=np.float32),
            randomize_target=True, target_xy_range=6., target_z_range=(1., 3.),
            fail_radius=14., episode_len_sec=20., zeta=28000., eta=2.,
            eps_yaw_rate=.051, adv_action_mode="velocity", mu_clip=False, **kw)

def probe(run, ckpt, sensor=True, estimator="rhofree", n=4, noise=1.):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    weights = ck["user_actor"] if "user_actor" in ck else ck["actor"]
    dim = weights["net.0.weight"].shape[1]
    actor = Actor(dim, 4, 1., weights["net.0.weight"].shape[0])
    actor.load_state_dict(weights)
    actor.eval()
    env = env_for(sensor, estimator, noise)
    rows = []
    for ep in range(n):
        _, obs, _ = env.reset(seed=910000 + ep)
        alt, errs, costs, hats, rates = [], [], [], [], []
        term = False
        for step in range(610):
            inp = obs
            if dim == 52 and len(obs) == 68:
                inp = obs.reshape(4, 17)[:, :13].reshape(-1)
            with torch.no_grad():
                u = actor(torch.as_tensor(inp).reshape(1, -1)).numpy()[0]
            _, obs, _, term, trunc, info = env.step(u, np.zeros(3, np.float32))
            alt.append(info["pos"][2])
            errs.append(float(np.linalg.norm(info["pos_error"])))
            costs.append(env._last_c_user)
            hats.append(float(np.linalg.norm(env._mu_hat)))
            rates.append(float(abs(env._getDroneStateVector(0)[15])))
            if term or trunc:
                break
        rows.append(dict(seed=910000+ep, target=env.target_pos.tolist(),
                         steps=len(alt), terminated=term, cost=sum(costs),
                         mean_alt_ratio=float(np.mean(alt)/env.target_pos[2]),
                         max_alt=float(max(alt)), final_error=errs[-1],
                         mean_error=float(np.mean(errs)),
                         last_3sec_error=float(np.mean(errs[-90:])),
                         mean_mu_hat=float(np.mean(hats)),
                         mean_abs_yaw_rate=float(np.mean(rates))))
    env.close()
    out = dict(run=run, checkpoint=str(ckpt.relative_to(ROOT)), total_it=ck.get("total_it"),
               sensor=sensor, estimator=estimator, noise=noise, episodes=rows)
    print(json.dumps({"run":run, "noise":noise, "estimator":estimator,
                      "mean_alt_ratio":np.mean([r["mean_alt_ratio"] for r in rows]),
                      "crash":np.mean([r["terminated"] for r in rows]),
                      "cost":np.mean([r["cost"] for r in rows]),
                      "final_error":np.mean([r["final_error"] for r in rows])}), flush=True)
    return out

results=[]
for arm in ("dru", "rddpg", "td3"):
    for s in range(1,6):
        run=f"boxfree_{arm}_s{s}"
        f="td3_final.pt" if arm=="td3" else "rddpg_asym_final.pt"
        results.append(probe(run, ROOT/"robust_uav_rl/logs"/run/"checkpoints"/f))
for run, ck in [("wsv_dru_s1", "rddpg_asym_s50k.pt"),
                ("wsv_dru_s2", "rddpg_asym_s200k.pt"),
                ("wsv_td3_s1", "td3_s250k.pt"),
                ("wsv_td3_s2", "td3_final.pt")]:
    results.append(probe(run, ROOT/"robust_uav_rl/logs"/run/"checkpoints"/ck))
for sensor, noise in [(False, 0.),(True, 1.),(True, .1)]:
    run="long5_druni_s4"
    results.append(probe(run, ROOT/"robust_uav_rl/logs"/run/"checkpoints/selected.pt",
                         sensor=sensor, noise=noise, n=8))
Path(__file__).with_name("clean_probe.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
