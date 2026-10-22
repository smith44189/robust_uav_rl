"""Read-only research audit: no training runs or existing artifacts are changed."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scipy.stats import fisher_exact, beta
from robust_uav_rl.envs.jamming_drone_env import JammingDroneEnv
from robust_uav_rl.algos.rddpg_asym import RDDPGAsym
from robust_uav_rl.algos.td3_baseline import TD3
torch.set_num_threads(1)

result = {}
dt = 1 / 30
A = np.array([[1, dt, 0, 0], [0, 1, 0, 0],
              [0, 0, 1, dt], [0, 0, 0, 1]], dtype=float)
H = np.array([[1, 0, 1, 0.]])
O = np.concatenate([H @ np.linalg.matrix_power(A, k) for k in range(4)])
result["rhofree_horizontal_observability"] = {
    "rank": int(np.linalg.matrix_rank(O)), "state_dimension": 4,
    "unobservable_shift_position": (O @ np.array([1, 0, -1, 0])).tolist(),
    "unobservable_shift_velocity": (O @ np.array([0, 1, 0, -1])).tolist(),
    "z_measurement_noise_covariance": [[1., 1.], [1., 1.04]],
    "z_measurement_noise_correlation": float(1 / np.sqrt(1.04)),
}

env_stub = SimpleNamespace(_pull_rate=1., _ctrl_dt=dt,
                          _mu=np.zeros(3, dtype=np.float32), _mu_clip=False)
agent_stub = SimpleNamespace(_vel_mode=True, _dt_t=dt,
                            _adv_box_t=torch.tensor([20., 20., 20.]))
requested = np.ones(3, dtype=np.float32)
executed_mu = JammingDroneEnv._integrate_mu(env_stub, requested)
critic_arg = RDDPGAsym._critic_adv(agent_stub, torch.ones(1, 3), torch.zeros(1, 3))
result["rate_projection_mismatch"] = {
    "requested": requested.tolist(), "environment_next_mu": executed_mu.tolist(),
    "critic_action_and_next_mu": critic_arg[0].tolist(),
    "environment_rate_norm": float(np.linalg.norm(executed_mu / dt)),
    "critic_rate_norm": float(critic_arg[0, :3].norm()),
}

torch.manual_seed(1)
with contextlib.redirect_stdout(io.StringIO()):
    td = TD3(2, 1, hidden_dim=8, batch_size=4, buffer_size=8,
             twin_reduce="max", device="cpu")
for _ in range(4):
    td.store(np.ones(2), np.zeros(1), 3., np.ones(2), 0.)
td.train()
result["td3_max_q2_training"] = {
    "q1_has_gradient": any(p.grad is not None for p in td.critic.q1.parameters()),
    "q2_has_gradient": any(p.grad is not None for p in td.critic.q2.parameters()),
    "scope": "max branch only; Phase 6 used none",
}

raw = {}
for path in (ROOT / "robust_uav_rl").glob("w2_*.out"):
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("RESULT2 "):
            rec = json.loads(line[len("RESULT2 "):])
            raw[rec["name"]] = rec
groups = {}
for name in ("TD3", "RARL", "RDDPG", "DR"):
    rows = [r for k, r in raw.items() if k.startswith(name + "_s")]
    groups[name] = {"n": len(rows)}
    for metric, fn in [("clean", lambda r: r["clean"]),
                       ("worst_script", lambda r: r["top"][0]["cost"])]:
        vals = np.array([fn(r) for r in rows])
        groups[name][metric] = {"mean": float(vals.mean()),
                               "sem": float(vals.std(ddof=1) / np.sqrt(len(vals))),
                               "values": vals.tolist()}
result["phase6_recomputed_from_RESULT2"] = groups
br_raw = {}
for path in (ROOT / "robust_uav_rl").glob("bre_*.out"):
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "] RESULT {" in line:
            rec = json.loads(line.split("] RESULT ", 1)[1])
            br_raw[rec["name"]] = rec
result["phase6_br_recomputed"] = {}
for name in ("TD3", "RARL", "RDDPG", "DR"):
    vals = np.array([r["br_cost"] for k, r in br_raw.items() if k.startswith(name+"_s")])
    result["phase6_br_recomputed"][name] = {
        "n": len(vals), "mean": float(vals.mean()),
        "sem": float(vals.std(ddof=1)/np.sqrt(len(vals))), "values": vals.tolist()}
result["failure_rate_uncertainty"] = {
    "zero_of_five_two_sided_95pct_upper": float(beta.ppf(.975, 1, 5)),
    "fisher_two_sided_2of5_vs_0of5": float(fisher_exact([[2, 3], [0, 5]]).pvalue),
}
result["inventory"] = {
    "training_run_directories": len(list((ROOT / "robust_uav_rl/logs").glob("*/train_log.csv"))),
    "python_files": len(list((ROOT / "robust_uav_rl").rglob("*.py"))),
    "shell_scripts": len(list((ROOT / "robust_uav_rl").glob("*.sh"))),
    "reference_pdfs": len(list((ROOT / "references").rglob("*.pdf"))),
}
dest = Path(__file__).with_name("audit_checks.json")
dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
