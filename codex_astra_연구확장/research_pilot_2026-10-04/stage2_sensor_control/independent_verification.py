"""Read-only audit of run_01; reconstructs metrics, dynamics and sign subgroups.

Does not import the benchmark runner or generate new control evaluations.
Writes only independent_verification.json beside this verification script.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib
import json
import numpy as np
from observers import build_observer

BASE = Path(__file__).resolve().parent
RUN = BASE / "run_01"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_independently(seed, cfg):
    rng = np.random.default_rng(seed)
    n = int(round(cfg["model"]["horizon_s"] / cfg["model"]["dt"]))
    x0 = np.array([rng.choice([-1., 1.]) * rng.uniform(1., 3.), rng.uniform(-.3, .3)])
    bp, bv, attack = (float(rng.choice([-1., 1.])) for _ in range(3))
    w = rng.normal(0., cfg["model"]["process_accel_std"], n)
    nv = rng.normal(size=n + 1)
    return dict(x0=x0, bp=bp, bv=bv, attack=attack, w=w, nv=nv)


def main():
    cfg = json.loads((RUN / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((RUN / "episodes.json").read_text(encoding="utf-8"))
    summary = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    dt = cfg["model"]["dt"]
    n = int(round(cfg["model"]["horizon_s"] / dt))
    samples = {seed: sample_independently(seed, cfg) for seed in cfg["confirmation_seeds"]}
    by_key = {(r["case"], r["method"], r["seed"]): r for r in rows}
    assert len(by_key) == len(rows) == len(cfg["cases"]) * len(cfg["methods"]) * len(samples)
    hash_mismatches = []
    for name, expected in manifest["source_sha256"].items():
        if sha(BASE / name) != expected:
            hash_mismatches.append("source:" + name)
    for name, expected in manifest["output_sha256"].items():
        if sha(RUN / name) != expected:
            hash_mismatches.append("output:" + name)
    assert not hash_mismatches, hash_mismatches
    for row in rows:
        assert np.array_equal(np.asarray(row["initial_state"]), samples[row["seed"]]["x0"])

    maxima = {name: 0. for name in ("position_dynamics", "velocity_dynamics", "observation",
                                   "control", "observer_replay", "metric", "group_mean",
                                   "process_sample", "trapezoid_truth", "integrator_bias_formula")}
    metric_mismatches, traces_checked = [], 0
    trace_seed = cfg["confirmation_seeds"][0]
    sample = samples[trace_seed]
    K = np.asarray(cfg["controller"]["K"])
    final_count = int(round(3. / dt))
    for case in cfg["cases"]:
        for method in cfg["methods"]:
            path = RUN / "traces" / f"{case['id']}__{method}.npz"
            with np.load(path) as data:
                state, estimate = data["state"], data["estimate"]
                y, u, w = data["observation"], data["action"], data["process_noise"]
                assert state.shape == estimate.shape == y.shape == (n + 1, 2)
                assert u.shape == w.shape == (n,)
                assert np.all(np.isfinite(state)) and np.all(np.isfinite(estimate))
                accel = u + w
                ep = state[1:, 0] - (state[:-1, 0] + dt * state[:-1, 1] + .5 * dt ** 2 * accel)
                ev = state[1:, 1] - (state[:-1, 1] + dt * accel)
                maxima["position_dynamics"] = max(maxima["position_dynamics"], float(np.max(np.abs(ep))))
                maxima["velocity_dynamics"] = max(maxima["velocity_dynamics"], float(np.max(np.abs(ev))))
                maxima["observation"] = max(maxima["observation"], float(np.max(np.abs(y - state - data["corruption"]))))
                predicted_u = np.clip(-(estimate[:-1] @ K), -cfg["model"]["action_limit_mps2"], cfg["model"]["action_limit_mps2"])
                maxima["control"] = max(maxima["control"], float(np.max(np.abs(u - predicted_u))))
                maxima["process_sample"] = max(maxima["process_sample"], float(np.max(np.abs(w - sample["w"]))))
                integrated_truth = state[0, 0] + np.cumsum(.5 * dt * (state[:-1, 1] + state[1:, 1]))
                maxima["trapezoid_truth"] = max(maxima["trapezoid_truth"], float(np.max(np.abs(state[1:, 0] - integrated_truth))))
                if method == "oracle":
                    replay = state.copy()
                else:
                    observer = build_observer(method, cfg["observer_config"], y[0])
                    replay = np.vstack([observer.estimate()] + [observer.update(y[i + 1], u[i]) for i in range(n)])
                maxima["observer_replay"] = max(maxima["observer_replay"], float(np.max(np.abs(replay - estimate))))
                if method == "integrator" and case["velocity"] != "white_noise":
                    b0 = sample["bp"] * cfg["sensor"]["initial_position_bias_m"] if case["anchor"] == "biased" else 0.
                    bv = sample["bv"] * cfg["sensor"]["velocity_bias_mps"] if case["velocity"] == "biased" else 0.
                    expected_error = b0 + bv * dt * np.arange(n + 1)
                    maxima["integrator_bias_formula"] = max(maxima["integrator_bias_formula"], float(np.max(np.abs(estimate[:, 0] - state[:, 0] - expected_error))))
                final = state[-final_count:]
                errors = estimate - state
                recomputed = {
                    "cost": dt * np.sum(state[:-1, 0] ** 2 + .2 * state[:-1, 1] ** 2 + .1 * u ** 2),
                    "success": bool(np.all(np.abs(final[:, 0]) <= .1) and np.all(np.abs(final[:, 1]) <= .1)),
                    "failure": bool(np.any(np.abs(state[:, 0]) > 8.) or np.any(np.abs(state[:, 1]) > 5.)),
                    "position_estimation_rmse_m": np.sqrt(np.mean(errors[:, 0] ** 2)),
                    "velocity_estimation_rmse_mps": np.sqrt(np.mean(errors[:, 1] ** 2)),
                    "final_position_abs_m": abs(state[-1, 0]),
                    "final_position_signed_m": state[-1, 0],
                    "last3_position_rmse_m": np.sqrt(np.mean(final[:, 0] ** 2)),
                    "last3_velocity_rmse_mps": np.sqrt(np.mean(final[:, 1] ** 2)),
                    "action_saturation_fraction": np.mean(np.abs(u) >= cfg["model"]["action_limit_mps2"] - 1e-12),
                }
                row = by_key[(case["id"], method, trace_seed)]
                for metric, value in recomputed.items():
                    difference = abs(float(row[metric]) - float(value))
                    maxima["metric"] = max(maxima["metric"], difference)
                    if difference > 1e-10:
                        metric_mismatches.append([case["id"], method, metric, difference])
                traces_checked += 1

    for group in summary["groups"]:
        selected = [r for r in rows if r["case"] == group["case"] and r["method"] == group["method"]]
        assert len(selected) == group["episodes"] == len(samples)
        assert set(r["seed"] for r in selected) == set(samples)
        for key in ("cost", "success", "failure", "position_estimation_rmse_m", "velocity_estimation_rmse_mps",
                    "final_position_abs_m", "last3_position_rmse_m", "last3_velocity_rmse_mps", "action_saturation_fraction"):
            difference = abs(float(np.mean([r[key] for r in selected])) - group[key])
            maxima["group_mean"] = max(maxima["group_mean"], difference)

    cancellation_groups = []
    for velocity in ("clean", "biased", "white_noise"):
        case_id = f"biased__{velocity}__ramp"
        for method in cfg["methods"]:
            selected = [r for r in rows if r["case"] == case_id and r["method"] == method]
            entry = {"case": case_id, "method": method}
            for label, product in (("opposite_signs_cancel", -1.), ("same_signs_add", 1.)):
                subset = [r for r in selected if samples[r["seed"]]["bp"] * samples[r["seed"]]["attack"] == product]
                entry[label] = dict(episodes=len(subset), successes=sum(r["success"] for r in subset),
                                    success_rate=float(np.mean([r["success"] for r in subset])),
                                    mean_final_position_abs_m=float(np.mean([r["final_position_abs_m"] for r in subset])),
                                    mean_cost=float(np.mean([r["cost"] for r in subset])))
            cancellation_groups.append(entry)

    result = dict(passed=not metric_mismatches and max(maxima.values()) < 1e-9,
                  checked_rows=len(rows), checked_traces=traces_checked, checked_group_means=len(summary["groups"]),
                  fixed_horizon_steps=n, final_hold_samples=final_count,
                  final_hold_sample_times_s=[cfg["model"]["horizon_s"] - 3. + dt, cfg["model"]["horizon_s"]],
                  maximum_absolute_errors=maxima, metric_mismatches=metric_mismatches,
                  original_source_and_output_hash_mismatches=hash_mismatches,
                  cancellation_subgroups=cancellation_groups,
                  interpretation=["53.125% equals 34 of 64 independent sign draws; compare cancellation and same-sign subgroups.",
                                  "Opposite initial and ramp biases sum to zero from t=5s onward; this changes actual corruption severity.",
                                  "This descriptive subgroup audit was specified after seeing aggregate outcomes; it is not a new confirmatory test.",
                                  "Saved traces cover the first confirmation seed for all 168 cells; row/group audit covers all 10752 episodes.",
                                  "Observer replay checks saved execution consistency using frozen observer implementation, not an independent algorithm implementation."],
                  verifier_sha256=sha(__file__), run_manifest_sha256=sha(RUN / "manifest.json"))
    (BASE / "independent_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("cancellation_subgroups", "interpretation")}, indent=2))
    print(json.dumps([x for x in cancellation_groups if x["method"] in ("raw", "bias_kf")], indent=2))
    assert result["passed"], maxima


if __name__ == "__main__":
    main()
