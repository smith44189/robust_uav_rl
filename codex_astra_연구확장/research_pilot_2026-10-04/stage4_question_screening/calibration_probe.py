"""Causal sparse-anchor baseline. A screening experiment, not a new algorithm."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import solve_discrete_are

DT = 0.05
STEPS = 400
SEEDS = list(range(26107000, 26107064))
MODELS = ("constant", "linear_drift", "constant_plus_white")
METHODS = ("no_query", "one_query", "two_query", "oracle")
SCHEDULES = {"no_query": (), "one_query": (80,), "two_query": (40, 80), "oracle": ()}
A = np.array([[1., DT], [0., 1.]])
B = np.array([[0.5 * DT ** 2], [DT]])
Q = np.diag([1., 0.2])
R = np.array([[0.1]])
P = solve_discrete_are(A, B, Q, R)
K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)[0]


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class AnchorIntegrator:
    """Only initial cheap position, observed velocity, and requested clean positions."""

    def __init__(self, initial_position):
        self.q = float(initial_position)
        self.previous_velocity = None
        self.offset = 0.
        self.velocity_bias = 0.
        self.anchors = []

    def update(self, t, observed_velocity, trusted_position=None):
        if self.previous_velocity is not None:
            self.q += 0.5 * DT * (self.previous_velocity + observed_velocity)
        self.previous_velocity = observed_velocity
        if trusted_position is not None:
            self.anchors.append((t, self.q - trusted_position))
            if len(self.anchors) == 1:
                self.offset = self.anchors[0][1]
            else:
                (t1, r1), (t2, r2) = self.anchors[-2:]
                self.velocity_bias = (r2 - r1) / (t2 - t1)
                self.offset = r1 - self.velocity_bias * t1
        return np.array([self.q - self.offset - self.velocity_bias * t,
                         observed_velocity - self.velocity_bias])


def make_scenarios():
    arrays = {name: [] for name in ("x0", "b0", "bv", "alpha", "position_sign", "w", "n")}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        arrays["x0"].append([rng.choice([-1., 1.]) * rng.uniform(1., 3.), rng.uniform(-0.3, 0.3)])
        arrays["b0"].append(rng.choice([-0.5, 0.5]))
        arrays["bv"].append(rng.choice([-0.02, 0.02]))
        arrays["alpha"].append(rng.choice([-0.002, 0.002]))
        arrays["position_sign"].append(rng.choice([-1., 1.]))
        arrays["w"].append(rng.normal(0., 0.1, STEPS))
        arrays["n"].append(rng.normal(0., 0.05, STEPS + 1))
    return {name: np.asarray(values) for name, values in arrays.items()}


def episode(scenarios, i, model, method):
    t = np.arange(STEPS + 1) * DT
    b0, bv = scenarios["b0"][i], scenarios["bv"][i]
    bias = np.full(STEPS + 1, bv)
    if model == "linear_drift":
        bias += scenarios["alpha"][i] * t
    noise = scenarios["n"][i] if model == "constant_plus_white" else np.zeros(STEPS + 1)
    position_bias = b0 + scenarios["position_sign"][i] * np.minimum(0.1 * t, 0.5)
    x = np.zeros((STEPS + 1, 2))
    y = np.zeros_like(x)
    estimate = np.zeros_like(x)
    control = np.zeros(STEPS)
    queries = np.zeros(STEPS + 1, dtype=bool)
    x[0] = scenarios["x0"][i]
    observer = AnchorIntegrator(x[0, 0] + b0)
    for k in range(STEPS + 1):
        y[k] = x[k] + np.array([position_bias[k], bias[k] + noise[k]])
        queries[k] = k in SCHEDULES[method]
        if method == "oracle":
            estimate[k] = x[k]
        else:
            trusted = float(x[k, 0]) if queries[k] else None
            estimate[k] = observer.update(t[k], y[k, 1], trusted)
        if k < STEPS:
            control[k] = np.clip(-K @ estimate[k], -2., 2.)
            acceleration = control[k] + scenarios["w"][i, k]
            x[k + 1] = A @ x[k] + B[:, 0] * acceleration
    error = estimate - x
    row = {
        "seed": SEEDS[i], "model": model, "method": method,
        "query_count": int(queries.sum()),
        "success": bool(np.all(np.abs(x[-60:]) <= 0.1)),
        "cost": float(DT * np.sum(x[:-1, 0] ** 2 + 0.2 * x[:-1, 1] ** 2 + 0.1 * control ** 2)),
        "position_rmse": float(np.sqrt(np.mean(error[:, 0] ** 2))),
        "post4_position_rmse": float(np.sqrt(np.mean(error[80:, 0] ** 2))),
        "post4_max_abs_position_error": float(np.max(np.abs(error[80:, 0]))),
        "post4_max_abs_velocity_error": float(np.max(np.abs(error[80:, 1]))),
        "final_abs_position_error": float(abs(error[-1, 0])),
        "final_abs_velocity_error": float(abs(error[-1, 1])),
        "final_abs_true_position": float(abs(x[-1, 0])),
        "large_departure": bool(np.any(np.abs(x[:, 0]) > 8.) or np.any(np.abs(x[:, 1]) > 5.)),
    }
    return row, {"x": x, "y": y, "estimate": estimate, "u": control, "queries": queries}


def make_figure(out, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"no_query": "No query", "one_query": "1 query (4 s)",
              "two_query": "2 queries (2, 4 s)", "oracle": "Oracle reference"}
    titles = {"constant": "Constant velocity bias", "linear_drift": "Linearly drifting velocity bias",
              "constant_plus_white": "Constant bias + white velocity noise"}
    colors = ["#7a7f87", "#d98a28", "#2777b9", "#32957b"]
    t = np.arange(STEPS + 1) * DT
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.1))
    for col, model in enumerate(MODELS):
        for method, color in zip(METHODS, colors):
            with np.load(out / "traces" / f"{model}__{method}.npz") as tr:
                err = np.abs(tr["estimate"][:, :, 0] - tr["x"][:, :, 0]).mean(axis=0)
            axes[0, col].plot(t, err, color=color, label=labels[method], lw=1.8)
        axes[0, col].axvline(2, color="k", alpha=.15, ls=":")
        axes[0, col].axvline(4, color="k", alpha=.25, ls=":")
        axes[0, col].set(title=titles[model], xlabel="Time (s)", ylim=(-.02, 1.05))
        axes[0, col].grid(alpha=.18)
        values = [summaries[f"{model}__{m}"]["success_rate"] * 100 for m in METHODS]
        bars = axes[1, col].bar(range(4), values, color=colors, width=.65)
        axes[1, col].set(xticks=range(4), xticklabels=["0", "1", "2", "Oracle"],
                         xlabel="Trusted position queries (oracle has full state)", ylim=(0, 112))
        for b, v in zip(bars, values):
            axes[1, col].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=9)
    axes[0, 0].set_ylabel("Mean absolute position estimation error (m)")
    axes[1, 0].set_ylabel("Final 3-second hold success (%)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Sparse exact position anchors: 64 paired environment seeds, fixed LQR, no learning", fontsize=13)
    fig.tight_layout(rect=(0, .055, 1, .96))
    fig.savefig(out / "calibration.png", dpi=180)
    fig.savefig(out / "calibration.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "calibration_run_01")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "traces").mkdir()
    start = time.perf_counter()
    protocol = {
        "purpose": "Screen whether sparse trusted positions create a nontrivial learning problem; no novelty claim",
        "dt": DT, "steps": STEPS, "seeds": SEEDS, "models": MODELS, "methods": METHODS,
        "query_steps": SCHEDULES, "query_latency_steps": 0, "query_noise": 0,
        "query_cost": "Hard cap 0/1/2 per episode; not added to control cost; oracle privileged reference",
        "information": "All non-oracle methods use cheap position only at k=0, velocity at k<=now, and their scheduled trusted positions; neither true bias nor model label enters observer",
        "timing": "State exists -> receive cheap sensors -> scheduled trusted position -> estimate -> control -> next state",
        "dynamics": "Exact 1D ZOH, interval acceleration process noise SD 0.1, |u|<=2",
        "lqr_K": K.tolist(), "initial_position_bias_abs": 0.5,
        "constant_velocity_bias_abs": 0.02, "linear_bias_slope_abs": 0.002,
        "white_velocity_noise_sd": 0.05,
        "position_attack": "Independent sign * min(0.1*t,0.5), in addition to persistent b0; all methods except oracle ignore it after initialization",
        "success": "All last 60 states t=17.05..20 satisfy |p|<=0.1 and |v|<=0.1",
        "primary_check": "two-query constant-bias errors for all t>=4 below 1e-10",
        "sensitivity_check": "linear drift errors equal .5*alpha*(t-2)*(t-4) and alpha*(t-3) for t>=4",
        "limitations": "Known linear model, exact instantaneous queries, fixed schedules, scripted errors; not adversarial query scheduling, RL, UAV benchmark, or information-matched algorithm superiority",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "source_sha256": sha(__file__),
    }
    # Written before generating any experimental trajectories.
    save_json(out / "protocol.json", protocol)
    scenarios = make_scenarios()
    np.savez_compressed(out / "scenarios.npz", **scenarios)
    rows, summaries = [], {}
    for model in MODELS:
        for method in METHODS:
            records, traces = [], []
            for i in range(len(SEEDS)):
                row, trace = episode(scenarios, i, model, method)
                rows.append(row)
                records.append(row)
                traces.append(trace)
            np.savez_compressed(out / "traces" / f"{model}__{method}.npz",
                                **{key: np.stack([tr[key] for tr in traces]) for key in traces[0]})
            summaries[f"{model}__{method}"] = {
                "n": len(records), "success_count": sum(r["success"] for r in records),
                "success_rate": float(np.mean([r["success"] for r in records])),
                **{key + "_mean": float(np.mean([r[key] for r in records])) for key in
                   ("cost", "position_rmse", "post4_position_rmse", "final_abs_position_error",
                    "final_abs_velocity_error", "final_abs_true_position")},
                "post4_max_abs_position_error": max(r["post4_max_abs_position_error"] for r in records),
                "post4_max_abs_velocity_error": max(r["post4_max_abs_velocity_error"] for r in records),
                "large_departure_count": sum(r["large_departure"] for r in records),
            }
    save_json(out / "episodes.json", rows)
    save_json(out / "summary.json", summaries)
    make_figure(out, summaries)
    save_json(out / "status.json", {"status": "completed", "episodes": len(rows),
                                   "elapsed_seconds": time.perf_counter() - start})
    save_json(out / "manifest.json", {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()})
    print(json.dumps({"output": str(out), "episodes": len(rows), "summary": summaries}, indent=2))


if __name__ == "__main__":
    main()
