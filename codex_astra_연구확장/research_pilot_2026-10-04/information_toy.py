"""Exact discrete observer sanity check; this is not a novel RL algorithm.

Run with the uav Python environment. Truth is used by the scorer only; the
observer receives o_position[0] and the velocity observations up to time t-1.
The dynamics deliberately use a left-endpoint discrete update, unlike the
substepped PyBullet simulator. Output paths must not already exist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np


def run() -> dict:
    dt, horizon, n_seeds = 1.0 / 30.0, 20.0, 200
    n_steps = round(horizon / dt)
    t = np.arange(n_steps + 1) * dt
    velocity = 0.3 * np.sin(0.7 * t[:-1]) + 0.1 * np.cos(0.13 * t[:-1])
    true_position = np.r_[0.0, np.cumsum(dt * velocity)]
    scenarios = [
        ("clean_anchor_clean_velocity", 0.0, 0.0, 0.0),
        ("unknown_initial_bias_0p5m", 0.5, 0.0, 0.0),
        ("velocity_bias_0p02mps", 0.0, 0.02, 0.0),
        ("velocity_white_noise_0p05mps", 0.0, 0.0, 0.05),
    ]
    results = []
    for name, initial_bias, velocity_bias, velocity_sigma in scenarios:
        position_bias = initial_bias + 0.4 * np.sin(0.25 * t)
        observed_position = true_position + position_bias
        errors = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            observed_velocity = velocity + velocity_bias + rng.normal(
                0.0, velocity_sigma, n_steps
            )
            estimate = observed_position[0] + np.r_[0.0, np.cumsum(dt * observed_velocity)]
            errors.append(estimate - true_position)
        errors = np.asarray(errors)
        expected_terminal_rmse = np.sqrt(
            (initial_bias + horizon * velocity_bias) ** 2
            + n_steps * (dt * velocity_sigma) ** 2
        )
        results.append({
            "scenario": name,
            "initial_position_bias_m": initial_bias,
            "velocity_bias_mps": velocity_bias,
            "velocity_noise_sd_mps": velocity_sigma,
            "terminal_rmse_m": float(np.sqrt(np.mean(errors[:, -1] ** 2))),
            "expected_terminal_rmse_m": float(expected_terminal_rmse),
            "all_times_rmse_m": float(np.sqrt(np.mean(errors ** 2))),
            "raw_position_all_times_rmse_m": float(np.sqrt(np.mean(position_bias ** 2))),
            "max_abs_observer_error_m": float(np.max(np.abs(errors))),
        })

    # A known indistinguishability construction, NOT a new lower-bound theorem:
    # x+ = c+a, x- = c-a; biases -a,+a; both observe c and the same velocity.
    # Common actions cannot eliminate their 2a separation. With target zero,
    # max((c+a)^2,(c-a)^2) >= a^2 for every possible common centre c.
    a = 0.5
    centres = np.linspace(-3.0, 3.0, 601)
    plus, minus = centres + a, centres - a
    obs_plus, obs_minus = plus - a, minus + a
    ambiguity = {
        "initial_state_known": False,
        "bias_magnitude_m": a,
        "max_observation_difference_m": float(np.max(np.abs(obs_plus - obs_minus))),
        "worst_squared_position_loss_lower_bound_m2": a * a,
        "minimum_over_scanned_centres_m2": float(np.min(np.maximum(plus ** 2, minus ** 2))),
        "scope": "Known two-world sanity example under unknown initial position; not the clean-reset UAV setting.",
    }
    checks = {
        "exact_clean_observer": results[0]["max_abs_observer_error_m"] < 1e-12,
        "initial_bias_persists": abs(results[1]["terminal_rmse_m"] - 0.5) < 1e-12,
        "velocity_bias_accumulates": abs(results[2]["terminal_rmse_m"] - 0.4) < 1e-12,
        "indistinguishable_worlds": ambiguity["max_observation_difference_m"] < 1e-12,
        "ambiguity_bound_attained": abs(ambiguity["minimum_over_scanned_centres_m2"] - a*a) < 1e-12,
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    return {
        "status": "completed",
        "scope": "Exact discrete information diagnostic, no policy training and no research novelty claim.",
        "config": {"dt_s": dt, "horizon_s": horizon, "noise_seeds": list(range(n_seeds)),
                   "dynamics": "x[t+1] = x[t] + dt*v[t]",
                   "observer": "xhat[t+1] = xhat[t] + dt*v_observed[t]; xhat[0]=o_position[0]"},
        "results": results,
        "indistinguishability": ambiguity,
        "checks": checks,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"output": str(args.output), "checks": data["checks"],
                      "terminal_rmse_m": {r["scenario"]: r["terminal_rmse_m"] for r in data["results"]}}, indent=2))
