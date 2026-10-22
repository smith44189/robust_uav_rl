"""Small numerical checks; prints JSON, writes only explicitly requested output."""
import argparse
import json
from pathlib import Path
import numpy as np
from observers import build_observer, dynamics


def run_checks():
    names = ("raw", "integrator", "velocity_kf", "bias_kf", "window4", "window20")
    config = {"dt": .05, "process_accel_std": .1,
              "position_noise_std": .02, "velocity_noise_std": .02}
    A, B = dynamics(config)
    x = np.array([2., -.7])
    observers = {name: build_observer(name, config, x) for name in names}
    errors = {name: 0. for name in names}
    # Exact ZOH, nonzero unknown v0, varying known control, no realized process noise.
    for t in range(60):
        u = float(np.sin(t / 7))
        x = A @ x + B * u
        for name, observer in observers.items():
            got = observer.update(x, u)
            errors[name] = max(errors[name], float(np.max(np.abs(got - x))))
            got[:] = 999.  # Returned arrays must not mutate internal state.
            assert np.max(np.abs(observer.estimate())) < 999.
    assert max(errors.values()) < 1e-8, errors

    # Future position measurements cannot change integrator / velocity-only KF.
    max_discarded_position_delta = 0.
    rng = np.random.default_rng(104)
    for name in ("integrator", "velocity_kf"):
        first = build_observer(name, config, [3., -.4])
        second = build_observer(name, config, [3., -.4])
        for _ in range(80):
            y, u = rng.normal(size=2), float(rng.normal())
            alternate = y + [rng.normal(0., 100.), 0.]
            delta = np.max(np.abs(first.update(y, u) - second.update(alternate, u)))
            max_discarded_position_delta = max(max_discarded_position_delta, float(delta))
    assert max_discarded_position_delta == 0.

    # A bounded history estimator must forget both initial observation and old controls.
    window_memory_error = {}
    for name, window in (("window4", 4), ("window20", 20)):
        first = build_observer(name, config, [99., 9.])
        second = build_observer(name, config, [-99., -9.])
        first.update([7., 1.], 30.)
        second.update([-7., -1.], -30.)
        for t in range(window):
            y = np.array([t * .1, .3])
            first.update(y, .2)
            second.update(y, .2)
        delta = float(np.max(np.abs(first.estimate() - second.estimate())))
        assert delta == 0.
        window_memory_error[name] = delta

    # Covariance remains symmetric / PSD with long noisy observations and Joseph update.
    covariance_min_eigenvalue = {}
    for name in ("velocity_kf", "bias_kf"):
        observer = build_observer(name, config, [1., .8])
        minimum = float("inf")
        for _ in range(300):
            observer.update(rng.normal(size=2), rng.normal())
            assert np.allclose(observer.P, observer.P.T, atol=1e-12)
            minimum = min(minimum, float(np.linalg.eigvalsh(observer.P).min()))
        assert minimum >= -1e-12
        covariance_min_eigenvalue[name] = minimum

    # Constant observed velocity bias gives exactly linear drift in the integrator.
    observer = build_observer("integrator", config, [0., .07])
    for _ in range(200):
        observer.update([999., .07], 0.)
    bias_drift_error = abs(observer.estimate()[0] - .07 * 200 * .05)
    assert bias_drift_error < 1e-12
    return dict(passed=True, exact_zoh_noiseless_max_error=errors,
                discarded_position_max_output_delta=max_discarded_position_delta,
                fixed_window_forgetting_error=window_memory_error,
                covariance_min_eigenvalues=covariance_min_eigenvalue,
                constant_velocity_bias_drift_error=bias_drift_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_checks()
    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
