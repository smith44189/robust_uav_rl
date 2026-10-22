"""Classical observers using only y=[observed position, observed velocity] and past u.

No observer accepts a true state, realized process noise, attack label, or attack sign.
Position-bias random-walk std and process_accel_std are both per step.
The initial observation is an uncertain anchor, not a known true initial state.
"""
from collections import deque
import numpy as np


DEFAULTS = {
    "dt": 0.05,
    "process_accel_std": 0.1,
    "position_noise_std": 0.02,
    "velocity_noise_std": 0.05,
    "initial_position_std": 0.1,
    "initial_velocity_std": 0.3,
    "position_bias_prior_std": 0.5,
    "velocity_bias_prior_std": 0.05,
    "position_bias_rw_std": 0.01,
}


def _settings(config):
    result = dict(DEFAULTS)
    result.update({key: float(config[key]) for key in DEFAULTS if key in config})
    if result["dt"] <= 0 or any(v < 0 for k, v in result.items() if k != "dt"):
        raise ValueError("dt must be positive and standard deviations nonnegative")
    return result


def _measurement(y):
    value = np.asarray(y, dtype=float).reshape(-1)
    if value.shape != (2,) or not np.all(np.isfinite(value)):
        raise ValueError("Observation must be a finite [position, velocity] array")
    return value.copy()


def _control(u):
    value = float(np.asarray(u).item())
    if not np.isfinite(value):
        raise ValueError("Control must be finite")
    return value


def dynamics(config):
    dt = _settings(config)["dt"]
    return np.array([[1., dt], [0., 1.]]), np.array([0.5 * dt * dt, dt])


def _measurement_covariance(c):
    # A numerical floor also makes exact-noise-free diagnostic configurations valid.
    return np.diag([max(c["position_noise_std"] ** 2, 1e-12),
                    max(c["velocity_noise_std"] ** 2, 1e-12)])


class BaseObserver:
    def estimate(self):
        return self._x[:2].copy()

    @property
    def state(self):
        return self.estimate()


class RawObserver(BaseObserver):
    def __init__(self, config, y0):
        self._x = _measurement(y0)

    def update(self, y, u_prev):
        _control(u_prev)
        self._x = _measurement(y)
        return self.estimate()


class IntegratorObserver(BaseObserver):
    def __init__(self, config, y0):
        self.c = _settings(config)
        self._x = _measurement(y0)

    def update(self, y, u_prev):
        _control(u_prev)
        observed = _measurement(y)
        self._x[0] += 0.5 * self.c["dt"] * (self._x[1] + observed[1])
        self._x[1] = observed[1]
        return self.estimate()


class KalmanObserver(BaseObserver):
    def __init__(self, config, y0, augmented_bias=False):
        self.c = _settings(config)
        observed = _measurement(y0)
        A, B = dynamics(self.c)
        R = _measurement_covariance(self.c)
        self.augmented_bias = augmented_bias
        if not augmented_bias:
            self.F, self.B = A, B
            self.H = np.array([[0., 1.]])
            self.R = R[1:, 1:]
            self.Q = np.outer(B, B) * self.c["process_accel_std"] ** 2
            self._x = observed.copy()
            self.P = np.diag([self.c["initial_position_std"] ** 2 + R[0, 0],
                              self.c["initial_velocity_std"] ** 2 + R[1, 1]])
        else:
            self.F = np.eye(4)
            self.F[:2, :2] = A
            self.B = np.r_[B, 0., 0.]
            self.H = np.array([[1., 0., 1., 0.], [0., 1., 0., 1.]])
            self.R = R
            self.Q = np.zeros((4, 4))
            self.Q[:2, :2] = np.outer(B, B) * self.c["process_accel_std"] ** 2
            self.Q[2, 2] = self.c["position_bias_rw_std"] ** 2
            self._x = np.r_[observed, 0., 0.]
            bp = self.c["position_bias_prior_std"] ** 2
            bv = self.c["velocity_bias_prior_std"] ** 2
            self.P = np.diag([self.c["initial_position_std"] ** 2 + bp + R[0, 0],
                              self.c["initial_velocity_std"] ** 2 + bv + R[1, 1], bp, bv])
            # Conditioning on y0 couples state error and unknown bias error.
            # Extra initial_position/velocity uncertainty remains deliberately broad.
            self.P[0, 2] = self.P[2, 0] = -bp
            self.P[1, 3] = self.P[3, 1] = -bv
        self.last_innovation = None

    def update(self, y, u_prev):
        observed = _measurement(y)
        self._x = self.F @ self._x + self.B * _control(u_prev)
        self.P = self.F @ self.P @ self.F.T + self.Q
        measured = observed if self.augmented_bias else observed[1:]
        innovation = measured - self.H @ self._x
        S = self.H @ self.P @ self.H.T + self.R
        gain = np.linalg.solve(S, self.H @ self.P).T
        self._x = self._x + gain @ innovation
        eye = np.eye(len(self._x)) - gain @ self.H
        self.P = eye @ self.P @ eye.T + gain @ self.R @ gain.T
        self.P = 0.5 * (self.P + self.P.T)
        self.last_innovation = innovation.copy()
        return self.estimate()


class WindowObserver(BaseObserver):
    """Finite-history linear Gaussian regression with a diffuse initial-state prior.

    Uses only the last window observations and the controls between them. Covariance
    includes model process noise. No bias state or trusted reset anchor is retained.
    The final-state correction accounts for correlation with accumulated process noise.
    """
    _GAIN_CACHE = {}

    def __init__(self, config, y0, window):
        self.c = _settings(config)
        self.A, self.B = dynamics(self.c)
        self.window = int(window)
        self._x = _measurement(y0)
        self.observations = deque([self._x.copy()], maxlen=self.window)
        self.controls = deque(maxlen=self.window - 1)
        self._gains = {n: self._make_gain(n) for n in range(1, self.window + 1)}

    def _make_gain(self, n):
        cache_key = (n, self.c["dt"], self.c["process_accel_std"],
                     self.c["position_noise_std"], self.c["velocity_noise_std"])
        if cache_key in self._GAIN_CACHE:
            return self._GAIN_CACHE[cache_key]
        powers = [np.linalg.matrix_power(self.A, i) for i in range(n)]
        design = np.vstack(powers)
        noise_map = np.zeros((2 * n, max(n - 1, 1)))
        for i in range(n):
            for j in range(i):
                noise_map[2 * i:2 * i + 2, j] = powers[i - j - 1] @ self.B
        process_cov = noise_map @ noise_map.T * self.c["process_accel_std"] ** 2
        total_cov = process_cov + np.kron(np.eye(n), _measurement_covariance(self.c))
        inv_design = np.linalg.solve(total_cov, design)
        initial_gain = np.linalg.solve(design.T @ inv_design, inv_design.T)
        final_cross_gain = np.linalg.solve(total_cov, process_cov[-2:, :].T).T
        gain = powers[-1] @ initial_gain + final_cross_gain @ (np.eye(2 * n) - design @ initial_gain)
        gain.setflags(write=False)
        self._GAIN_CACHE[cache_key] = gain
        return gain

    def update(self, y, u_prev):
        self.controls.append(_control(u_prev))
        self.observations.append(_measurement(y))
        forced, forced_rows = np.zeros(2), [np.zeros(2)]
        for control in self.controls:
            forced = self.A @ forced + self.B * control
            forced_rows.append(forced.copy())
        observations = np.asarray(self.observations)
        known_response = np.asarray(forced_rows)
        residual = (observations - known_response).reshape(-1)
        self._x = self._gains[len(observations)] @ residual + known_response[-1]
        return self.estimate()


def build_observer(name, config, y0):
    """Construct with y0; call update(y_t, u_(t-1)) for t>=1, or estimate()."""
    if name == "raw":
        return RawObserver(config, y0)
    if name == "integrator":
        return IntegratorObserver(config, y0)
    if name == "velocity_kf":
        return KalmanObserver(config, y0, augmented_bias=False)
    if name == "bias_kf":
        return KalmanObserver(config, y0, augmented_bias=True)
    if name in ("window4", "window20"):
        return WindowObserver(config, y0, int(name.removeprefix("window")))
    raise ValueError(f"Unknown observer: {name}")
