"""Known finite zero-sum games. Defender minimizes, attacker maximizes."""
from dataclasses import dataclass
from itertools import product
import numpy as np


@dataclass
class Game:
    name: str
    reward: np.ndarray
    transition: np.ndarray
    gamma: float
    rho: np.ndarray

    @property
    def states(self):
        return len(self.rho)

    def deterministic_attackers(self):
        actions = np.array(list(product(range(2), repeat=self.states)))
        return np.eye(2)[actions]


def make_game(spec):
    n = spec['states']
    if 'matrix' in spec:
        reward = np.array(spec['matrix'], dtype=float)[None]
        transition = np.ones((1, 2, 2, 1))
    else:
        rng = np.random.default_rng(spec['seed'])
        reward = rng.uniform(-1, 1, size=(n, 2, 2))
        transition = rng.dirichlet(np.ones(n), size=(n, 2, 2))
        transition = ((1-spec['sticky'])*transition
                      + spec['sticky']*np.eye(n)[:, None, None, :])
    return Game(spec['id'], reward, transition, spec['gamma'], np.full(n, 1/n))


def initialize(game, spec):
    if spec['id'] == 'uniform':
        return np.full((game.states, 2), .5), np.full((game.states, 2), .5)
    rng = np.random.default_rng(spec['seed'])
    p, q = rng.uniform(.15, .85, size=(2, game.states))
    return np.stack([p, 1-p], axis=1), np.stack([q, 1-q], axis=1)


def project_step(policy, gradient, signed_eta):
    p = np.clip(policy[:, 0] + .5*signed_eta*(gradient[:, 0]-gradient[:, 1]), 0, 1)
    return np.stack([p, 1-p], axis=1)


def joint_gradient(game, x, y):
    """One joint oracle call: forward and adjoint dense linear solves."""
    p = np.einsum('sa,sb,sabk->sk', x, y, game.transition)
    r = (1-game.gamma)*np.einsum('sa,sb,sab->s', x, y, game.reward)
    m = np.eye(game.states)-game.gamma*p
    v = np.linalg.solve(m, r)
    occupancy = np.linalg.solve(m.T, game.rho)
    q = (1-game.gamma)*game.reward+game.gamma*np.einsum('sabk,k->sab', game.transition, v)
    gx = occupancy[:, None]*np.einsum('sb,sab->sa', y, q)
    gy = occupancy[:, None]*np.einsum('sa,sab->sb', x, q)
    return float(game.rho@v), gx, gy


def exact_br(game, x):
    """Evaluation only. Fully observed finite discounted MDP has a pure stationary BR."""
    ys = game.deterministic_attackers()
    p = np.einsum('sa,nsb,sabk->nsk', x, ys, game.transition)
    r = (1-game.gamma)*np.einsum('sa,nsb,sab->ns', x, ys, game.reward)
    v = np.linalg.solve(np.eye(game.states)[None]-game.gamma*p, r[..., None])[..., 0]
    scores = v@game.rho
    index = int(np.argmax(scores))
    return float(scores[index]), ys[index].copy(), scores


def matrix_minimax(a):
    """Exact candidate enumeration for a two-row/two-column matrix."""
    candidates = [0., 1.]
    denominator = a[0, 0]-a[1, 0]-a[0, 1]+a[1, 1]
    if abs(denominator) > 1e-15:
        p = (a[1, 1]-a[1, 0])/denominator
        if 0 <= p <= 1:
            candidates.append(float(p))
    policies = np.array([[p, 1-p] for p in candidates])
    values = np.max(policies@a, axis=1)
    best = int(np.argmin(values))
    return float(values[best]), policies[best]


def shapley_reference(game, tolerance=1e-12):
    v = np.zeros(game.states)
    for iteration in range(10000):
        q = (1-game.gamma)*game.reward+game.gamma*np.einsum('sabk,k->sab', game.transition, v)
        solved = [matrix_minimax(a) for a in q]
        next_v = np.array([pair[0] for pair in solved])
        residual = float(np.max(np.abs(next_v-v)))
        if residual/(1-game.gamma) <= tolerance:
            return {'value': float(game.rho@v), 'state_value': v.tolist(),
                    'defender': [pair[1].tolist() for pair in solved],
                    'bellman_residual': residual, 'value_error_bound': residual/(1-game.gamma),
                    'iterations': iteration+1}
        v = next_v
    raise RuntimeError('Shapley contraction did not converge')
