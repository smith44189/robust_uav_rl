"""Independent path/complex-step/scalar-RNG audit of the on-policy sampler."""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from directional_next.model import build_pools
from directional_next.stage3_update.update_sampling import (
    OnPolicyTrajectoryStreams, known_bounds, policy_probability, sample_direction_proposal,
)

CHECKS = 0
MAX_ERROR = 0.0
OUT = HERE / "update_sampling_verification.json"


def check(condition, message):
    global CHECKS
    CHECKS += 1
    if not bool(condition):
        raise AssertionError(message)


def close(a, b, message, tolerance=2e-12):
    global MAX_ERROR
    a, b = np.asarray(a), np.asarray(b)
    check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), message + " shape/finiteness")
    error = float(np.max(np.abs(a - b))) if a.size else 0.0
    MAX_ERROR = max(MAX_ERROR, error)
    check(error <= tolerance, message + f" error {error}")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matrix_value(task, theta):
    """An independent complex-valued transition-matrix expectation."""
    probability = 1 / (1 + np.exp(-theta))
    good = np.asarray(task.base) + probability * np.asarray(task.delta)
    transition = np.column_stack((1 - good, good))
    distribution = np.array([1, 0], dtype=complex if np.iscomplexobj(theta) else float)
    expected_state_sum = 0
    for _ in range(3):
        distribution = distribution @ transition
        expected_state_sum += distribution[1]
    return task.offset + .075 * expected_state_sum


def path_reference(task, theta, direction):
    p = 1 / (1 + np.exp(-theta))
    probability, returns, gradients = [], [], []
    for action_bits in itertools.product((0, 1), repeat=3):
        for state_bits in itertools.product((0, 1), repeat=3):
            path_probability, state, state_sum = 1.0, 0, 0
            for action, nxt in zip(action_bits, state_bits):
                transition = task.base[state] + task.delta[state] * action
                path_probability *= (p if action else 1 - p) * (transition if nxt else 1 - transition)
                state = nxt
                state_sum += nxt
            ret = task.offset + .075 * state_sum
            score = sum(action - p for action in action_bits)
            probability.append(path_probability)
            returns.append(ret)
            gradients.append((ret - task.offset - .15) * direction * score)
    probability, returns, gradients = map(np.asarray, (probability, returns, gradients))
    return probability, returns, gradients


def scalar_rollouts(task, theta, direction, seed, task_index, namespace, n):
    """Scalar loop over sampled trajectories, with direct R/baseline/score math.

    This deliberately does not use the tested sampler's sufficient statistics,
    batching logic, transition vectorization or score algebra.
    """
    p = 1 / (1 + np.exp(-theta))
    rng = np.random.default_rng(np.random.SeedSequence([seed, task_index, namespace]))
    draws = rng.random((n, 3, 2))
    returns, gradients = [], []
    for episode in draws:
        state, reward_state_sum, score = 0, 0, 0.0
        for action_coin, transition_coin in episode:
            action = int(action_coin < p)
            pg = task.base[state] + task.delta[state] * action
            state = int(transition_coin < pg)
            reward_state_sum += state
            score += action - p
        ret = task.offset + .075 * reward_state_sum
        returns.append(ret)
        gradients.append((ret - task.offset - .15) * direction * score)
    return np.asarray(returns), np.asarray(gradients)


def main():
    if OUT.exists():
        raise FileExistsError("Refusing to overwrite an existing sampler verification")
    started = time.perf_counter()
    inputs = [HERE / "update_sampling.py", HERE.parent / "model.py", HERE.parent / "reference.py",
              HERE.parent.parent / "nested_risk/directional_mdp/run_mdp.py",
              HERE.parent.parent / "nested_risk/directional_mdp/protocol.json"]
    before = {str(path): sha(path) for path in inputs}
    source = (HERE / "update_sampling.py").read_text(encoding="utf-8")
    parsed = ast.parse(source)
    imports = [node.module for node in ast.walk(parsed) if isinstance(node, ast.ImportFrom)]
    imports += [alias.name for node in ast.walk(parsed) if isinstance(node, ast.Import) for alias in node.names]
    check(all(not any(forbidden in name for forbidden in ("reference", "evaluation", "scipy")) for name in imports if name), "sampler has no exact-reference or evaluation imports")
    pools = build_pools(("positive_boundary", "conflicting_boundary"), (.03, .01, .003))
    exact_cases, scalar_episodes, namespace_checks = 0, 0, 0
    references = []
    for name, pool in pools.items():
        for theta in (-1.0, 0.0, 1.0):
            p = 1 / (1 + np.exp(-theta))
            close(policy_probability(theta), p, "stable sigmoid")
            for direction in (-1.0, 1.0):
                lower, upper, gl, gu = known_bounds(pool, theta, direction)
                for i, task in enumerate(pool.tasks):
                    probabilities, returns, gradients = path_reference(task, theta, direction)
                    close(probabilities.sum(), 1.0, "all 64 paths have total mass one")
                    close(probabilities @ returns, matrix_value(task, theta), "path vs matrix expected return")
                    derivative = float(np.imag(matrix_value(task, theta + 1e-20j)) / 1e-20)
                    close(probabilities @ gradients, direction * derivative, "unbiased likelihood-ratio directional gradient")
                    check(np.all(returns >= lower[i] - 1e-15) and np.all(returns <= upper[i] + 1e-15), "all path returns in public support")
                    check(np.all(gradients >= gl[i] - 1e-15) and np.all(gradients <= gu[i] + 1e-15), "all path scores in public support")
                    expected_bound = .15 * 3 * max(p, 1 - p) * abs(direction)
                    check(gu[i] >= expected_bound - 1e-15 and gl[i] == -gu[i], "conservative direction/policy-dependent score support")
                    exact_cases += 1
                    references.append({"case": name, "task": i, "theta": theta, "direction": direction,
                                       "mean": float(probabilities @ returns), "directional_gradient": float(probabilities @ gradients),
                                       "gradient_support": [float(gradients.min()), float(gradients.max())],
                                       "declared_gradient_bounds": [float(gl[i]), float(gu[i])]})
                for namespace in (10, 20, 30):
                    seed = 261013001
                    stream = OnPolicyTrajectoryStreams(pool, theta, direction, seed, 97, namespace)
                    all_at_once = OnPolicyTrajectoryStreams(pool, theta, direction, seed, 97, namespace)
                    final = all_at_once.observe(np.full(4, 97))
                    raw = [scalar_rollouts(task, theta, direction, seed, i, namespace, 97) for i, task in enumerate(pool.tasks)]
                    scalar_episodes += 4 * 97
                    generated = np.zeros(4, dtype=int)
                    for requested in ([1, 2, 3, 4], [9, 8, 7, 6], [37, 41, 43, 47], [97, 97, 97, 97], [17, 13, 3, 2]):
                        counts = np.asarray(requested)
                        observed = stream.observe(counts)
                        expected = ([raw[i][0][:n].mean() for i, n in enumerate(counts)],
                                    [raw[i][1][:n].mean() for i, n in enumerate(counts)])
                        close(observed[0], expected[0], "direct scalar trajectory return prefix")
                        close(observed[1], expected[1], "direct full-score trajectory gradient prefix")
                        one_batch = all_at_once.observe(counts)
                        check(np.array_equal(observed[0], one_batch[0]) and np.array_equal(observed[1], one_batch[1]), "bitwise batch-partition/prefix invariance")
                        # Generation is the componentwise maximum requested so far.
                        generated = np.maximum(generated, counts)
                        check(np.array_equal(stream.generated_counts, generated), "exact-needed generation, no read-ahead")
                        check(stream.actual_generated_action_transitions == 3 * int(generated.sum()), "three actual transitions per generated trajectory")
                    snapshot = stream.cost_snapshot()
                    check(snapshot["unique_generated_trajectories"] == 388 and snapshot["actual_generated_action_transitions"] == 1164, "final exact generation costs")
                    check(snapshot["namespace"] == namespace and snapshot["theta"] == theta and snapshot["direction"] == direction, "policy/namespace cost metadata")
                    json.dumps(snapshot, allow_nan=False)
                    saved_counts = stream.generated_counts.copy()
                    for invalid in (np.array([0, 1, 1, 1]), np.array([98, 1, 1, 1]), np.ones(4), np.ones(3, dtype=int)):
                        try:
                            stream.observe(invalid)
                        except ValueError:
                            pass
                        else:
                            raise AssertionError("invalid request accepted")
                        check(np.array_equal(saved_counts, stream.generated_counts), "invalid request does not advance RNG")
                    try:
                        stream.theta = theta + 1
                    except AttributeError:
                        pass
                    else:
                        raise AssertionError("policy property is mutable")
                    check(np.array_equal(final[0], all_at_once.observe(np.full(4, 97))[0]), "repeated final query has no new samples")
                first = OnPolicyTrajectoryStreams(pool, theta, direction, 261013001, 97, 10).observe(np.full(4, 97))
                independent = OnPolicyTrajectoryStreams(pool, theta, direction, 261013001, 97, 20).observe(np.full(4, 97))
                check(not (np.array_equal(first[0], independent[0]) and np.array_equal(first[1], independent[1])), "distinct namespaces do not reuse the same observed samples")
                reverse = OnPolicyTrajectoryStreams(pool, theta, -direction, 261013001, 97, 10).observe(np.full(4, 97))
                check(np.array_equal(first[0], reverse[0]) and np.array_equal(first[1], -reverse[1]), "direction reversal preserves trajectories and reverses scores")
                namespace_checks += 1
        for theta in (-1.0, 0.0, 1.0):
            proposal = sample_direction_proposal(pool, theta, 261013009, per_task=256, namespace=10)
            raw = [scalar_rollouts(task, theta, 1.0, 261013009, i, 10, 256) for i, task in enumerate(pool.tasks)]
            mr, mg = np.asarray([pair[0].mean() for pair in raw]), np.asarray([pair[1].mean() for pair in raw])
            estimated_tail = np.argsort(mr, kind="stable")[:2]
            expected_direction = 1 if mg[estimated_tail].mean() >= 0 else -1
            close(proposal["return_means"], mr, "proposal sampled returns")
            close(proposal["gradient_means"], mg, "proposal sampled positive-direction scores")
            check(proposal["estimated_tail"] == estimated_tail.tolist() and proposal["direction"] == expected_direction, "sample-only empirical-tail direction selection")
            check(proposal["samples"] == 1024 and proposal["cost_snapshot"]["actual_generated_action_transitions"] == 3072, "fully charged independent proposal")
            check(proposal["namespace"] == 10 and proposal["sample_only_proposal"], "proposal independent-stream scope")
            scalar_episodes += 4 * 256
    pool = next(iter(pools.values()))
    for theta in (-1000.0, 1000.0):
        probability = policy_probability(theta)
        check(0 <= probability <= 1, "extreme finite theta remains numerically valid")
        zero = OnPolicyTrajectoryStreams(pool, theta, 0.0, 261013001, 3, 31).observe(np.full(4, 3))
        check(np.array_equal(zero[1], np.zeros(4)), "zero direction returns zero gradients")
    for parameter in (float("nan"), float("inf"), -float("inf")):
        try:
            OnPolicyTrajectoryStreams(pool, parameter, 1.0, 1, 2, 3)
        except ValueError:
            check(True, "nonfinite theta rejected")
        else:
            raise AssertionError("nonfinite policy accepted")
    for path, digest in before.items():
        check(sha(path) == digest, "sampling and prior source unchanged during verification")
    report = {"status": "passed", "checks": CHECKS, "maximum_numeric_error": MAX_ERROR,
              "runtime_seconds": time.perf_counter() - started, "exact_64_path_cases": exact_cases,
              "scalar_reference_rollouts": scalar_episodes, "namespace_direction_checks": namespace_checks,
              "thetas": [-1.0, 0.0, 1.0], "directions": [-1.0, 1.0], "namespaces": [10, 20, 30],
              "independent_reference": "64 finite-path probabilities and direct LR scores vs complex-step transition-matrix derivative; separate scalar RNG trajectory loops vs sampler integer sufficient statistics. No source production formula imported into independent references.",
              "prefix_batch_invariance": "Bitwise identical for complete and split generation, including earlier-prefix queries",
              "actual_generation": "Every incremental request generated exactly the missing trajectories; no read-ahead. All proposal rollouts charged.",
              "scope": "Sampler and proposal engineering validation only; no claim of a derivative certificate or finite-step policy improvement.",
              "source_hashes_unchanged": before, "references": references,
              "verifier_source_sha256": sha(__file__)}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "checks", "maximum_numeric_error", "runtime_seconds", "exact_64_path_cases", "scalar_reference_rollouts")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
