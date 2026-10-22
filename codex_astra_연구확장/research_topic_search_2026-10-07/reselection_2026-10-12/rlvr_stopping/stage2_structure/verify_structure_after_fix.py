"""Post-fix independent audit, preserving the original verifier and result.

The old audit is reused for exact-moment and numerical-optimization checks.
Additional references enumerate subgroups and token losses explicitly. They
center reward differences, avoiding a spurious nonzero homogeneous advantage.
"""
from __future__ import annotations
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_reference_advantages(rewards, ddof, eps=0.):
    r = np.asarray(rewards, dtype=float)
    # Translation preserves exact mathematics and gives exact zero for every
    # representable constant reward, without copying the producer count guard.
    differences = r-r[0]
    centered = differences-differences.mean()
    deviation = math.sqrt(float(centered @ centered)/(len(r)-ddof))
    return np.zeros_like(r) if deviation == 0 else centered/(deviation+eps)


def explicit_token_objective(rewards, k, ddof, eps, ratios, mask):
    terms = []
    for subset in itertools.combinations(range(len(rewards)), k):
        adv = stable_reference_advantages(np.asarray(rewards)[list(subset)], ddof, eps)
        response_terms = []
        for j, index in enumerate(subset):
            valid_ratios = ratios[index][mask[index]]
            clipped = valid_ratios.clamp(.8, 1.2)
            a = float(adv[j])
            response_terms.append(torch.minimum(a*valid_ratios, a*clipped).mean())
        terms.append(torch.stack(response_terms).mean())
    return torch.stack(terms).mean()


def audit_new_cases(ch, subgroup, token):
    # Include decimal homogeneous and mixed subgroups, not only integer rewards.
    cases = [([0, 1, 0, 1], 2), ([0, 1, 0, 1], 3),
             ([0, 1, 2, 2], 2), ([0, 1, 2, 2], 3),
             ([0, 0, 1, 1, 2, 2], 3), ([0, 0, 1, 1, 2, 2], 4),
             ([0]*6, 4), ([0, 1]*5, 8),
             ([.1]*10, 3), ([.1]*10, 6),
             ([.1, .1, .1, .2, .3, .3], 3)]
    tested = 0
    max_value = max_gradient = 0.
    decimal_regressions = []
    for rewards, k in cases:
        n = len(rewards)
        for ddof in [0, 1]:
            for eps in [0., 1e-6]:
                coefficients = subgroup.signed_coefficients(rewards, k, ddof, eps)
                if min(rewards) == max(rewards):
                    ch.close(coefficients['positive'], np.zeros(n), tol=0., label='homogeneous positive exactly zero')
                    ch.close(coefficients['negative'], np.zeros(n), tol=0., label='homogeneous negative exactly zero')
                    if rewards[0] == .1:
                        decimal_regressions.append({'n': n, 'k': k, 'ddof': ddof, 'epsilon': eps})
                for lengths in [np.ones(n, dtype=int), np.array([1+3*i % 5 for i in range(n)])]:
                    width = int(max(lengths))+2
                    mask = torch.tensor(np.arange(width)[None, :] < lengths[:, None])
                    initial_ratios = np.resize([.55, .91, 1.09, 1.57, 1.39, .68], (n, width))
                    theta = torch.tensor(np.log(initial_ratios/(2-initial_ratios)), dtype=torch.float64, requires_grad=True)
                    ratios = 2*torch.sigmoid(theta)
                    explicit = explicit_token_objective(rewards, k, ddof, eps, ratios, mask)
                    actual = token.compressed_token_surrogate(ratios, mask, coefficients)
                    ge = torch.autograd.grad(explicit, theta, retain_graph=True)[0]
                    ga = torch.autograd.grad(actual, theta, retain_graph=True)[0]
                    value_error = abs(float((explicit-actual).detach()))
                    gradient_error = float(torch.max(torch.abs(ge-ga)))
                    max_value = max(max_value, value_error)
                    max_gradient = max(max_gradient, gradient_error)
                    ch.close(explicit.detach().numpy(), actual.detach().numpy(), label='token helper explicit objective')
                    ch.close(ge.numpy(), ga.numpy(), label='token helper explicit autograd')
                    ch.close(ga[~mask].numpy(), np.zeros(int((~mask).sum())), tol=0., label='padding zero gradient')
                    tested += 1
    # Clipping a response's mean ratio cannot replace per-token clipping.
    rewards = np.array([0., 1.])
    coefficients = subgroup.signed_coefficients(rewards, 2, 0, 0.)
    ratios = torch.tensor([[.4, 1.4], [.6, 1.8]], dtype=torch.float64, requires_grad=True)
    mask = torch.ones_like(ratios, dtype=torch.bool)
    correct = token.compressed_token_surrogate(ratios, mask, coefficients)
    incorrect = subgroup.compressed_objective(ratios.detach().mean(dim=1).numpy(), coefficients)
    reference = explicit_token_objective(rewards, 2, 0, 0., ratios, mask)
    ch.close(correct.detach().item(), reference.detach().item())
    ch.yes(abs(float(correct.detach())-incorrect) > .01, 'clip after ratio mean is false')
    # Frozen coefficients must not acquire gradients through the helper.
    positive = torch.tensor(coefficients['positive'], dtype=torch.float64, requires_grad=True)
    negative = torch.tensor(coefficients['negative'], dtype=torch.float64, requires_grad=True)
    detached_loss = token.compressed_token_surrogate(ratios, mask, {'positive': positive, 'negative': negative})
    coefficient_grads = torch.autograd.grad(detached_loss, (positive, negative), allow_unused=True)
    ch.yes(all(x is None for x in coefficient_grads), 'coefficients detached')
    invalid = [
        lambda: subgroup.signed_coefficients([0, 1], 2, normalization_epsilon=float('nan')),
        lambda: subgroup.compressed_objective([1., float('nan')], coefficients),
        lambda: token.compressed_token_surrogate(torch.tensor([[1., 0.], [1., 1.]]), mask, coefficients),
        lambda: token.compressed_token_surrogate(ratios, torch.tensor([[False, False], [True, True]]), coefficients),
    ]
    for function in invalid:
        try:
            function()
        except ValueError:
            ch.yes(True, 'invalid input rejected')
        else:
            raise AssertionError('invalid input accepted')
    return {'actual_token_helper_objective_and_gradient_cases': tested,
            'maximum_loss_error': max_value, 'maximum_gradient_error': max_gradient,
            'decimal_homogeneous_zero_regressions': decimal_regressions,
            'clip_mean_counterexample': {'ratios': ratios.detach().tolist(),
                                        'correct_per_token_clipped_objective': float(correct.detach()),
                                        'incorrect_clip_mean_ratio_objective': incorrect},
            'scope': 'Per-token clipping before per-response token mean; equal response weighting; no random subgroup-total-token denominator.'}


def main():
    output = HERE / 'structure_verification_after_fix.json'
    if output.exists():
        raise ValueError('refusing to overwrite prior audit')
    started = time.perf_counter()
    files = ['verify_structure.py', 'structure_verification.json', 'structure_probe.py',
             'protocol_structure.json', 'subgroup_loss.py', 'run_structure_01/results.json',
             'score_noise_probe.py', 'protocol_score_noise.json', 'run_score_noise_01/results.json',
             'token_subgroup_loss.py']
    before = {name: digest(HERE/name) for name in files}
    audit = load('original_independent_audit', 'verify_structure.py')
    # References are changed only in this new wrapper; old verifier is immutable.
    audit.advantages = stable_reference_advantages
    ch = audit.Checks()
    raw = json.loads((HERE/'run_structure_01/results.json').read_text(encoding='utf-8'))
    noise = json.loads((HERE/'run_score_noise_01/results.json').read_text(encoding='utf-8'))
    for data in [raw, noise]:
        for name, expected in data['source_hashes'].items():
            ch.yes(digest(HERE/name) == expected, 'producer saved immutable source hash')
    ch.yes(raw['protocol'] == json.loads((HERE/'protocol_structure.json').read_text(encoding='utf-8')))
    ch.yes(noise['protocol'] == json.loads((HERE/'protocol_score_noise.json').read_text(encoding='utf-8')))
    producer = load('structure_under_postfix_audit', 'structure_probe.py')
    subgroup = load('subgroup_under_postfix_audit', 'subgroup_loss.py')
    token = load('token_under_postfix_audit', 'token_subgroup_loss.py')
    structure = audit.audit_structure(ch, producer, raw)
    clipping = audit.audit_clipping(ch, subgroup)
    score_noise = audit.audit_score_noise(ch, noise, subgroup)
    new = audit_new_cases(ch, subgroup, token)
    old = json.loads((HERE/'structure_verification.json').read_text(encoding='utf-8'))
    differences = {name: {'previous': old['input_hashes_before_and_after'][name], 'current': before[name]}
                   for name in old['input_hashes_before_and_after']
                   if old['input_hashes_before_and_after'][name] != before[name]}
    ch.yes(set(differences) == {'subgroup_loss.py'}, 'only declared post-audit prototype correction')
    for name, expected in before.items():
        ch.yes(digest(HERE/name) == expected, 'unchanged during audit '+name)
    result = {'status': 'passed', 'date': '2026-10-12', 'checks': ch.count,
              'maximum_absolute_comparison_error': ch.maximum_error,
              'elapsed_seconds': time.perf_counter()-started,
              'structure': structure, 'clipping': clipping, 'score_noise': score_noise,
              'postfix_and_actual_token_helper': new,
              'original_audit_preserved': True, 'declared_changes_since_original_audit': differences,
              'input_hashes_before_and_after': before, 'inputs_unchanged_during_audit': True,
              'verifier_sha256': digest(Path(__file__)),
              'scope': 'Exact reference moments, restricted-family oracle, loss and autograd identities. No learning benefit, novelty, token or runtime throughput claim.'}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: result[key] for key in ['status', 'checks', 'maximum_absolute_comparison_error', 'elapsed_seconds']}))


if __name__ == '__main__':
    main()
