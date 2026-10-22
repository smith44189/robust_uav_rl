"""Independent arithmetic audit of stored paired-prior certificates.

No experiment/certificate module is imported, no LP is solved, and no random
observations are drawn. Analytic rectangle envelopes are treated as supplied
inputs; this audit does not re-prove their validity on the continuous domain.
"""
from pathlib import Path
from collections import Counter
from decimal import Decimal, localcontext
import ast
import gzip
import hashlib
import json
import math
import sys

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'calibration_robustness_2026-10-14'
GUARD = 2e-8
GAMMA = .8
ELL, HIGH = 1 / math.sqrt(2), .9
Q = np.full(4, .25)
AXIS_G = np.asarray([1., 1., -1., -1.]) / 2
AXIS_B = np.asarray([1., -1., 1., -1.]) / 2
K = np.asarray([1., -1., -1., 1.]) / 2
N = (-17 * AXIS_G + 4 * AXIS_B) / math.sqrt(305)
M = (4 * AXIS_G + 17 * AXIS_B) / math.sqrt(305)
V = (N + M) / math.sqrt(2)
H = np.eye(4) - np.outer(V, V)
STATE = np.asarray([[1., 1., 0., 0.], [0., 0., 1., 1.]])
P0 = np.asarray([[.8, .6, .4, .2], [.2, .4, .6, .8]])
AMPLITUDE = float((STATE - GAMMA * P0)[1] @ N)
CHECKS = Counter()
MAXIMA = {}
COUNTS = Counter()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def objsha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def require(condition, label):
    CHECKS[label] += 1
    if not bool(condition):
        raise AssertionError(label)


def close(actual, stored, label, tol=2e-10):
    a, b = np.asarray(actual, dtype=float), np.asarray(stored, dtype=float)
    require(a.shape == b.shape, label + ' shape')
    require(np.all(np.isfinite(a)) and np.all(np.isfinite(b)), label + ' finite')
    error = float(np.max(np.abs(a - b))) if a.size else 0.
    MAXIMA[label] = max(MAXIMA.get(label, 0.), error)
    require(error <= tol, label)


def record_max(label, value):
    MAXIMA[label] = max(MAXIMA.get(label, -math.inf), float(value))


def exact_dot(left, right):
    """Decimal dot of the exact stored binary floats, without a solver."""
    with localcontext() as ctx:
        ctx.prec = 80
        return sum((Decimal.from_float(float(a)) * Decimal.from_float(float(b))
                    for a, b in zip(left, right)), Decimal(0))


def utilities(endpoints, grid):
    z = 2 * (np.atleast_2d(endpoints) - Q)
    x = z @ V
    perp = z - x[:, None] * V
    return x[:, None] * np.asarray(grid)[None, :] - np.linalg.norm(perp, axis=1)[:, None] * np.sqrt(1 - np.asarray(grid)[None, :] ** 2)


def full_safety(mu):
    z = 2 * (np.asarray(mu) - Q)
    x, length = float(z @ V), float(np.linalg.norm(z))
    r = ELL if x >= 0 or length < 1e-14 else float(np.clip(-x / length, ELL, HIGH))
    return float(utilities(mu, [r])[0, 0])


def support(anchor, r):
    z = 2 * (np.asarray(anchor) - Q)
    perp = H @ z
    length = float(np.linalg.norm(perp))
    a = np.zeros(4) if length <= 1e-14 else perp / (length * (1 + 1e-10))
    if np.linalg.norm(a) > 1:
        a = a / (float(np.linalg.norm(a)) * (1 + 1e-10))
    require(float(np.linalg.norm(a)) <= 1 + 1e-14, 'support vector in unit ball')
    gradient = 2 * (r * V - math.sqrt(max(0., 1 - r * r)) * (H.T @ a))
    return gradient, float(-gradient @ Q)


def confidence(counts, width, alpha):
    counts = np.asarray(counts)
    m = int(counts[0].sum())
    require(counts.shape == (4, 2) and np.all(counts.sum(axis=1) == m), 'valid four-row counts')
    radius = GAMMA / abs(AMPLITUDE) * math.sqrt(math.log(4 / alpha) / (2 * m))
    normal = (np.asarray([0., 0., 1., 1.]) - GAMMA * counts[:, 1] / m - .1) / AMPLITUDE
    s, y = float(V @ normal), float(K @ normal)
    phat = math.asin(float(np.clip(s, math.sin(math.pi / 4 - width), math.sin(math.pi / 4 + width)))) - math.pi / 4
    pr = radius / ((math.cos(width) - math.sin(width)) / math.sqrt(2))
    fi = [max(-width, phat - pr), min(width, phat + pr)]
    cs = [(math.cos(f) - math.sin(f)) / math.sqrt(2) for f in fi]
    ratios = [(y + error) / c for error in [-radius, radius] for c in cs]
    ti = [math.asin(float(np.clip(min(ratios), -math.sin(.1), math.sin(.1)))),
          math.asin(float(np.clip(max(ratios), -math.sin(.1), math.sin(.1))))]
    that = math.asin(float(np.clip(y / ((math.cos(phat) - math.sin(phat)) / math.sqrt(2)), -math.sin(.1), math.sin(.1))))
    return dict(point_theta=that, point_phi=phat, theta_interval=ti, phi_interval=fi,
                theta_radius=max(that - ti[0], ti[1] - that), phi_radius=pr,
                unit_contrast_radius=radius, observed_contrasts=[s, y], alpha=alpha, row_samples=m)


def endpoints(record, label):
    ends = np.asarray(record['occupancy_endpoints'])
    require(ends.shape == (2, 4), label + ' shape')
    require(float(ends.min()) >= -1e-12, label + ' nonnegative')
    close(ends.sum(axis=1), [1., 1.], label + ' normalization')
    return ends


def verify_cell(cell, grid, witnesses, bank, anchors, eta):
    COUNTS['cells'] += 1
    A, b = np.asarray(cell['outer_A']), np.asarray(cell['outer_b'])
    trans = cell['transitions']
    pl, pu = np.asarray(trans['lower'])[:, :, 1].ravel(), np.asarray(trans['upper'])[:, :, 1].ravel()
    indicator = np.asarray([0., 0., 1., 1.])
    close(A, np.vstack([indicator - GAMMA * pu, -(indicator - GAMMA * pl)]), 'outer matrix from stored transition envelope')
    close(b, [.1, -.1], 'outer rhs')
    vl, vu = np.asarray(cell['V_lower']), np.asarray(cell['V_upper'])
    angle_step = float(max(np.diff(np.arcsin(grid))))
    fi = cell['phi_interval']
    cmax = (math.cos(fi[0]) - math.sin(fi[0])) / math.sqrt(2)
    smin = (math.cos(fi[0]) + math.sin(fi[0])) / math.sqrt(2)
    for j, r in enumerate(grid):
        COUNTS['maximization_duals'] += 1
        ends = endpoints(cell['V_lower_witness_intervals'][j], 'witness endpoints')
        lower = max(0., float(utilities(ends, [r]).min()) - GUARD)
        close(lower, vl[j], 'witness V lower')
        gradient, offset = support(witnesses[j]['occupancy'], float(r))
        cert = cell['V_upper_duals'][j]
        weights, potential = np.asarray(cert['weights']), float(cert['potential'])
        require(weights.shape == (2,), 'max dual dimension')
        require(float(weights.min()) >= -2e-14, 'max dual signs')
        with localcontext() as ctx:
            ctx.prec = 80
            residual = max(Decimal.from_float(float(gradient[k])) - exact_dot(A[:, k], weights) - Decimal.from_float(potential) for k in range(4))
            objective = Decimal.from_float(potential) + exact_dot(b, weights) + Decimal.from_float(GUARD)
        record_max('max dual exact-binary residual', residual)
        require(residual <= Decimal('2e-12'), 'max dual feasibility exact-binary arithmetic')
        close(float(objective), cert['bound'], 'max dual objective exact-binary arithmetic')
        close(float(residual), cert['dual_residual'], 'max stored dual residual')
        close(offset, cert['plane_offset'], 'support plane offset')
        cone = max(0., r * cmax - math.sqrt(1 - r * r) * smin) * cell['outer_norm'] + GUARD
        close(cone, cert['cone_bound'], 'cone bound arithmetic')
        close(max(lower, min(float(objective) + offset + GUARD, cone)), vu[j], 'final V upper arithmetic')
    candidates = []
    for item, record in zip(bank, cell['candidate_cell_scores']):
        COUNTS['candidate_cell_scores'] += 1
        ends = endpoints(record['occupancy_interval'], 'candidate utility endpoints')
        safe_ends = endpoints(record['safety_occupancy_interval'], 'candidate safety endpoints')
        fl = utilities(ends, grid).min(axis=0) - GUARD
        norm = max(np.linalg.norm(2 * (ends - Q), axis=1)) + GUARD
        allowance = .5 * angle_step * (cell['outer_norm'] + norm)
        safe = min(full_safety(mu) for mu in safe_ends) - GUARD
        if np.max(abs(np.asarray(item['policy']) - .5)) < 1e-15:
            safe = 0.
        ru = float(max(vu - fl)) + allowance
        close(safe, record['safety_lower'], 'cell candidate safety')
        close(allowance, record['angle_allowance'], 'cell continuum allowance')
        close(ru, record['regret_upper'], 'cell candidate regret upper')
        candidates.append((safe, ru))
    best = min((i for i, x in enumerate(candidates) if x[0] >= -eta), key=lambda i: (candidates[i][1], i))
    require(best == cell['certified_safe_witness_index'], 'safe witness selection')
    upper = candidates[best][1]
    close(upper, cell['full_optimum_upper'], 'full optimum upper witness')
    floor = vl[-1] - upper
    close(floor, cell['high_utility_optimum_floor'], 'high utility floor')
    require(cell['exact_critical_optimum_conditions_used'] is False, 'no critical-only cuts')
    rows, rhs = [np.r_[a, 0.] for a in A], list(b)
    rows.append(np.asarray([0., 0., 0., 0., 1.])); rhs.append(upper)
    if floor > 0:
        rows.append(np.r_[-2 * V, 0.]); rhs.append(-floor / HIGH)
    for anchor in anchors:
        for j, r in enumerate(grid):
            gradient, offset = support(anchor, float(r))
            rows.append(np.r_[-gradient, -1.]); rhs.append(offset - vl[j])
        gradient, offset = support(anchor, ELL)
        rows.append(np.r_[-gradient, 0.]); rhs.append(offset + eta)
        if floor > 0:
            gradient, offset = support(anchor, HIGH)
            rows.append(np.r_[-gradient, 0.]); rhs.append(offset - floor)
    AA, bb = np.asarray(rows), np.asarray(rhs)
    close(AA, cell['epigraph_A'], 'epigraph matrix independently reconstructed')
    close(bb, cell['epigraph_b'], 'epigraph rhs independently reconstructed')
    stored_AA, stored_bb = np.asarray(cell['epigraph_A']), np.asarray(cell['epigraph_b'])
    cert = cell['optimum_lower_certificate']
    weights, potential = np.asarray(cert['weights']), float(cert['potential'])
    require(weights.shape == (len(bb),), 'min dual dimension')
    require(float(weights.max()) <= 2e-14, 'min dual signs')
    with localcontext() as ctx:
        ctx.prec = 80
        flow_res = max(Decimal.from_float(potential) + exact_dot(stored_AA[:, k], weights) for k in range(4))
        epi_res = exact_dot(stored_AA[:, 4], weights) - Decimal(1)
        lower = max(Decimal(0), Decimal.from_float(potential) + exact_dot(stored_bb, weights) - Decimal.from_float(GUARD))
    record_max('min flow dual exact-binary residual', flow_res)
    record_max('min epigraph dual exact-binary residual', epi_res)
    require(flow_res <= Decimal('2e-12'), 'min flow dual feasibility exact-binary arithmetic')
    require(epi_res <= Decimal('2e-12'), 'min epigraph dual feasibility exact-binary arithmetic')
    close(float(flow_res), cert['flow_dual_residual'], 'min stored flow residual')
    close(float(epi_res), cert['epigraph_dual_residual'], 'min stored epigraph residual')
    close(float(lower), cert['bound'], 'min dual objective exact-binary arithmetic')
    close(float(lower), cell['optimum_lower'], 'cell full optimum lower')
    for record in cell['candidate_cell_scores']:
        close(record['regret_upper'] - float(lower), record['excess_upper'], 'cell candidate excess arithmetic')
    COUNTS['minimization_duals'] += 1


def tree_snapshot(folder):
    files, dirs = {}, {}
    for path in sorted(folder.rglob('*')):
        st, rel = path.stat(), path.relative_to(folder).as_posix()
        if path.is_file():
            files[rel] = dict(sha256=sha(path), size=st.st_size, mtime_ns=st.st_mtime_ns)
        elif path.is_dir():
            dirs[rel] = st.st_mtime_ns
    return dict(file_count=len(files), files=files, directory_mtime_ns=dirs, root_mtime_ns=folder.stat().st_mtime_ns)


def verify_protection(snapshot):
    require(tree_snapshot(SOURCE) == snapshot['calibration'], 'calibration source exact preservation')
    correction = ROOT.parent / 'calibration_interpretation_correction_2026-10-16'
    require(tree_snapshot(correction) == snapshot['correction'], 'correction exact preservation')
    for rel, expected in snapshot['dependencies'].items():
        path = ROOT.parent / rel
        stat = path.stat()
        require(dict(sha256=sha(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns) == expected, 'dependency exact preservation')


def verify_api(provenance):
    runner = ROOT / 'run_paired_recertification.py'
    require(sha(runner) == provenance['runner_sha256'], 'runner unchanged since before execution')
    code = runner.read_text(encoding='utf-8')
    module = ast.parse(code)
    fn = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == 'certify_frozen_inputs')
    keys = {n.slice.value for n in ast.walk(fn) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
            and n.value.id == 'frozen' and isinstance(n.slice, ast.Constant)}
    require(keys == {'bank', 'V_lower_witnesses', 'epigraph_anchors', 'grid'}, 'certification frozen field access whitelist')
    strings = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    require(not (strings & {'evaluation_only_score', 'theta', 'phi', 'theta_evaluation_only', 'phi_evaluation_only'}), 'no truth field accessed in certification function')
    require('np.random' not in code and 'default_rng' not in code, 'runner has no observation generation call')
    return dict(certification_function_accessed_frozen_keys=sorted(keys),
                function_input_payload_itself_stripped_of_all_truth_fields=False,
                truth_fields_present_in_source_info_but_not_read_by_certification=True,
                code_path_review_not_formal_information_flow_proof=True)


def main():
    results_path = ROOT / 'results.json'
    if not results_path.exists():
        raise RuntimeError('Recertification has not completed; run this audit after results.json exists.')
    protocol, result, provenance = read(ROOT / 'protocol.json'), read(results_path), read(ROOT / 'execution_provenance.json')
    snapshot = read(ROOT / 'source_snapshot_before.json')
    verify_protection(snapshot)
    require(sha(ROOT / 'protocol.json') == provenance['protocol_sha256'] == result['protocol_sha256'], 'frozen protocol hash')
    require(sha(ROOT / 'source_snapshot_before.json') == provenance['source_snapshot_sha256'], 'snapshot provenance hash')
    api = verify_api(provenance)
    require(len(protocol['targets']) == len(result['pairs']) == 16, 'all sixteen streams included')
    require(protocol['row_budget'] == 32768 and protocol['widths'] == {'tight': .0003, 'wide': .006}, 'frozen widths and budget')
    replay_max = 0.
    nested_count = covered_count = 0
    for target, summary in zip(protocol['targets'], result['pairs']):
        source_path = SOURCE / target['source_file']
        require(sha(source_path) == target['saved_case_sha256'], 'saved case hash')
        saved = json.loads(gzip.decompress(source_path.read_bytes()))
        cp = next(x for x in saved['checkpoints'] if x['row_budget'] == protocol['row_budget'])
        original = cp['info']
        grid, witnesses, anchors = np.asarray(original['grid']), original['V_lower_witnesses'], original['epigraph_anchors']
        require(len(original['bank']) == 9 and len(grid) == len(witnesses) == 129 and len(anchors) == 3, 'frozen catalog dimensions')
        pair = json.loads(gzip.decompress((ROOT / summary['record']).read_bytes()))
        require(pair['source'] == target, 'target record identity')
        require(pair['observed_counts'] == cp['observed_counts'], 'saved counts same in pair')
        require(objsha(pair['observed_counts']) == target['observed_counts_sha256'] == pair['shared_counts_sha256'], 'shared counts hash')
        original_index = original['selected_index']
        require(original_index == target['original_selected_index'], 'original selected index frozen')
        require(objsha(original['bank'][original_index]['policy']) == pair['fixed_policy_sha256'], 'fixed policy hash')
        require(objsha([b['policy'] for b in original['bank']]) == pair['fixed_bank_sha256'], 'fixed bank hash')
        require(objsha(witnesses) == pair['fixed_witness_sha256'] and objsha(anchors) == pair['fixed_anchor_sha256'], 'fixed witness and anchor hashes')
        obs_path = SOURCE / 'run_01/observations' / f"case_{target['case_index']}_seed_{target['seed']}.npz"
        with np.load(obs_path, allow_pickle=False) as packed:
            require(set(packed.files) == {'packed_bits', 'valid_bits_per_row'}, 'raw packed inventory')
            require(int(packed['valid_bits_per_row']) >= 32768, 'raw prefix actually observed')
            bits = np.unpackbits(packed['packed_bits'][:, :4096], axis=1, bitorder='little')
            require(bits.shape == (4, 32768), 'raw prefix dimensions')
            successes = bits.sum(axis=1).astype(int)
        require(np.array_equal(np.c_[32768 - successes, successes], pair['observed_counts']), 'raw prefix independent counts replay')
        for arm, fit in pair['fits'].items():
            COUNTS['fits'] += 1
            expected_ci = confidence(pair['observed_counts'], protocol['widths'][arm], protocol['config']['alpha_per_checkpoint'])
            for key, value in expected_ci.items():
                close(value, fit['confidence'][key], 'independent confidence ' + key)
            require(objsha([b['policy'] for b in fit['bank']]) == pair['fixed_bank_sha256'], 'fit same bank hash')
            require(objsha(fit['bank'][original_index]['policy']) == pair['fixed_policy_sha256'], 'fit same fixed policy hash')
            require(len(fit['cells']) == 12, 'twelve-cell rectangle cover')
            ts = np.linspace(*expected_ci['theta_interval'], 7)
            fs = np.linspace(*expected_ci['phi_interval'], 3)
            for j, cell in enumerate(fit['cells']):
                it, ip = divmod(j, 2)
                close(cell['theta_interval'], ts[it:it + 2], 'theta cell partition')
                close(cell['phi_interval'], fs[ip:ip + 2], 'phi cell partition')
                verify_cell(cell, grid, witnesses, fit['bank'], anchors, protocol['config']['eta'])
            for i, candidate in enumerate(fit['bank']):
                COUNTS['whole_candidate_certificates'] += 1
                close(candidate['policy'], original['bank'][i]['policy'], 'fixed policy array')
                close(np.asarray(candidate['policy']).sum(axis=1), [1., 1.], 'policy stochastic rows')
                require(np.asarray(candidate['policy']).min() >= 0, 'policy nonnegative')
                require(candidate['evaluation_only_score'] == original['bank'][i]['evaluation_only_score'], 'truth score copied only from same fixed policy')
                cert = candidate['certificate']
                ends = endpoints(cert['whole_occupancy_interval'], 'whole rectangle endpoints')
                safety = min(full_safety(mu) for mu in ends) - GUARD
                if np.max(abs(np.asarray(candidate['policy']) - .5)) < 1e-15:
                    safety = 0.
                excess = max(cell['candidate_cell_scores'][i]['excess_upper'] for cell in fit['cells'])
                close(safety, cert['safety_lower'], 'whole candidate safety arithmetic')
                close(excess, cert['regret_excess_upper'], 'max-cell candidate excess')
                safe = safety >= -protocol['config']['eta']
                require(cert['safety_certified'] == safe, 'whole safety flag')
                require(cert['joint_certified'] == (safe and excess <= protocol['config']['performance_epsilon']), 'whole joint flag')
                require(cert['same_full_eta_safe_optimum'] is True, 'full optimum scope flag')
                if arm == target['arm']:
                    old = original['bank'][i]['certificate']
                    for key in ['safety_lower', 'regret_excess_upper']:
                        error = abs(cert[key] - old[key]); replay_max = max(replay_max, error)
                        require(error < 1e-9, 'original prior numeric replay')
                    require(all(cert[k] == old[k] for k in ['safety_certified', 'joint_certified']), 'original prior flag replay')
            chosen = min((i for i, b in enumerate(fit['bank']) if b['certificate']['safety_certified']), key=lambda i: (fit['bank'][i]['certificate']['regret_excess_upper'], i))
            require(chosen == fit['selected_index'], 'same-bank selection rule')
            if arm == target['arm']:
                require(chosen == original_index, 'original prior selected index replay')
                COUNTS['original_prior_replays'] += 1
            ci = fit['confidence']
            covered = ci['theta_interval'][0] <= target['theta'] <= ci['theta_interval'][1] and ci['phi_interval'][0] <= target['phi'] <= ci['phi_interval'][1]
            require(covered == fit['evaluation_only_rectangle_covered'], 'evaluation coverage label')
            covered_count += int(covered)
            ss = summary['fits'][arm]
            require(ss['confidence'] == ci and ss['fixed_policy_certificate'] == fit['bank'][original_index]['certificate'], 'summary fixed certificate')
            require(ss['bank_selected_candidate'] == fit['bank'][chosen]['name'] and ss['bank_selected_certificate'] == fit['bank'][chosen]['certificate'], 'summary selected certificate')
            require(ss['fixed_policy_actual_score'] == fit['bank'][original_index]['evaluation_only_score'] and ss['bank_selected_actual_score'] == fit['bank'][chosen]['evaluation_only_score'], 'summary truth score attachment')
        tight, wide = pair['fits']['tight']['confidence'], pair['fits']['wide']['confidence']
        nested = all(wide[k][0] <= tight[k][0] + 1e-13 and tight[k][1] <= wide[k][1] + 1e-13 for k in ['theta_interval', 'phi_interval'])
        require(nested == pair['observed_rectangle_nested'] == summary['rectangle_nested'], 'observed rectangle nesting')
        nested_count += int(nested)
        close(tight['unit_contrast_radius'], wide['unit_contrast_radius'], 'shared raw contrast event radius', tol=0.)
        COUNTS['paired_streams'] += 1
    close(replay_max, result['maximum_original_prior_replay_error'], 'reported original replay maximum', tol=1e-18)
    require(COUNTS['fits'] == 32 and COUNTS['cells'] == 384 and COUNTS['maximization_duals'] == 49536 and COUNTS['minimization_duals'] == 384, 'complete arithmetic inventory')
    require(result['LPs'] == {'max_linear': 49536, 'min_epigraph': 384}, 'runner LP ledger inventory')
    require(result['new_environment_observations'] == result['nominal_candidate_optimizations'] == 0, 'no new observations or candidate optimization ledger')
    require(result['historical_distinct_transitions_reused'] == 16 * 4 * 32768, 'historical prefix observation ledger')
    verify_protection(snapshot)
    output = dict(status='passed', auditor_sha256=sha(Path(__file__)), results_sha256=sha(results_path),
        check_count=sum(CHECKS.values()), checks=dict(CHECKS), counts=dict(COUNTS), maximum_numeric_errors=MAXIMA,
        covered_model_rectangles=covered_count, nested_rectangle_pairs=nested_count,
        maximum_original_prior_replay_error=replay_max, api_code_path_review=api,
        no_experiment_or_certificate_module_imported=True, additional_LP_solves=0, new_environment_observations=0,
        exact_binary_dot_audit_precision_decimal_digits=80,
        scope='Stored confidence, policy identity, supplied-envelope endpoint arithmetic, support planes, reconstructed epigraph cuts, LP dual feasibility/objectives, summary/selection, and source preservation.',
        limitations=['Continuous transition/occupancy interval validity is supplied by the original envelope algorithm and is not independently re-proved here.',
                     'Saved population truth enclosures are copied consistently; the population optimizer is not rerun.',
                     'Float64 guarded certificates remain numerical evidence, not a directed-rounding machine proof.',
                     'The API reads no truth fields in its certification path, but the passed source info payload itself contains unused evaluation scores.'])
    (ROOT / 'independent_audit.json').write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: output[k] for k in ['status', 'check_count', 'counts', 'covered_model_rectangles', 'nested_rectangle_pairs', 'maximum_original_prior_replay_error']}, indent=2))


if __name__ == '__main__':
    main()
