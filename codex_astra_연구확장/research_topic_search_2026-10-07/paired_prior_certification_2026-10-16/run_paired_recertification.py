"""Same-prefix, fixed-policy prior diagnostics using frozen calibration records.

prepare freezes the analysis design and source hashes before new LP solves.
run never generates observations or calls the nominal candidate optimizer.
"""
from pathlib import Path
from collections import Counter
import argparse
import copy
import gzip
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'

ROOT = Path(__file__).resolve().parent
SEARCH = ROOT.parent
SOURCE = SEARCH / 'calibration_robustness_2026-10-14'
CORRECTION = SEARCH / 'calibration_interpretation_correction_2026-10-16'
BUDGET = 32768
WIDTHS = {'tight': .0003, 'wide': .006}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(serial(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def serial(value):
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if hasattr(value, 'tolist'):
        return serial(value.tolist())
    return value


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(serial(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def tree_snapshot(folder):
    files = {}
    dirs = {}
    for path in sorted(folder.rglob('*')):
        stat = path.stat()
        rel = path.relative_to(folder).as_posix()
        if path.is_file():
            files[rel] = dict(sha256=sha(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        elif path.is_dir():
            dirs[rel] = stat.st_mtime_ns
    return dict(file_count=len(files), files=files, directory_mtime_ns=dirs, root_mtime_ns=folder.stat().st_mtime_ns)


def dependency_paths():
    return [SEARCH / p for p in [
        'calibration_robustness_2026-10-14/calibration_core.py',
        'calibration_robustness_2026-10-14/calibration_interval_helpers.py',
        'geometry_certification_2026-10-14/structured_certificate.py',
        'geometry_certification_2026-10-14/geometry_validation_helpers.py',
        'eta_policy_learning_2026-10-13/orientation_policy_core.py',
        'nearcritical_validation_2026-10-14/finite_learning_core.py',
        'nearcritical_validation_2026-10-14/numerical_certificate.py']]


def protected_snapshot():
    return dict(calibration=tree_snapshot(SOURCE), correction=tree_snapshot(CORRECTION),
                dependencies={p.relative_to(SEARCH).as_posix():
                              dict(sha256=sha(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                              for p in dependency_paths()})


def prepare():
    if (ROOT / 'protocol.json').exists():
        raise RuntimeError('Protocol already exists; do not replace a frozen design.')
    previous = read(CORRECTION / 'reanalysis.json')
    cases = sorted([r for r in previous['cases'] if r['phi'] == 0.], key=lambda r: (r['case_index'], r['seed']))
    assert len(cases) == 16
    targets = []
    for case in cases:
        path = SOURCE / case['source_file']
        saved = json.loads(gzip.decompress(path.read_bytes()))
        checkpoint = next(r for r in saved['checkpoints'] if r['row_budget'] == BUDGET)
        targets.append({**{k: case[k] for k in ['arm', 'theta', 'phi', 'seed', 'case_index', 'source_file']},
                        'saved_case_sha256': sha(path), 'observed_counts_sha256': object_sha(checkpoint['observed_counts']),
                        'original_selected_index': checkpoint['info']['selected_index']})
    protocol = dict(date='2026-10-16', analysis_type='exploratory saved-data recertification after interpretation correction',
        source_folder=SOURCE.name, row_budget=BUDGET, source_streams=16, fits=32, widths=WIDTHS,
        targets=targets, config=read(SOURCE / 'protocol_calibration_learning.json')['learner'],
        primary='Same saved selected policy matrix certified under both priors, holding its complete bank, witnesses, anchors and correlation grid fixed within each source stream.',
        secondary='Reselect only within the same fixed bank separately under each prior; use saved truth scores solely after selection.',
        fixed_inputs=['observed_counts', 'bank policies', 'V_lower_witnesses', 'epigraph_anchors', 'correlation grid', 'eta', 'epsilon', 'alpha', '6x2 cell counts'],
        changed_input='Only public phi prior halfwidth; this also changes the induced theta interval and absolute cell widths.',
        checks=['packed prefix reproduces counts', 'original-prior replay reproduces all nine candidate certificates',
                'same policy and bank hashes across priors', 'observed rectangle containment', 'saved truth coverage',
                'LP dual arithmetic', 'frozen source files and mtimes'],
        no_nominal_candidate_optimization=True, new_environment_observations=0,
        shared_contrast_event=True, per_fixed_time_model_event_probability_at_least=.9875,
        original_four_time_per_stream_model_event_probability_at_least=.95,
        simultaneous_95percent_across_16_streams_claimed=False,
        claims_excluded=['fresh held-out experiment', 'full original infer counterfactual', 'phi learning efficiency',
                         'minimax sample complexity', 'general prior monotonicity', 'common-realized-reward regret evidence'],
        scope='Original robust-value regret R; same full eta-safe comparator, float64 guarded numerical certificates.')
    write(ROOT / 'source_snapshot_before.json', protected_snapshot())
    write(ROOT / 'protocol.json', protocol)
    (ROOT / 'cases').mkdir(exist_ok=False)
    print(json.dumps(dict(status='prepared', streams=16, fits=32, observations_to_generate=0,
                         protocol_sha256=sha(ROOT / 'protocol.json')), indent=2), flush=True)


def certify_frozen_inputs(c, np, counts, frozen, public):
    """Truth-free certification; no policy generation or true parameter input."""
    ci = c.confidence(np.asarray(counts), public)
    bank = [{k: copy.deepcopy(v) for k, v in b.items() if k in ['name', 'fraction', 'policy', 'nominal_occupancy']}
            for b in frozen['bank']]
    for candidate in bank:
        candidate['policy'] = np.asarray(candidate['policy'])
    witnesses = frozen['V_lower_witnesses']
    anchors = [np.asarray(v) for v in frozen['epigraph_anchors']]
    grid = np.asarray(frozen['grid'])
    angle_step = float(max(np.diff(np.arcsin(grid))))
    ts = np.linspace(*ci['theta_interval'], public['theta_cells'] + 1)
    fs = np.linspace(*ci['phi_interval'], public['phi_cells'] + 1)
    cells = [c.build_cell((float(t0), float(t1)), (float(f0), float(f1)), grid, witnesses, bank,
                          anchors, public['eta'], angle_step)
             for t0, t1 in zip(ts[:-1], ts[1:]) for f0, f1 in zip(fs[:-1], fs[1:])]
    for index, candidate in enumerate(bank):
        safe, whole = c.safety_lower(candidate['policy'], ci['theta_interval'], ci['phi_interval'])
        excess = max(cell['candidate_cell_scores'][index]['excess_upper'] for cell in cells)
        candidate['certificate'] = dict(safety_lower=safe, regret_excess_upper=excess,
            safety_certified=bool(safe >= -public['eta']),
            joint_certified=bool(safe >= -public['eta'] and excess <= public['performance_epsilon']),
            whole_occupancy_interval=whole, same_full_eta_safe_optimum=True)
    chosen = min((i for i, b in enumerate(bank) if b['certificate']['safety_certified']),
                 key=lambda i: (bank[i]['certificate']['regret_excess_upper'], i))
    return serial(dict(confidence=ci, bank=bank, selected_index=chosen, cells=cells))


def run():
    if (ROOT / 'results.json').exists():
        raise RuntimeError('Completed results already exist; preserve them.')
    protocol = read(ROOT / 'protocol.json')
    assert protected_snapshot() == read(ROOT / 'source_snapshot_before.json')
    protocol_hash = sha(ROOT / 'protocol.json')
    write(ROOT / 'execution_provenance.json', dict(
        status='recorded_before_first_recertification', protocol_sha256=protocol_hash,
        runner_sha256=sha(Path(__file__)), source_snapshot_sha256=sha(ROOT / 'source_snapshot_before.json'),
        bytecode_writes_disabled=sys.dont_write_bytecode, observations_to_generate=0))
    sys.path.insert(0, str(SOURCE))
    import numpy as np
    import calibration_core as c
    for name in ['infer', 'regret_policy', 'value_grid']:
        def forbidden(*args, **kwargs):
            raise RuntimeError('Nominal candidate generation is forbidden in this fixed-input experiment.')
        setattr(c, name, forbidden)
    lp_counts = Counter()
    for name in ['max_linear', 'min_epigraph']:
        original = getattr(c, name)
        def counted(*args, _name=name, _fn=original, **kwargs):
            lp_counts[_name] += 1
            return _fn(*args, **kwargs)
        setattr(c, name, counted)
    summaries = []
    begin = time.perf_counter()
    maximum_replay_error = 0.
    for target in protocol['targets']:
        path = SOURCE / target['source_file']
        assert sha(path) == target['saved_case_sha256']
        saved = json.loads(gzip.decompress(path.read_bytes()))
        checkpoint = next(r for r in saved['checkpoints'] if r['row_budget'] == BUDGET)
        counts = checkpoint['observed_counts']
        assert object_sha(counts) == target['observed_counts_sha256']
        obs = SOURCE / 'run_01/observations' / f"case_{target['case_index']}_seed_{target['seed']}.npz"
        with np.load(obs, allow_pickle=False) as packed:
            assert int(packed['valid_bits_per_row']) >= BUDGET
            bits = np.unpackbits(packed['packed_bits'][:, :BUDGET // 8], axis=1, bitorder='little')
            successes = bits.sum(axis=1).astype(int)
        assert np.array_equal(np.c_[BUDGET - successes, successes], counts)
        frozen = checkpoint['info']
        policy_hash = object_sha(frozen['bank'][frozen['selected_index']]['policy'])
        bank_hash = object_sha([b['policy'] for b in frozen['bank']])
        pair = dict(source=target, row_budget=BUDGET, observed_counts=counts, shared_counts_sha256=object_sha(counts),
                    fixed_policy_sha256=policy_hash, fixed_bank_sha256=bank_hash,
                    fixed_witness_sha256=object_sha(frozen['V_lower_witnesses']),
                    fixed_anchor_sha256=object_sha(frozen['epigraph_anchors']), fits={})
        # Replay the original prior first. The alternative result cannot affect frozen inputs.
        arms = [target['arm'], 'wide' if target['arm'] == 'tight' else 'tight']
        for arm in arms:
            public = {**protocol['config'], 'phi_prior_halfwidth': WIDTHS[arm]}
            fit = certify_frozen_inputs(c, np, counts, frozen, public)
            assert object_sha([b['policy'] for b in fit['bank']]) == bank_hash
            assert object_sha(fit['bank'][frozen['selected_index']]['policy']) == policy_hash
            if arm == target['arm']:
                for new, old in zip(fit['bank'], frozen['bank']):
                    for key in ['safety_lower', 'regret_excess_upper']:
                        error = abs(new['certificate'][key] - old['certificate'][key])
                        maximum_replay_error = max(maximum_replay_error, error)
                        assert error < 1e-9, (target, key, error)
                    for key in ['safety_certified', 'joint_certified']:
                        assert new['certificate'][key] == old['certificate'][key]
                assert fit['selected_index'] == frozen['selected_index']
            # Truth enters only after both certificate and selection are computed.
            ci = fit['confidence']
            fit['evaluation_only_rectangle_covered'] = bool(
                ci['theta_interval'][0] <= target['theta'] <= ci['theta_interval'][1]
                and ci['phi_interval'][0] <= 0. <= ci['phi_interval'][1])
            for i, candidate in enumerate(fit['bank']):
                candidate['evaluation_only_score'] = frozen['bank'][i]['evaluation_only_score']
            pair['fits'][arm] = fit
        narrow = pair['fits']['tight']['confidence']; wide = pair['fits']['wide']['confidence']
        pair['observed_rectangle_nested'] = all(
            wide[key][0] <= narrow[key][0] + 1e-13 and narrow[key][1] <= wide[key][1] + 1e-13
            for key in ['theta_interval', 'phi_interval'])
        fixed = frozen['selected_index']
        summary = dict(source_arm=target['arm'], theta_evaluation_only=target['theta'], phi_evaluation_only=0.,
                       case_index=target['case_index'], seed=target['seed'], row_budget=BUDGET,
                       fixed_original_candidate=frozen['bank'][fixed]['name'],
                       rectangle_nested=pair['observed_rectangle_nested'], fits={})
        for arm, fit in pair['fits'].items():
            selected = fit['selected_index']
            summary['fits'][arm] = dict(confidence=fit['confidence'],
                fixed_policy_certificate=fit['bank'][fixed]['certificate'],
                fixed_policy_actual_score=fit['bank'][fixed]['evaluation_only_score'],
                bank_selected_candidate=fit['bank'][selected]['name'],
                bank_selected_certificate=fit['bank'][selected]['certificate'],
                bank_selected_actual_score=fit['bank'][selected]['evaluation_only_score'],
                model_rectangle_covered=fit['evaluation_only_rectangle_covered'])
        name = f"case_{target['case_index']}_seed_{target['seed']}.json.gz"
        with gzip.open(ROOT / 'cases' / name, 'wt', encoding='utf-8') as stream:
            json.dump(pair, stream, separators=(',', ':'), allow_nan=False)
        summary['record'] = 'cases/' + name
        summaries.append(summary)
        status = dict(status='running', completed_pairs=len(summaries), total_pairs=16,
                      LPs=dict(lp_counts), seconds=time.perf_counter() - begin)
        write(ROOT / 'status.json', status)
        print(json.dumps(status), flush=True)
    assert protocol_hash == sha(ROOT / 'protocol.json')
    assert protected_snapshot() == read(ROOT / 'source_snapshot_before.json')
    result = dict(status='completed', protocol_sha256=protocol_hash, pairs=summaries,
                  paired_streams=16, certificate_batches=32, LPs=dict(lp_counts),
                  maximum_original_prior_replay_error=maximum_replay_error,
                  raw_prefix_counts_verified=16, new_environment_observations=0,
                  historical_distinct_transitions_reused=16 * 4 * BUDGET,
                  nominal_candidate_optimizations=0, seconds=time.perf_counter() - begin,
                  source_hash_size_mtime_and_directory_mtime_preserved=True,
                  objective='robust-value regret R, not common-realized-reward G')
    write(ROOT / 'results.json', result)
    write(ROOT / 'status.json', dict(status='completed', completed_pairs=16, total_pairs=16))
    print(json.dumps({k: v for k, v in result.items() if k != 'pairs'}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    arguments = parser.parse_args()
    prepare() if arguments.action == 'prepare' else run()
