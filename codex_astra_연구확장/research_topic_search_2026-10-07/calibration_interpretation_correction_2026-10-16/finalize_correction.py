"""Validate the correction's saved-record claims and frozen-source integrity.

No source module imports, numerical solvers, simulation, or observation replay.
"""
from pathlib import Path
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'calibration_robustness_2026-10-14'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_snapshot():
    files = {}
    dirs = {}
    for path in sorted(SOURCE.rglob('*')):
        relative = path.relative_to(SOURCE).as_posix()
        stat = path.stat()
        if path.is_file():
            files[relative] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha(path))
        elif path.is_dir():
            dirs[relative] = stat.st_mtime_ns
    return dict(files=files, directories_mtime_ns=dirs,
                root_mtime_ns=SOURCE.stat().st_mtime_ns, file_count=len(files))


def main():
    analysis = read(ROOT / 'reanalysis.json')
    diagnostics = read(ROOT / 'supplement_diagnostics.json')
    original = read(SOURCE / 'run_01/results.json')
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        assert condition, name

    check('48_runs_12_conditions_10_true_models',
          analysis['runs'] == 48 and analysis['distinct_prior_theta_phi_conditions'] == 12
          and analysis['distinct_true_theta_phi_models'] == 10 and analysis['seeds_per_condition'] == [4])
    tight = [r for r in analysis['checkpoints'] if r['arm'] == 'tight']
    check('tight_phi_prior_unchanged_60_of_60',
          len(tight) == 60 and all(r['phi_interval_equals_full_prior'] for r in tight))
    check('coverage_156_of_156', analysis['executed_checkpoints'] == analysis['observed_coverage'] == 156)
    check('preflight_4_points_15_of_16_outcomes', analysis['preflight_points'] == 4
          and analysis['preflight_compared_outcomes'] == 16 and analysis['preflight_matching_outcomes'] == 15)
    minus, plus = analysis['sign_effect']
    check('sign_stops_12_each_ratio_8', minus['theta'] == -.08 and plus['theta'] == .08
          and minus['stop_budgets'] == {'262144': 12} and plus['stop_budgets'] == {'32768': 12}
          and 262144 / 32768 == 8)
    check('safety_at_common_budget_passes_both_signs',
          minus['safety_certified_at_32768'] == plus['safety_certified_at_32768'] == 12)
    population = diagnostics['tight_population_at_32768']
    check('tight_actual_joint_success_24_at_32768',
          population['runs'] == population['actual_safe'] == population['population_joint_success'] == 24
          and population['population_excess_upper']['maximum'] < .02)
    check('certified_excess_straddles_epsilon_by_sign',
          minus['excess_upper_at_32768']['minimum'] > .02 > plus['excess_upper_at_32768']['maximum'])
    check('sign_decomposition_all_12_pairs', len(diagnostics['paired_sign_decomposition']) == 12
          and diagnostics['paired_sign_summary']['all_positive_have_larger_candidate_regret_upper']
          and diagnostics['paired_sign_summary']['all_positive_have_even_larger_optimum_lower_gain'])
    matched = analysis['matched_phi_zero']
    check('matched_truth_phi_zero_tight_8_wide_0',
          sum(r['final_joint_certified'] for r in matched if r['arm'] == 'tight') == 8
          and sum(r['final_joint_certified'] for r in matched if r['arm'] == 'wide') == 0
          and all(not r['matched_raw_observations'] for r in matched))
    check('historical_observation_total_114819072',
          sum(r['actual_generated_transitions'] for r in analysis['cases']) == 114819072)
    selected = [r for r in original['final_rows'] if r['method'] == 'joint_model_certified']
    check('original_final_selected_certificates_tight24_wide1',
          sum(r['valid_finite_joint_certified'] for r in selected if r['arm'] == 'tight') == 24
          and sum(r['valid_finite_joint_certified'] for r in selected if r['arm'] == 'wide') == 1)
    check('zero_new_observations_and_LPs', analysis['new_environment_observations'] == 0
          and diagnostics['extra_observations'] == 0 and diagnostics['LPs_rerun'] == 0)

    current_source = source_snapshot()
    check('original132_file_hash_size_mtime_and_directory_mtime_preserved',
          current_source == read(ROOT / 'source_snapshot_before.json')
          and current_source['file_count'] == 132)
    write(ROOT / 'source_preservation.json', dict(
        status='passed', exact_file_hash_size_mtime_and_directory_mtime_preserved=True,
        file_count_before=132, file_count_after=132,
        no_import_of_source_experiment_modules=True, no_source_writes=True,
        new_environment_observations=0, checked_at='correction_finalization',
        access_times_checked=False))

    reports = list(ROOT.glob('*.md'))
    check('one_correction_report', len(reports) == 1)
    report = reports[0]
    text = report.read_text(encoding='utf-8')
    check('report_is_utf8_without_replacement_characters', '\ufffd' not in text)
    unresolved = []
    pending = {'artifact_manifest.json', 'final_integrity_check.json'}
    for target in re.findall(r'\]\(([^)]+)\)', text):
        if target.startswith(('https://', 'http://', '#')) or target in pending:
            continue
        if not (ROOT / target).is_file():
            unresolved.append(target)
    check('all_local_report_links_resolve', not unresolved)
    # Validate every JSON produced before finalization, including finite numbers.
    def finite(value):
        if isinstance(value, float):
            return math.isfinite(value)
        if isinstance(value, dict):
            return all(finite(v) for v in value.values())
        if isinstance(value, list):
            return all(finite(v) for v in value)
        return True
    check('JSON_outputs_parse_with_finite_numbers', all(finite(read(p)) for p in ROOT.glob('*.json')))
    write(ROOT / 'final_integrity_check.json', dict(
        status='passed', date='2026-10-16', checks=checks,
        saved_case_records=48, saved_checkpoint_records=156,
        new_environment_observations=0, certification_LPs_rerun=0,
        full_historical_audit_rerun=False, theorem_constants_rederived=False,
        scope='Saved-record interpretation and source-preservation checks only.',
        correction_report=dict(path=report.name, sha256=sha(report)),
        source_snapshot_sha256=sha(ROOT / 'source_snapshot_before.json')))
    files = {}
    for path in sorted(ROOT.rglob('*')):
        if path.is_file() and path.name != 'artifact_manifest.json' and '__pycache__' not in path.parts:
            files[path.relative_to(ROOT).as_posix()] = dict(size=path.stat().st_size, sha256=sha(path))
    write(ROOT / 'artifact_manifest.json', dict(
        status='frozen_correction_artifacts', date='2026-10-16',
        excludes=['artifact_manifest.json (self-reference)', '__pycache__'],
        source_folder=SOURCE.name, source_file_count=132,
        source_snapshot_sha256=sha(ROOT / 'source_snapshot_before.json'), files=files))
    manifest = read(ROOT / 'artifact_manifest.json')
    assert all(sha(ROOT / p) == metadata['sha256'] for p, metadata in manifest['files'].items())
    print(json.dumps(dict(status='passed', checks=len(checks), source_files_preserved=132,
                         manifest_files=len(files), new_observations=0, LPs_rerun=0), indent=2))


if __name__ == '__main__':
    main()
