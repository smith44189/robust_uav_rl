"""Freeze verified paired-prior artifacts; never modifies original stages."""
from pathlib import Path
import hashlib
import json
import re
import sys

sys.dont_write_bytecode = True
from run_paired_recertification import protected_snapshot

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def main():
    checks = {}
    def check(name, passed):
        checks[name] = bool(passed)
        assert passed, name

    result = read(ROOT / 'results.json')
    summary = read(ROOT / 'summary.json')
    protocol = read(ROOT / 'protocol.json')
    provenance = read(ROOT / 'execution_provenance.json')
    audit = read(ROOT / 'independent_audit.json')
    snapshot = read(ROOT / 'source_snapshot_before.json')
    check('original_and_correction_files_and_dependencies_preserved', protected_snapshot() == snapshot)
    check('original_calibration_file_count132', snapshot['calibration']['file_count'] == 132)
    check('completed16pairs32fits', result['status'] == 'completed' and len(result['pairs']) == 16
          and result['certificate_batches'] == 32 and protocol['fits'] == 32)
    check('protocol_frozen_before_solve', sha(ROOT / 'protocol.json') == provenance['protocol_sha256'] == result['protocol_sha256'])
    check('runner_unchanged_since_execution', sha(ROOT / 'run_paired_recertification.py') == provenance['runner_sha256'])
    check('independent_audit_passed_and_bound_to_results', audit['status'] == 'passed'
          and audit['results_sha256'] == sha(ROOT / 'results.json')
          and audit['auditor_sha256'] == sha(ROOT / 'audit_paired.py'))
    check('all_LP_duals_audited', audit['counts']['maximization_duals'] == result['LPs']['max_linear'] == 49536
          and audit['counts']['minimization_duals'] == result['LPs']['min_epigraph'] == 384
          and summary['LP_solutions'] == 49920)
    check('all_same_prior_certificates_reproduced', audit['counts']['original_prior_replays'] == 16
          and audit['maximum_original_prior_replay_error'] < 1e-9)
    check('fixed_counts_and_coverage', result['raw_prefix_counts_verified'] == 16
          and summary['rectangle_coverage'] == 32 and summary['observed_rectangle_nested'] == 16)
    check('primary_fixed_policy_joint4_vs0', summary['primary']['tight']['joint_certified'] == 4
          and summary['primary']['wide']['joint_certified'] == 0)
    check('primary_actual_success_unchanged8', summary['primary']['tight']['actual_population_joint_success']
          == summary['primary']['wide']['actual_population_joint_success'] == 8)
    check('secondary_joint5_vs0_actual15_vs0', summary['secondary']['tight']['joint_certified'] == 5
          and summary['secondary']['wide']['joint_certified'] == 0
          and summary['secondary']['tight']['actual_population_joint_success'] == 15
          and summary['secondary']['wide']['actual_population_joint_success'] == 0)
    check('secondary_one_unresolved_and_wide16_definite_failures',
          summary['secondary']['tight']['actual_performance_unresolved'] == 1
          and summary['secondary']['tight']['actual_definite_performance_failure'] == 0
          and summary['secondary']['wide']['actual_definite_performance_failure'] == 16)
    check('phi_intervals_full_prior_under_both', all(
        summary['phi_retained_prior_fraction'][p]['minimum'] == summary['phi_retained_prior_fraction'][p]['maximum'] == 1.
        for p in ['tight', 'wide']))
    check('zero_new_observations_and_candidate_generation', result['new_environment_observations'] == 0
          and result['nominal_candidate_optimizations'] == 0
          and audit['additional_LP_solves'] == 0 and audit['new_environment_observations'] == 0)
    check('historical_observations_counted_once', result['historical_distinct_transitions_reused'] == 16 * 4 * 32768 == 2097152)
    missing = []
    documents = list(ROOT.glob('*.md'))
    check('two_completed_documents', len(documents) == 2)
    for path in documents:
        text = path.read_text(encoding='utf-8')
        check(path.name + '_utf8', '\ufffd' not in text)
        for target in re.findall(r'\]\(([^)]+)\)', text):
            if target.startswith(('https://', 'http://', '#')) or target in ['artifact_manifest.json', 'final_integrity_check.json']:
                continue
            if not (ROOT / target).is_file():
                missing.append(dict(document=path.name, target=target))
    check('all_document_links_resolve', not missing)
    check('scientific_figure_present', all((ROOT / name).stat().st_size > 1000
          for name in ['paired_prior_certificates.png', 'paired_prior_certificates.svg']))
    write(ROOT / 'final_integrity_check.json', dict(status='passed', date='2026-10-16', checks=checks,
        original_calibration_files_preserved=132,
        previous_correction_files_preserved=snapshot['correction']['file_count'],
        protected_file_content_size_mtime_and_directory_mtime_preserved=True,
        paired_streams=16, certificate_batches=32, LP_solutions=49920, new_environment_observations=0,
        nominal_candidate_optimizations=0, independent_audit_sha256=sha(ROOT / 'independent_audit.json'),
        documents={p.name: sha(p) for p in documents},
        limitations=['Saved population truth optimizers not rerun.',
                     'Original continuous envelope proofs not independently re-proved.',
                     'Numerical guards are not a formal directed-rounding proof.',
                     'Post-hoc paired diagnosis is not an independent new observation experiment.',
                     'Integrated outline is a contribution-assessment draft, not a completed submitted manuscript.']))
    files = {}
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() or path.name == 'artifact_manifest.json' or any(
                part in ['__pycache__', 'plot_cache'] for part in path.relative_to(ROOT).parts):
            continue
        files[path.relative_to(ROOT).as_posix()] = dict(size=path.stat().st_size, sha256=sha(path))
    write(ROOT / 'artifact_manifest.json', dict(status='frozen', date='2026-10-16', files=files,
          excludes=['artifact_manifest.json (self reference)', '__pycache__', 'plot_cache'],
          source_snapshot_sha256=sha(ROOT / 'source_snapshot_before.json')))
    check_manifest = read(ROOT / 'artifact_manifest.json')
    assert all(sha(ROOT / p) == m['sha256'] for p, m in check_manifest['files'].items())
    print(json.dumps(dict(status='passed', checks=len(checks), manifest_files=len(files),
                         original_files_preserved=132, prior_correction_files_preserved=snapshot['correction']['file_count'],
                         new_observations=0), indent=2))


if __name__ == '__main__':
    main()
