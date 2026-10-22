"""Verify protected artifacts and freeze only the new completed stage."""
from pathlib import Path
import datetime
import gzip
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
REPORT = HERE / '기하조건_유한표본_안전성과_성능인증_2026-10-14.md'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def verify_hashes(base, mapping):
    for rel, expected in mapping.items():
        actual = sha(base / rel)
        if actual != expected:
            raise AssertionError(f'Protected artifact changed: {base / rel}')
    return len(mapping)


def main():
    if (HERE / 'artifact_manifest.json').exists():
        raise RuntimeError('Stage already frozen; use a separate addendum for subsequent work.')
    priors = [
        ('eta_policy_learning_2026-10-13', 'artifact_manifest.json'),
        ('research_reset_2026-10-13', 'artifact_manifest.json'),
        ('reward_regret_learning_screen_2026-10-13', 'artifact_inventory_learning_screen_2026-10-13.json'),
        ('orientation_validation_2026-10-14', 'artifact_manifest.json'),
        ('nearcritical_validation_2026-10-14', 'artifact_manifest.json'),
        ('adaptive_safety_validation_2026-10-14', 'artifact_manifest.json'),
    ]
    protected = {}
    for name, manifest_name in priors:
        base = HERE.parent / name
        protected[name] = verify_hashes(base, read(base / manifest_name)['sha256'])
    run = read(HERE / 'run_01/results.json')
    run_count = verify_hashes(HERE / 'run_01', read(HERE / 'run_01/artifact_manifest.json')['sha256'])
    sources = verify_hashes(HERE, run['source_sha256'])
    audit = read(HERE / 'audit_structured_learning.json')
    assert audit['status'] == 'passed'
    assert audit['audit_source_sha256'] == sha(HERE / 'audit_structured_learning.py')
    assert audit['actual_generated_observations_fully_RNG_replayed'] == run['actual_unique_transitions'] == 5242880
    assert audit['first_joint_certificate_stops'] == len(run['stops']) == 40
    assert all(s['final_row_budget'] == 32768 for s in run['stops'])
    proof = read(HERE / 'geometry_safe_transfer_checks.json')
    assert proof['status'] == 'passed'
    assert proof['source_sha256'] == sha(HERE / 'geometry_safe_transfer_checks.py')
    assert proof['proof_sha256'] == sha(HERE / 'geometry_safe_transfer.md')
    helper = read(HERE / 'geometry_validation_helpers_selftest.json')
    assert helper['status'] == 'passed'
    verify_hashes(HERE, helper['source_sha256'])
    for item in read(HERE / 'peer_review_geometry.json')['reviewed_documents']:
        assert sha(HERE / item['file']) == item['sha256']
    summary = read(HERE / 'analysis_summary.json')
    assert summary['run_sha256'] == sha(HERE / 'run_01/results.json')
    pop = read(HERE / 'population_diagnostics.json')
    assert pop['source_sha256'] == sha(HERE / 'population_diagnostics.py')
    assert pop['frozen_population_reference_sha256'] == sha(HERE / 'run_01/population_comparator_enclosures.json')
    for p, expected in read(HERE / 'contribution_scope_review.json')['readonly_source_hashes'].items():
        assert sha(Path(p)) == expected
    report_review = read(HERE / 'report_review.json')
    assert report_review['report_sha256'] == sha(REPORT)
    assert report_review['material_blockers'] == []

    decision = {
        'date': '2026-10-14',
        'decision': 'Retain a specific conditional theory candidate; do not promote an adaptive-selection algorithm or a publication-ready claim.',
        'question': 'How does transition geometry change the cost of safe policy learning with a correlated reward proxy, relative to the SAME full eta-safe regret optimum?',
        'completed': ['Mixed actual-deployment safety transfer with varying q in a known exact fixed-critical class.',
                      'Safety-tightening cost and full-comparator transfer; conditional sufficient eta^-1 + epsilon^-2 dependence.',
                      'Useful non-asymptotic model-confidence certificates in the known fixed-q orientation family.',
                      'New observations with actual first-certificate stopping and independent raw-data/dual audit.'],
        'finite_certificate_runs': 40, 'actual_unique_transitions': run['actual_unique_transitions'],
        'also_certified_simple_half_baseline_runs': 40,
        'method_superiority_established': False, 'general_varying_q_algorithm_implemented': False,
        'joint_eta_epsilon_minimax_optimality_established': False, 'publication_novelty_established': False,
        'public_class_membership_and_solver_conditions_are_essential': True,
        'general_conservative_constants_are_not_practically_useful': True,
        'next_gates': ['Same-setting sensitivity to imperfect critical-class structure.',
                       'Computable class confidence and full-optimum certificates when q varies.',
                       'Closest-prior equivalence check and matched-cost class-constrained robust-optimization baseline.'],
        'new_stage_report': REPORT.name,
    }
    write(HERE / 'final_decision.json', decision)
    parsed = 0
    for p in HERE.rglob('*.json'):
        if '__pycache__' not in p.parts:
            read(p)
            parsed += 1
    compressed = 0
    for p in (HERE / 'run_01/cases').glob('*.json.gz'):
        with gzip.open(p, 'rt', encoding='utf-8') as stream:
            json.load(stream)
        compressed += 1
    links = []
    for target in re.findall(r'\]\(([^)]+)\)', REPORT.read_text(encoding='utf-8')):
        if target.startswith(('http://', 'https://')):
            continue
        p = (HERE / target).resolve()
        if target in ['final_integrity_check.json', 'artifact_manifest.json']:
            continue
        assert p.is_file(), f'Missing report link: {target}'
        links.append(target)
    integrity = {
        'date': '2026-10-14', 'status': 'passed',
        'checked_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'protected_prior_files': protected, 'protected_prior_total': sum(protected.values()),
        'current_run_manifest_files': run_count, 'frozen_run_source_files': sources,
        'all_recorded_hashes_unchanged': True, 'parsed_json_artifacts': parsed,
        'parsed_compressed_case_artifacts': compressed, 'existing_report_local_links_checked': len(links),
        'independent_run_checks': audit['recorded_checks'], 'new_research_observations': run['actual_unique_transitions'],
        'additional_observations_in_finalization': 0,
        'general_conditional_theorem_and_structured_direct_certificate_not_conflated': True,
        'simple_half_baseline_tie_preserved': True,
    }
    write(HERE / 'final_integrity_check.json', integrity)
    files = sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name != 'artifact_manifest.json')
    # Include the run's own manifest: only this stage's top manifest excludes itself.
    nested_manifest = HERE / 'run_01/artifact_manifest.json'
    if nested_manifest not in files:
        files.append(nested_manifest)
        files.sort()
    manifest = {
        'date': '2026-10-14', 'files': len(files),
        'scope': 'Completed conditional geometry theorem and known-family finite certification; no generic practical algorithm, baseline dominance, minimax-optimality or publication-novelty claim.',
        'sha256': {p.relative_to(HERE).as_posix(): sha(p) for p in files},
    }
    write(HERE / 'artifact_manifest.json', manifest)
    verify_hashes(HERE, manifest['sha256'])
    assert (HERE / 'artifact_manifest.json').is_file() and (HERE / 'final_integrity_check.json').is_file()
    print(json.dumps({'status': 'passed', 'files': manifest['files'], 'prior_files': sum(protected.values()),
                      'run_files': run_count, 'raw_observations': run['actual_unique_transitions'],
                      'audit_checks': audit['recorded_checks']}, indent=2))


if __name__ == '__main__':
    main()
