"""Verify immutable dependencies and freeze only this stage's new artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def write(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def verify_hashes(base, mapping):
    for relative, expected in mapping.items():
        path = Path(relative)
        if not path.is_absolute():
            path = base / path
        assert path.is_file(), str(path)
        assert digest(path) == expected, str(path)
    return len(mapping)


def main():
    report = next(HERE.glob('*_2026-10-15.md'))
    protected = {}
    for folder in [
        'eta_policy_learning_2026-10-13', 'research_reset_2026-10-13',
        'reward_regret_learning_screen_2026-10-13', 'orientation_validation_2026-10-14',
        'nearcritical_validation_2026-10-14', 'adaptive_safety_validation_2026-10-14',
        'geometry_certification_2026-10-14', 'calibration_robustness_2026-10-14',
    ]:
        base = HERE.parent / folder
        name = 'artifact_inventory_learning_screen_2026-10-13.json' if folder == 'reward_regret_learning_screen_2026-10-13' else 'artifact_manifest.json'
        inventory = json.loads((base / name).read_text(encoding='utf-8'))
        protected[folder] = verify_hashes(base, inventory['sha256'])
    assert sum(protected.values()) == 2416

    result = read('run_01/results.json')
    audit = read('audit_varying_q_learning.json')
    analysis = read('analysis_summary.json')
    proof = read('anisotropic_transfer_checks.json')
    helper = read('interval_utilities_selftest.json')
    theory_review = read('peer_review_joint_regime.json')
    reference = read('reference_anchor_rate_map_checks.json')
    reference_review = read('review_reference_anchor_rate_map.json')
    report_review = read('final_report_review.json')
    assert result['status'] == analysis['status'] == 'completed'
    for reviewed in [audit, proof, helper, theory_review, reference, reference_review, report_review]:
        assert reviewed['status'] == 'passed'
        assert not reviewed.get('material_blockers', [])
    source_entries = verify_hashes(HERE, result['source_sha256'])
    assert source_entries == 10 and result['source_hashes_unchanged']
    run_entries = verify_hashes(HERE / 'run_01', read('run_01/artifact_manifest.json')['sha256'])
    assert run_entries == 52
    assert digest(HERE / 'anisotropic_transfer.md') == proof['proof_sha256'] == theory_review['proof_sha256']
    assert digest(HERE / 'anisotropic_transfer_checks.py') == proof['source_sha256']
    assert digest(HERE / 'audit_varying_q_learning.py') == audit['audit_source_sha256']
    verify_hashes(HERE, helper['source_sha256'])
    verify_hashes(HERE, read('population_preflight.json')['source_sha256'])
    verify_hashes(HERE, reference['prior_sources_unchanged'])
    assert digest(HERE / 'reference_anchor_rate_map.md') == reference['note_sha256'] == reference_review['proof_sha256']
    assert digest(report) == report_review['report_sha256']
    verify_hashes(HERE, report_review['source_sha256'])
    assert digest(HERE / 'run_01/results.json') == analysis['source_sha256']
    assert digest(HERE / 'analyze_varying_q.py') == analysis['analysis_source_sha256']
    replay = read('reference_anchor_rate_map_checks_provenance.json')
    assert replay['status'] == 'passed' and replay['recomputed_payload_exactly_matches_original']
    assert digest(HERE / 'reference_anchor_rate_map_checks.py') == replay['source_sha256']
    assert digest(HERE / 'reference_anchor_rate_map_checks.json') == replay['original_result_sha256']
    verify_hashes(HERE, replay['prior_sources_unchanged'])

    assert result['actual_unique_transitions'] == audit['raw_informative_row_observations_fully_RNG_replayed'] == analysis['actual_unique_informative_row_observations'] == 10719232
    assert audit['runs'] == audit['first_joint_certificate_stops'] == 24
    assert audit['all_observed_CP_coverage_runs'] == analysis['all_observed_confidence_coverage_runs'] == 23
    assert [(row['method'], row['finite_joint_certified'], row['population_joint_sufficient_success']) for row in result['final_groups']] == [(row['method'], row['finite_joint_certified'], row['population_joint_sufficient_success']) for row in analysis['final_groups']]
    assert not analysis['algorithm_performance_superiority_established']
    local_links = []
    for target in re.findall(r'\]\(([^)]+)\)', report.read_text(encoding='utf-8')):
        if '://' in target or target.startswith('#'):
            continue
        path = HERE / unquote(target.split('#', 1)[0])
        assert path.is_file(), target
        local_links.append(target)
    parsed_json = 0
    for path in HERE.rglob('*.json'):
        if '__pycache__' not in path.parts:
            json.loads(path.read_text(encoding='utf-8'))
            parsed_json += 1
    assert (HERE / 'varying_q_results.png').is_file() and (HERE / 'varying_q_results.svg').is_file()
    decision = {
        'date': '2026-10-15', 'status': 'concrete_theory_candidate_retained',
        'report': report.name, 'report_sha256': digest(report),
        'completed': [
            'Same-eta anisotropic actual-deployment transfer including varying q and normalization.',
            'Narrow same-family normal lower bound in an explicit small joint eta-epsilon regime.',
            'Standard reference-anchor upper and conditional three-regime rate map.',
            'Fresh one-parameter varying-q learning experiment with continuous full-comparator certification.',
            'Independent mathematical review, complete raw-data/LP audit and final report review.',
        ],
        'research_question': 'How transition geometry amplifies model error in same-eta safe full robust-value-regret learning with correlated reward proxies.',
        'normalized_eta_epsilon_experiment': [0.003, 0.02],
        'new_actual_environment_queries': 10719232,
        'selected_joint_certificates_and_population_confirmed_success': [24, 24],
        'scenario_joint_certificates_and_population_confirmed_success': [16, 24],
        'observed_all_checkpoint_confidence_coverage': [23, 24],
        'algorithm_superiority_or_baseline_cost_gain_claimed': False,
        'publication_novelty_established': False,
        'complete_general_minimax_classification_established': False,
        'generic_efficient_unknown_MDP_algorithm_established': False,
        'tiny_lower_bound_regime_matches_experiment': False,
        'no_neural_GPU_UAV_training_in_this_stage': True,
        'next_decision_work': [
            'Test whether the comparator-specific modulus is a direct corollary of broader existing sensitivity/learning results.',
            'Assess computable certificates with multiple unknown transition coordinates and changing q.',
            'If claiming sample efficiency, independently measure first joint stopping for the direct robust baseline.',
        ],
    }
    write('final_decision.json', decision)
    integrity = {
        'date': '2026-10-15', 'status': 'passed',
        'protected_prior_manifest_entries': protected,
        'protected_prior_entries_checked': sum(protected.values()),
        'frozen_experiment_source_entries_checked': source_entries,
        'frozen_run_manifest_entries_checked': run_entries,
        'proof_and_report_review_hashes_match': True,
        'proof_and_helper_source_hashes_match': True,
        'independent_audit_status': audit['status'],
        'independent_audit_recorded_checks': audit['recorded_checks'],
        'additional_environment_queries_for_this_integrity_check': 0,
        'actual_raw_observations': 10719232,
        'all_first_joint_stops_verified': 24,
        'observed_confidence_miss_disclosed': True,
        'all_aggregate_counts_match': True,
        'local_report_links_checked': len(local_links),
        'local_report_links': local_links,
        'existing_json_files_parsed': parsed_json,
        'figure_visually_reviewed_by_root': True,
        'report_sha256': digest(report),
        'shared_helper_and_float64_limits_retained': True,
        'no_algorithm_superiority_or_publication_readiness_claim': True,
    }
    write('final_integrity_check.json', integrity)
    files = sorted(path for path in HERE.rglob('*') if path.is_file() and '__pycache__' not in path.parts and path != HERE / 'artifact_manifest.json')
    manifest = {'date': '2026-10-15', 'files': len(files), 'scope': 'New stage only; excludes bytecode and this manifest itself.', 'sha256': {path.relative_to(HERE).as_posix(): digest(path) for path in files}}
    write('artifact_manifest.json', manifest)
    assert verify_hashes(HERE, manifest['sha256']) == len(files)
    print(json.dumps({'status': 'passed', 'prior_entries': sum(protected.values()), 'new_stage_entries': len(files), 'queries': 10719232, 'report': report.name}, ensure_ascii=False))


if __name__ == '__main__':
    main()
