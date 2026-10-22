"""Verify frozen inputs and seal this completed, conditional research stage."""
from __future__ import annotations
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
SEARCH = HERE.parent


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def verify_hashes(folder: Path, mapping: dict) -> int:
    for rel, expected in mapping.items():
        target = folder / rel
        assert target.is_file(), ('missing', target)
        assert sha(target) == expected, ('changed', target)
    return len(mapping)


def main():
    protected = {}
    for folder, inventory in [
        ('eta_policy_learning_2026-10-13', 'artifact_manifest.json'),
        ('research_reset_2026-10-13', 'artifact_manifest.json'),
        ('reward_regret_learning_screen_2026-10-13', 'artifact_inventory_learning_screen_2026-10-13.json'),
    ]:
        base = SEARCH / folder
        protected[folder] = verify_hashes(base, read(base / inventory)['sha256'])

    run = HERE / 'run_01'
    run_files = verify_hashes(run, read(run / 'artifact_manifest.json')['sha256'])
    result = read(run / 'results.json')
    assert result['status'] == 'completed' and result['source_hashes_unchanged']
    learner_sources = verify_hashes(HERE, result['source_sha256'])
    assert result['actual_generated_transitions'] == 811761920
    assert result['logical_shared_method_charges'] == 2435285760
    assert result['neural_training_updates'] == 0

    source_records = {}
    for name in ['perturbation_classification.json', 'same_origin_perturbation_demo.json',
                 'critical_class_full_regret.json', 'audit_max_ray_confirmation.json']:
        evidence = read(HERE / name)
        assert evidence['status'] == 'passed'
        source_records[name] = verify_hashes(HERE, evidence['sources'])

    lower = read(HERE / 'orientation_minimax_lower_bound.json')
    assert lower['status'] == 'passed'
    assert sha(HERE / 'orientation_minimax_lower_bound.py') == lower['source_sha256']
    assert sha(HERE / 'orientation_minimax_lower_bound.md') == lower['proof_sha256']
    erratum = read(HERE / 'review_erratum.json')
    verify_hashes(HERE, erratum['protected_original_sha256'])
    assert sha(HERE / 'orientation_minimax_lower_bound_reviewed.md') == erratum['reviewed_sha256']
    before = (HERE / 'orientation_minimax_lower_bound.md').read_text(encoding='utf-8')
    after = (HERE / 'orientation_minimax_lower_bound_reviewed.md').read_text(encoding='utf-8')
    change = erratum['change']
    assert before.replace(change['old'], change['new'], 1) == after
    preflight = read(HERE / 'preflight_max_ray.json')
    assert preflight['status'] == 'passed'
    assert sha(HERE / 'max_ray_core.py') == preflight['source_sha256']

    audit = read(HERE / 'audit_max_ray_confirmation.json')
    assert audit['all_run_manifest_hashes_match']
    assert audit['learned_joint_sufficient_successes'] == 480
    assert audit['learned_observed_runwise_CI_events'] == 160
    assert not audit['learned_actual_safety_or_sufficient_bound_failures']
    assert audit['maximum_proven_population_error_regret_excess_upper'] < .005
    assert audit['additional_research_transition_queries'] == 0

    report = next(HERE.glob('*2026-10-14.md'))
    prose = report.read_text(encoding='utf-8')
    links = []
    for match in re.finditer(r'!?\[[^\]]*\]\(([^)]+)\)', prose):
        rel = unquote(match.group(1)).strip('<>')
        if rel.startswith(('https://', 'http://')):
            continue
        target = report.parent / rel.split('#', 1)[0]
        assert target.is_file(), ('broken_report_link', rel)
        links.append(rel)
    parsed_json = 0
    for path in HERE.rglob('*.json'):
        read(path)
        parsed_json += 1

    review = {
        'client_date': '2026-10-14',
        'report_sha256': sha(report),
        'general_full_regret_proof_sha256': sha(HERE / 'critical_class_full_regret.md'),
        'general_full_regret_independent_read': {
            'reviewer': '/root/hinf_evidence', 'status': 'passed_no_material_error',
            'coverage': ['floor bootstrap', 'facet ties', 'true-model policy deployment',
                         'full-regret comparator', 'concentration', 'bounded reward scaling'],
        },
        'report_scope_independent_read': {
            'reviewer': '/root/literature', 'status': 'passed_no_blocking_scope_error',
            'new_search_or_sampling': False,
        },
        'review_is_not_formal_machine_checked_proof': True,
    }
    write(HERE / 'final_review.json', review)

    decision = {
        'client_date': '2026-10-14',
        'stage_status': 'completed',
        'research_status': 'one_conditional_theory_topic_retained_with_core_results',
        'question': 'How does transition uncertainty geometry change the cost of safe policy learning from a correlated reward proxy?',
        'new_results': [
            'All-stationary-output lower bound Omega(eta^-1 log(1/delta)) matches the orientation-family upper dependence at fixed epsilon in the common small-eta range.',
            'General finite discounted critical classes admit an explicit full-regret sufficient upper with unknown and varying q(P), using an unconstrained empirical model.',
            'Same-origin genuine-MDP constructions distinguish first-order critical-value drift from second-order orientation deployment loss.',
            'Fresh maximum-ray learning data: all480checkpoints meet actual safety and a proved sufficient regret bound below0.005.',
        ],
        'assumptions': [
            'Known raw proxy and reference policy; robust-value regret is not same-hidden-reward regret.',
            'True class has a common known critical correlation; this promise is not inferred from data.',
            'Public positive occupancy and proxy variance floors, nondegenerate critical geometry, fixed finite dimensions and discount.',
            'Generative row queries and stationary stochastic final policies; no claim for online history-dependent final controllers.',
        ],
        'remaining_research': [
            'Determine useful relaxations of exact critical calibration while retaining its first-order drift term.',
            'Test actual learning beyond the one-angle orientation family.',
            'Compare the exact theorem against closest primary work and sharpen dimension/discount/epsilon constants.',
        ],
        'publication_novelty_or_acceptance_established': False,
        'generic_critical_class_learning_experiment_completed': False,
        'exact_eta_safe_optimal_values_numerically_computed': False,
        'neural_training_or_gpu_run': False,
        'report': report.name,
        'actual_unique_research_transitions': result['actual_generated_transitions'],
        'logical_three_shared_method_charges': result['logical_shared_method_charges'],
    }
    write(HERE / 'final_decision.json', decision)
    integrity = {
        'client_date': '2026-10-14', 'status': 'passed',
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'protected_prior_manifest_files': protected,
        'current_run_manifest_files': run_files,
        'learner_source_hashes': learner_sources,
        'proof_and_audit_source_records': source_records,
        'all_protected_and_recorded_hashes_unchanged': True,
        'reviewed_lower_bound_is_only_one_scope_sentence_change': True,
        'report_local_links_checked': len(links),
        'json_artifacts_parsed_before_sealing': parsed_json,
        'additional_environment_samples_from_finalization': 0,
        'fresh_learning_checkpoints': 480,
        'case_seed_runs': 160,
        'checkpoint_successes_are_not_480_independent_trials': True,
        'performance_uses_proved_sufficient_bound_not_exact_optimum': True,
    }
    write(HERE / 'final_integrity_check.json', integrity)
    artifacts = sorted(p for p in HERE.rglob('*') if p.is_file()
                       and '__pycache__' not in p.parts and p != HERE / 'artifact_manifest.json')
    mapping = {p.relative_to(HERE).as_posix(): sha(p) for p in artifacts}
    write(HERE / 'artifact_manifest.json', {
        'client_date': '2026-10-14', 'files': len(mapping),
        'scope': 'Completed conditional theory-and-confirmation stage; not a publication-ready or general neural-RL claim.',
        'sha256': mapping,
    })
    assert verify_hashes(HERE, read(HERE / 'artifact_manifest.json')['sha256']) == len(mapping)
    print(json.dumps({'status': 'passed', 'sealed_files': len(mapping),
                      'protected_prior_files': protected, 'run_files': run_files,
                      'report_links': len(links)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
