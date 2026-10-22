"""Finalize the external-review response and its analytic supplements."""
from pathlib import Path
import hashlib
import json
import re
import sys

sys.dont_write_bytecode = True
from verify_criterion_review import source_snapshot

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def main():
    results = read(ROOT / 'verification_results.json')
    sources = read(ROOT / 'source_snapshot_before.json')
    literature = read(ROOT / 'literature_check.json')
    checks = {}
    def check(name, test):
        checks[name] = bool(test)
        assert test, name

    check('verification_passed', results['status'] == 'passed')
    check('cited_local_documents_hash_size_mtime_and_parent_mtime_preserved', source_snapshot() == sources)
    check('no_environment_observations_or_original_module_imports', results['new_environment_observations'] == 0
          and not results['original_experiment_modules_imported'])
    check('same_bandit_full_policy_LPs26', results['independent_full_policy_LP_solves'] == 26)
    check('exact_equal_optima_at12_over13', results['exact_optimum_coincidence_h'] == '12/13'
          and results['h_extension_table'][3]['robust_optimal_t'] == results['h_extension_table'][3]['common_optimal_t']
          and results['h_extension_table'][3]['relative_excess_percent'] == 0.)
    check('gap_increases_again_after_coincidence', results['h_extension_table'][5]['relative_excess_percent']
          > results['h_extension_table'][4]['relative_excess_percent'] > 0)
    positive = results['positive_eta_price_counterexample']
    check('positive_eta_counterexample_with_nontrivial_safe_interval', positive['eta'] == .02
          and positive['safe_interval'][0] < 0 < positive['safe_interval'][1]
          and positive['safe_common_optimum'] > positive['endpoint_only_safe_optimum']
          > positive['high_endpoint_safe_value'] > positive['unrestricted_common_optimum'])
    family = results['quantitative_ratio_family']
    check('fixed_positive_eta_six_member_ratio_family', len(family) == 6
          and all(x['fixed_eta'] == .01 and x['V_h'] > 0 and x['robust_optimal_t'] == .5 for x in family)
          and family[0]['ratio'] > 24 and family[-1]['ratio'] > 240000)
    check('absolute_gap_finite_limit_explicit', results['family_limits']['additive_excess'] == '12/(25*sqrt(2))')
    check('support_dual_all_regimes_checked', sum(results['strip_dual_200_cases']['regimes'].values()) == 200
          and set(results['strip_dual_200_cases']['regimes']) == {'low', 'high', 'interior'})
    check('five_primary_passage_checks_not_priority_certification', len(literature['sources']) == 5
          and literature['status'] == 'checked_primary_passages' and not literature['priority_certification'])
    documents = sorted(ROOT.glob('*.md'))
    check('review_and_proof_documents_present', len(documents) == 2)
    unresolved = []
    for path in documents:
        text = path.read_text(encoding='utf-8')
        check(path.name + '_utf8', '\ufffd' not in text)
        for link in re.findall(r'\]\(([^)]+)\)', text):
            if link.startswith(('http://', 'https://', '#')) or link in ['artifact_manifest.json', 'final_integrity_check.json']:
                continue
            if not (ROOT / link).is_file():
                unresolved.append((path.name, link))
    check('local_document_links_resolve', not unresolved)
    write(ROOT / 'final_integrity_check.json', dict(status='passed', date='2026-10-16', checks=checks,
        protected_document_count=len(sources['files']), protected_source_directories=3,
        same_bandit_LPs=26, new_environment_observations=0,
        scope='External-review response, analytic counterexample extensions, and primary-source scope checks.',
        no_replication_claim_for_external_random_MDP_checks=True,
        independent_ellipsoid_or_hardness_reaudit=False,
        publication_priority_or_venue_acceptance_certified=False,
        documents={p.name: sha(p) for p in documents}))
    files = {}
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and p.name != 'artifact_manifest.json' and '__pycache__' not in p.parts:
            files[p.relative_to(ROOT).as_posix()] = dict(size=p.stat().st_size, sha256=sha(p))
    write(ROOT / 'artifact_manifest.json', dict(status='frozen_review', date='2026-10-16', files=files,
          excludes=['artifact_manifest.json (self reference)', '__pycache__']))
    manifest = read(ROOT / 'artifact_manifest.json')
    assert all(sha(ROOT / p) == entry['sha256'] for p, entry in manifest['files'].items())
    print(json.dumps(dict(status='passed', checks=len(checks), protected_documents=len(sources['files']),
                         manifest_files=len(files), same_bandit_LPs=26, new_observations=0), indent=2))


if __name__ == '__main__':
    main()
