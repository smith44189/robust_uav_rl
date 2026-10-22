"""Final read-only verification of evidence, then freeze this new stage."""
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

HERE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(name):return json.loads((HERE/name).read_text(encoding='utf-8-sig'))
def write(name,value):(HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def verify(base,mapping):
    for relative,expected in mapping.items():
        path=Path(relative)
        if not path.is_absolute():path=base/path
        assert path.is_file() and sha(path)==expected,str(path)
    return len(mapping)


def main():
    protected={}
    for folder in ['research_reset_2026-10-13','eta_policy_learning_2026-10-13',
                   'reward_regret_learning_screen_2026-10-13','orientation_validation_2026-10-14',
                   'nearcritical_validation_2026-10-14','adaptive_safety_validation_2026-10-14',
                   'geometry_certification_2026-10-14','calibration_robustness_2026-10-14',
                   'joint_regime_varying_q_2026-10-14']:
        base=HERE.parent/folder
        name='artifact_inventory_learning_screen_2026-10-13.json' if folder=='reward_regret_learning_screen_2026-10-13' else 'artifact_manifest.json'
        prior=json.loads((base/name).read_text(encoding='utf-8-sig'))
        protected[folder]=verify(base,prior['sha256'])
    assert sum(protected.values())==2500
    result=read('run_01/results.json');audit=read('audit_multidim_learning.json');analysis=read('analysis_summary.json')
    assert result['status']==analysis['status']=='completed' and audit['status']=='passed'
    assert verify(HERE,result['source_sha256'])==10
    assert verify(HERE/'run_01',read('run_01/artifact_manifest.json')['sha256'])==44
    assert result['source_hashes_unchanged']
    assert sha(HERE/'audit_multidim_learning.py')==audit['audit_source_sha256']
    assert result['actual_unique_row_observations']==analysis['actual_unique_row_observations']==audit['raw_informative_row_observations_fully_RNG_replayed']==35651584
    assert audit['runs']==analysis['runs']==20
    assert audit['checkpoints']==analysis['checkpoints']==76
    assert audit['model_cells']==76*64 and audit['candidate_certificates']==76*11
    assert audit['all_observed_CP_coverage_runs']==analysis['all_checkpoint_coverage_runs']==20
    assert result['groups_common_physical_prefix']==audit['common_prefix_groups']==analysis['common_final_prefix_groups']
    for method in ['scenario_robust','certified_selection']:
        own=result['method_own_first_stops'][method]
        assert own['charged_total_row_observations']==35651584
        assert own['population_joint_sufficient_success']==20
        assert audit['method_own_first_stops'][method]==own
    assert result['method_own_first_stops']['scenario_robust']['certified']==18
    assert result['method_own_first_stops']['scenario_robust']['censored']==2
    assert result['method_own_first_stops']['certified_selection']['certified']==20
    assert result['method_own_first_stops']['certified_selection']['censored']==0

    helper=read('multidim_interval_selftest.json');helper_review=read('peer_review_multidim_helper.json')
    assert helper['status']=='passed' and helper_review['status'].startswith('passed')
    assert not helper_review['material_blockers']
    verify(HERE,helper['source_hashes']);verify(HERE,helper_review['source_hashes'])
    for prefix,proof_name,review_name in [
        ('reduction','reduction_theorem.md','peer_review_reduction.json'),
        ('fixed_neighborhood','fixed_neighborhood_corollary.md','peer_review_fixed_neighborhood.json'),
    ]:
        checks=read(prefix+'_checks.json');review=read(review_name)
        assert checks['status']==review['status']=='passed' and not review['material_blockers']
        proof_hash=checks.get('proof_sha256',checks.get('note_sha256'))
        assert sha(HERE/proof_name)==proof_hash==review['proof_sha256']
        assert sha(HERE/(prefix+'_checks.py'))==checks['source_sha256']
        assert sha(HERE/(prefix+'_checks.json'))==review['checker_json_sha256']
        if 'prior_sources_unchanged' in checks:verify(HERE,checks['prior_sources_unchanged'])
    novelty=read('novelty_reduction_audit.json')
    assert sha(HERE/'novelty_reduction_audit.md')==novelty['markdown_sha256']
    for item in novelty['inputs']:assert sha(HERE/item['relative_path'])==item['sha256']
    assert sha(HERE/'run_01/results.json')==analysis['result_sha256']
    assert sha(HERE/'analyze_multidim.py')==analysis['analysis_source_sha256']
    verify(HERE,read('population_preflight.json')['source_sha256'])
    assert read('population_preflight.json')['environment_observations_generated']==0
    assert read('protocol_multidim_learning.json')['learner']==read('population_preflight.json')['configuration']['learner']

    review=read('final_report_review.json');report=next(HERE.glob('*_2026-10-15.md'))
    assert review['status']=='passed' and not review['material_blockers']
    assert sha(report)==review['report_sha256']
    links=[]
    for target in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8-sig')):
        if '://' in target or target.startswith('#'):continue
        assert (HERE/unquote(target.split('#',1)[0])).is_file(),target
        links.append(target)
    parsed=0
    for path in HERE.rglob('*.json'):
        if '__pycache__' not in path.parts:
            json.loads(path.read_text(encoding='utf-8-sig'));parsed+=1
    assert (HERE/'multidim_results.png').is_file() and (HERE/'multidim_results.svg').is_file()
    decision={
        'date':'2026-10-15','status':'theory_components_retained_submission_topic_not_confirmed',
        'report':report.name,'report_sha256':sha(report),
        'new_actual_observations':35651584,'unknown_transition_rows':2,
        'selected_joint_certificates':20,'scenario_joint_certificates':18,
        'scenario_censored_at_cap':2,'both_methods_population_joint_successes':20,
        'observed_per_method_query_charge':35651584,'query_savings_observed':False,
        'additional_cost_to_certify_censored_scenario_outputs_known':False,
        'physical_stream_cost_not_sum_of_method_charges':True,
        'algorithmic_performance_or_sample_superiority_established':False,
        'mathematical_findings':[
            'Known-model full safe regret admits an optimizer-level exact three-SOCP reduction.',
            'Critical and active-cap multiplier growth is standard shadow-price amplification.',
            'Two unknown rows independently vary reference occupancy and critical scalar.',
            'Every fixed positive ambient neighborhood admits the prior active-cap worst-case lower pair for small enough eta.',
            'At this critical P0, honesty over nearby normal alternatives and P0 performance require pointwise Omega(eta^-2) samples at fixed epsilon<=.02.',
        ],
        'information_promises_distinguished':True,
        'new_generic_adaptation_principle_or_exponent_claimed':False,
        'fixed_neighborhood_lower_automatically_applies_to_two_row_experiment':False,
        'independent_audit_checks':audit['recorded_checks'],
        'publication_novelty_established':False,
        'remaining_decision':'Determine whether the uniform geometry-to-statistics modulus without optimizer nondegeneracy is beyond a direct specialization of existing general results.',
        'empirical_extension_alone_promotes_submission_topic':False,
        'no_neural_GPU_UAV_training':True,
    }
    write('final_decision.json',decision)
    integrity={'date':'2026-10-15','status':'passed','protected_prior_manifest_entries':protected,
               'protected_prior_entries_checked':2500,'new_run_source_entries_checked':10,
               'new_run_manifest_entries_checked':44,'proof_review_source_hashes_match':True,
               'all_scientific_and_report_reviews_passed':True,'raw_observations_fully_independently_replayed':35651584,
               'independent_execution_audit_checks':audit['recorded_checks'],
               'own_stop_outputs_and_censored_costs_distinguished':True,
               'all_aggregate_numbers_agree':True,'local_report_links_checked':len(links),'local_report_links':links,
               'JSON_files_parsed':parsed,'UTF8_BOM_supported_in_read_only_parsing':True,
               'figure_visually_reviewed_by_root':True,'new_environment_observations_for_integrity':0,
               'report_sha256':sha(report),'publication_and_novelty_scope_not_overstated':True}
    write('final_integrity_check.json',integrity)
    paths=sorted(path for path in HERE.rglob('*') if path.is_file() and '__pycache__' not in path.parts and path!=HERE/'artifact_manifest.json')
    manifest={'date':'2026-10-15','files':len(paths),'scope':'New stage only; excludes caches and this manifest itself.',
              'sha256':{path.relative_to(HERE).as_posix():sha(path) for path in paths}}
    write('artifact_manifest.json',manifest);assert verify(HERE,manifest['sha256'])==len(paths)
    print(json.dumps({'status':'passed','prior_entries':2500,'new_stage_entries':len(paths),'actual_queries':35651584,'report':report.name},ensure_ascii=False))


if __name__=='__main__':main()
