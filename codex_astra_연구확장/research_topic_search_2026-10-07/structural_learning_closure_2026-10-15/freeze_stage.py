"""Verify the mathematical closure and preserve all previous frozen stages."""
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
                   'joint_regime_varying_q_2026-10-14','novelty_generalization_2026-10-15']:
        base=HERE.parent/folder
        name='artifact_inventory_learning_screen_2026-10-13.json' if folder=='reward_regret_learning_screen_2026-10-13' else 'artifact_manifest.json'
        inventory=json.loads((base/name).read_text(encoding='utf-8-sig'))
        protected[folder]=verify(base,inventory['sha256'])
    assert len(protected)==10 and sum(protected.values())==2578
    abstract=read('abstract_modulus_reduction_checks.json')
    structural=read('structural_information_gap_checks.json')
    assert abstract['status']==structural['status']=='passed'
    assert abstract['checks']==97308 and structural['checks']==175503
    assert abstract['environment_transition_queries']==structural['new_environment_observations']==0
    assert not structural['new_training']
    verify(HERE,abstract['sources']);verify(HERE,abstract['frozen_proofs_read_and_unchanged'])
    verify(HERE,structural['input_sha256'])
    assert sha(HERE/'structural_information_gap.md')==structural['note_sha256']
    assert sha(HERE/'structural_information_gap_checks.py')==structural['source_sha256']
    for name,proof in [('peer_review_abstract.json','abstract_modulus_reduction.md'),
                       ('peer_review_structural_gap.json','structural_information_gap.md'),
                       ('peer_review_structural_information.json','structural_information_gap.md')]:
        review=read(name)
        assert review['status']=='passed' and not review['material_blockers']
        assert sha(HERE/proof)==review['proof_sha256']
    independent=read('peer_review_structural_gap.json')
    assert sha(HERE/'structural_information_gap_checks.py')==independent['companion_source_sha256']
    assert independent['independent_algebra_checks']==899
    assert independent['companion_independently_rerun'] is False
    prior=read('structural_gap_prior_audit.json')
    assert prior['status']=='completed_scoped_primary_audit'
    assert sha(HERE/'structural_gap_prior_audit.md')==prior['markdown_sha256']
    inputs=prior['inputs']
    if isinstance(inputs,dict):verify(HERE,inputs)
    else:
        for item in inputs:
            relative=item.get('relative_path',item.get('path'))
            assert sha(HERE/relative)==item['sha256']
    report=next(HERE.glob('*_2026-10-15.md'))
    review=read('final_report_review.json')
    assert review['status']=='passed' and not review['material_blockers']
    assert sha(report)==review['report_sha256']
    links=[]
    for target in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8-sig')):
        if '://' in target or target.startswith('#'):continue
        assert (HERE/unquote(target.split('#',1)[0])).is_file(),target
        links.append(target)
    count=0
    for path in HERE.rglob('*.json'):
        if '__pycache__' not in path.parts:
            json.loads(path.read_text(encoding='utf-8-sig'));count+=1
    example=structural['sample_bound_examples'][0]
    assert example['normalized_eta']==.001 and example['normalized_epsilon']==.02
    assert example['total_sufficient_samples']==2064417960428
    decision={
        'date':'2026-10-15','status':'no_go_as_current_three_month_primary_submission_topic',
        'decision_type':'Research allocation judgment from inspected evidence, not a theorem that publication is impossible.',
        'report':report.name,'report_sha256':sha(report),
        'new_environment_observations':0,'new_training':False,
        'mathematics_verified':True,'known_class_projection_oracle_removed_in_declared_family':True,
        'finite_global_nominal_solver_supplied':True,
        'expected_not_just_high_probability_pointwise_bound':True,
        'known_critical_family_sufficient_rate':'O((1+eta^-1+epsilon^-2) log(2/delta))',
        'honest_rectangle_P0_expected_rate':'eta^-2+eta^-1*epsilon^-2 up to declared confidence and accuracy logarithms',
        'honest_matching_scope':{'states':2,'actions':2,'gamma':.8,'q':.25,'theta_range':[-.08,.08],
                                 'phi_range':[0,.01],'true_instance':[0,0],'normalized_eta_max':1e-6,
                                 'normalized_epsilon_max':.02,'delta_max':.25,'stationary_stochastic_outputs':True},
        'new_generic_adaptation_or_information_principle_claimed':False,
        'all_problem_specific_results_already_present_in_prior_paper_claimed':False,
        'all_MDP_or_efficient_runtime_classification_claimed':False,
        'conservative_known_class_budget_example':{**example,'delta':.05,'generated_observations':0,
                                                  'not_a_lower_bound_or_actual_requirement':True},
        'reasons_for_no_go':[
            'Optimizer-free Taylor/error-bound/anchor reduction does not provide a new generic upper principle.',
            'Unknown-misspecification honesty/adaptation obstruction has direct prior art.',
            'Sharp closure is restricted to one small declared family and one favorable true instance.',
            'Existing frozen experiments established neither actual-performance nor observed-query superiority over the direct robust baseline.',
            'Finite grid and conservative constants do not establish practical computational or sample efficiency.',
        ],
        'preserve_as':'Verified problem-specific geometry, statistical characterization and limitation results.',
        'next_research_allocation':'Screen a different core question against its closest theorem and a falsification test before scaling experiments.',
        'primary_literature_priority_exhaustively_resolved':False,
    }
    write('final_decision.json',decision)
    integrity={'date':'2026-10-15','status':'passed','protected_prior_manifests':protected,
               'protected_prior_files_checked':2578,'protected_prior_stages':10,
               'abstract_checks':97308,'structural_checks':175503,
               'separate_independent_algebra_checks':899,'producer_checks_not_relabelled_as_independent_rerun':True,
               'new_environment_observations':0,'new_training':False,
               'all_proof_checker_review_hashes_match':True,'all_prior_literature_input_hashes_match':True,
               'all_local_report_links_exist':True,'local_report_links':links,'JSON_files_parsed':count,
               'report_sha256':sha(report),'publication_allocation_judgment_distinguished_from_mathematical_proof':True,
               'expected_complexity_and_pointwise_scope_retained':True}
    write('final_integrity_check.json',integrity)
    files=sorted(path for path in HERE.rglob('*') if path.is_file() and '__pycache__' not in path.parts and path!=HERE/'artifact_manifest.json')
    manifest={'date':'2026-10-15','files':len(files),'scope':'New theoretical-closure stage; excludes caches and this manifest.',
              'sha256':{path.relative_to(HERE).as_posix():sha(path) for path in files}}
    write('artifact_manifest.json',manifest);assert verify(HERE,manifest['sha256'])==len(files)
    print(json.dumps({'status':'passed','protected_prior_files':2578,'new_stage_files':len(files),
                      'new_environment_observations':0,'decision':decision['status'],'report':report.name},ensure_ascii=False))


if __name__=='__main__':main()
