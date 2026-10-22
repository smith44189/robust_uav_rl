"""Verify the completed calibration stage and preserve all frozen predecessors."""
from pathlib import Path
import datetime,gzip,hashlib,json,re

HERE=Path(__file__).resolve().parent
REPORT=HERE/'구조오차_안전학습과_전이방향별_표본복잡도_검증결과_2026-10-14.md'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def verify(base,hashes):
    for name,expected in hashes.items():
        assert sha(base/name)==expected,f'Changed protected artifact: {base/name}'
    return len(hashes)


def main():
    if (HERE/'artifact_manifest.json').exists():
        raise RuntimeError('Already frozen; future work belongs in a new addendum.')
    previous=[('eta_policy_learning_2026-10-13','artifact_manifest.json'),
              ('research_reset_2026-10-13','artifact_manifest.json'),
              ('reward_regret_learning_screen_2026-10-13','artifact_inventory_learning_screen_2026-10-13.json'),
              ('orientation_validation_2026-10-14','artifact_manifest.json'),
              ('nearcritical_validation_2026-10-14','artifact_manifest.json'),
              ('adaptive_safety_validation_2026-10-14','artifact_manifest.json'),
              ('geometry_certification_2026-10-14','artifact_manifest.json')]
    protected={}
    for name,manifest in previous:
        base=HERE.parent/name
        protected[name]=verify(base,read(base/manifest)['sha256'])
    r=read(HERE/'run_01/results.json')
    run_files=verify(HERE/'run_01',read(HERE/'run_01/artifact_manifest.json')['sha256'])
    source_files=verify(HERE,r['source_sha256'])
    audit=read(HERE/'audit_calibration_learning.json')
    assert audit['status']=='passed'
    assert audit['audit_source_sha256']==sha(HERE/'audit_calibration_learning.py')
    assert audit['actual_generated_observations_fully_RNG_replayed']==r['actual_unique_transitions']==114819072
    assert audit['case_seed_runs']==48 and audit['first_valid_joint_stops']==25
    assert audit['recorded_checks']==3262533
    assert audit['checkpoints']==len(r['rows'])//len(r['protocol']['methods'])==156
    assert sum(x['stopped_from_valid_joint_certificate'] for x in r['stops'])==25
    for prefix in ['nearcritical_same_optimum','normal_hard_pair_same_family']:
        checked=read(HERE/(prefix+'_checks.json'))
        assert checked['status']=='passed'
        assert checked['source_sha256']==sha(HERE/(prefix+'_checks.py'))
        assert checked['proof_sha256']==sha(HERE/(prefix+'.md'))
        assert checked['environment_observations_generated']==0
    helper=read(HERE/'calibration_interval_helpers_selftest.json')
    assert helper['status']=='passed'
    verify(HERE,helper['source_sha256'])
    peer=read(HERE/'peer_review_calibration.json')
    assert peer['material_blockers']==[] and peer['status'].startswith('passed')
    for key in ['upper_document','lower_document']:
        assert sha(HERE/peer[key]['file'])==peer[key]['sha256']
    review=read(HERE/'report_review.json')
    assert review['material_blockers']==[]
    assert review['report_sha256']==sha(REPORT)
    summary=read(HERE/'analysis_summary.json')
    assert summary['source_sha256']==sha(HERE/'run_01/results.json')
    assert summary['valid_claimed_joint_safety_failures']==0
    preflight=read(HERE/'population_preflight.json')
    verify(HERE,preflight['source_sha256'])
    for name,expected in read(HERE/'normal_hard_pair_same_family_checks.json')['prior_source_hashes'].items():
        assert sha(Path(name))==expected

    decision={'date':'2026-10-14','decision':'Retain a geometry-dependent safe-proxy policy-learning theory candidate; no algorithm-dominance or publication-novelty claim.',
              'topic':'Transition geometry and sample complexity of safe policy learning with correlated reward proxies.',
              'new_theory':['Nearcritical arbitrary-policy transfer and SAME full eta-safe optimum comparison with explicit calibration cost.',
                            'A normal hard pair in the SAME 2S2A fixed-q/proxy/correlation family, covering all stationary outputs.'],
              'new_implementation':'Unknown orientation AND normal-calibration model rectangles with useful finite-sample certificates in a narrow public class.',
              'tight_valid_joint_certificates':24,'wide_valid_joint_certificates':1,'runs_per_class':24,
              'selected_policies_actual_safe':48,'new_observed_transitions':r['actual_unique_transitions'],
              'misspecified_selected_false_safety_claims':10,
              'theory_hard_pair_in_frozen_wide_protocol_at_eta003':False,
              'no_budget_limited_noncertification_impossibility_claim':True,
              'simple_half_actual_population_success_tight':24,
              'selected_actual_population_success_wide':8,'half_actual_population_success_wide':15,
              'algorithm_dominance_established':False,'general_varying_q_algorithm_implemented':False,
              'normal_product_exponent_claimed_new':False,'full_nearcritical_joint_minimax_rate_established':False,
              'publication_novelty_established':False,
              'next_gates':['Unify the scoped separation and test derivability from closest primary results; resolve the narrow calibration joint regime.',
                            'Computable full-optimum certification with varying q and a matched-cost direct robust-optimization baseline.'],
              'report':REPORT.name}
    write(HERE/'final_decision.json',decision)
    parsed=0
    for p in HERE.rglob('*.json'):
        if '__pycache__' not in p.parts:
            read(p);parsed+=1
    compressed=0
    for p in (HERE/'run_01/cases').glob('*.json.gz'):
        with gzip.open(p,'rt',encoding='utf-8') as stream:json.load(stream)
        compressed+=1
    assert compressed==48
    links=0
    for target in re.findall(r'\]\(([^)]+)\)',REPORT.read_text(encoding='utf-8')):
        if target.startswith(('https://','http://')) or target in ['final_integrity_check.json','artifact_manifest.json']:
            continue
        assert (HERE/target).is_file(),f'Missing report link: {target}'
        links+=1
    integrity={'date':'2026-10-14','status':'passed',
               'checked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'protected_prior_files':protected,'protected_prior_total':sum(protected.values()),
               'current_run_manifest_files':run_files,'frozen_run_source_files':source_files,
               'all_recorded_hashes_unchanged':True,'parsed_json_artifacts':parsed,
               'parsed_compressed_case_artifacts':compressed,'report_local_links_checked':links,
               'new_actual_environment_observations':r['actual_unique_transitions'],
               'independent_run_checks':audit['recorded_checks'],'additional_observations_in_finalization':0,
               'same_family_lower_and_frozen_experiment_prior_not_conflated':True,
               'misspecified_negative_control_not_promoted_to_valid_unknown_calibration_guarantee':True,
               'algorithm_superiority_not_inferred_from_certificate_counts':True}
    write(HERE/'final_integrity_check.json',integrity)
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=HERE/'artifact_manifest.json')
    manifest={'date':'2026-10-14','files':len(files),
              'scope':'Completed calibrated geometry theory extension, same-family lower and frozen finite-learning screen with explicit prior/comparator/numerical limits.',
              'sha256':{p.relative_to(HERE).as_posix():sha(p) for p in files}}
    write(HERE/'artifact_manifest.json',manifest);verify(HERE,manifest['sha256'])
    print(json.dumps({'status':'passed','current_files':len(files),'protected_files':sum(protected.values()),
                      'run_files':run_files,'observations':r['actual_unique_transitions'],
                      'run_audit_checks':audit['recorded_checks']},indent=2))


if __name__=='__main__':main()
