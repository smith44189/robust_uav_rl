"""Integrity seal for the adaptive-margin diagnostic and certificate layers."""
from pathlib import Path
import hashlib,json,re
from datetime import datetime,timezone
from urllib.parse import unquote

HERE=Path(__file__).resolve().parent;SEARCH=HERE.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def write(name,value):(HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify(base,mapping):
    for rel,expected in mapping.items():
        p=Path(rel)
        if not p.is_absolute():p=base/p
        assert p.is_file() and sha(p)==expected,('changed',str(p))
    return len(mapping)

def main():
    assert not (HERE/'artifact_manifest.json').exists(),'Already sealed'
    protected={}
    for folder,name in [('eta_policy_learning_2026-10-13','artifact_manifest.json'),
                        ('research_reset_2026-10-13','artifact_manifest.json'),
                        ('reward_regret_learning_screen_2026-10-13','artifact_inventory_learning_screen_2026-10-13.json'),
                        ('orientation_validation_2026-10-14','artifact_manifest.json'),
                        ('nearcritical_validation_2026-10-14','artifact_manifest.json')]:
        base=SEARCH/folder;protected[folder]=verify(base,read(base/name)['sha256'])
    run=HERE/'run_01';files=verify(run,read(run/'artifact_manifest.json')['sha256'])
    result=read(run/'results.json');verify(HERE,result['source_sha256'])
    assert result['status']=='completed' and result['source_hashes_unchanged']
    assert result['actual_unique_transitions']==234881024
    assert result['logical_prefix_method_charges']==1339555840
    assert len(result['rows'])==2304 and result['neural_training_updates']==0
    assert result['asymptotic_CI_is_not_finite_sample_PAC']
    preflight=read(HERE/'influence_preflight.json');verify(HERE,preflight['source_sha256'])
    audit=read(HERE/'audit_adaptive_validation.json')
    assert audit['status']=='passed' and audit['finite_sample_PAC_not_established']
    assert sha(HERE/'audit_adaptive_validation.py')==audit['audit_source_sha256']
    verify(HERE,audit['frozen_source_sha256'])
    review=read(HERE/'audit_adaptive_validation_review.json')
    assert review['status']=='passed'
    assert sha(HERE/'audit_adaptive_validation_review.py')==review['source_sha256']
    exact=read(HERE/'exact_family_certificate_verification.json')
    assert exact['status']=='passed' and exact['environment_observations_generated']==0
    for file,key in [('verify_exact_family_certificate.py','source_sha256'),
                     ('exact_family_certificate.py','producer_sha256'),('exact_family_certificate.md','proof_sha256')]:
        assert sha(HERE/file)==exact[key]
    remainder=read(HERE/'influence_remainder_audit.json')
    assert remainder['status']=='passed' and remainder['environment_observations_generated']==0
    assert sha(HERE/'verify_influence_remainder.py')==remainder['source_sha256']
    assert sha(HERE/'influence_remainder_audit.md')==remainder['proof_sha256']
    verify(HERE,remainder['protected_source_hashes'])
    analysis=read(HERE/'analysis_adaptive_validation.json');verify(HERE,analysis['source_sha256'])
    assert analysis['issued_nonreference_bound_coverage']=={'bounds':2702,'covered':2695}
    delta=[r for r in result['rows'] if r['method']=='heldout_delta']
    assert len(delta)==384 and all(r['actual_safe'] for r in delta)
    small=[r for r in delta if r['row_budget']==262144 and abs(r['critical_defect_target'])<.001]
    large=[r for r in delta if r['row_budget']==262144 and r['critical_defect_target']==.01]
    assert sum(r['joint_sufficient_success'] for r in small)==90
    assert sum(r['joint_sufficient_success'] for r in large)==31
    report=next(HERE.glob('*2026-10-14.md'));prose=report.read_text(encoding='utf-8');links=[]
    for match in re.finditer(r'!?\[[^\]]*\]\(([^)]+)\)',prose):
        rel=unquote(match.group(1)).strip('<>')
        if rel.startswith(('http://','https://')):continue
        assert (HERE/rel.split('#',1)[0]).is_file(),('broken_report_link',rel)
        links.append(rel)
    parsed=0
    for p in HERE.rglob('*.json'):read(p);parsed+=1
    write('final_decision.json',{
        'date':'2026-10-14','stage_status':'completed',
        'decision':'Adaptive-margin hypothesis has regime-specific empirical support; retain geometry-based finite-certificate question, do not claim a novel or uniformly superior generic algorithm.',
        'largest_budget':262144,'small_defect_delta_joint':[90,96],'small_defect_half_joint':[96,96],
        'large_defect_delta_joint':[31,32],'large_defect_half_joint':[0,32],
        'all_generic_delta_checkpoints_observed_safe':[384,384],
        'generic_safety_intervals_are_asymptotic':True,'generic_inference_performance_certificate':False,
        'issued_nonreference_intervals':[2695,2702],'reference_duplicates_without_numeric_interval':370,
        'finite_sample_certificate_layers':['Existing structured3S interval optimizer with an explicit full eta-optimum gap certificate.',
                                            'Formal training-fixed influence/empirical-Bernstein/Taylor safety lemma; constants are too conservative in this dataset.'],
        'actual_unique_transitions':234881024,'neural_or_GPU_training':False,
        'next_focused_target':'Use the proven dynamics/calibration geometry to obtain nonvacuous finite-sample simultaneous safety bounds and SAME eta-safe full-optimum performance, including bank approximation cost.',
        'novelty_or_publication_acceptance_established':False,'report':report.name})
    write('final_review.json',{'date':'2026-10-14','report_sha256':sha(report),
          'independent_data_audits':['audit_adaptive_validation.json','audit_adaptive_validation_review.json'],
          'independent_proof_and_scope_review':{'reviewer':'/root/literature','status':'passed_no_material_error'},
          'figure_visual_QA':'adaptive_validation_comparison.png inspected; readable labels and asymptotic scope in title'})
    write('final_integrity_check.json',{'date':'2026-10-14','status':'passed',
          'checked_at_utc':datetime.now(timezone.utc).isoformat(),'protected_prior_files':protected,
          'current_run_files':files,'all_recorded_hashes_unchanged':True,'report_links_checked':len(links),
          'json_artifacts_parsed':parsed,'additional_environment_queries':0,
          'asymptotic_and_finite_sample_layers_not_conflated':True})
    artifacts=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=HERE/'artifact_manifest.json')
    mapping={p.relative_to(HERE).as_posix():sha(p) for p in artifacts}
    write('artifact_manifest.json',{'date':'2026-10-14','files':len(mapping),
          'scope':'Frozen empirical adaptive-margin comparison plus separate structured/formal certificates. No generic finite-PAC, novel-algorithm, or publication-readiness claim.',
          'sha256':mapping})
    assert verify(HERE,mapping)==len(artifacts)
    print(json.dumps({'status':'passed','sealed_files':len(mapping),'protected_prior_files':protected,
                      'run_files':files,'report_links':len(links)}))

if __name__=='__main__':main()
