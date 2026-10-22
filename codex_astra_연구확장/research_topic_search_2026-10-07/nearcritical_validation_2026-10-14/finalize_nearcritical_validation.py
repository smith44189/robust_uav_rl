"""Seal this completed extension while checking all protected predecessors."""
from pathlib import Path
import hashlib
import json
import re
from datetime import datetime, timezone
from urllib.parse import unquote

HERE=Path(__file__).resolve().parent
SEARCH=HERE.parent

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def write(name,value):
    (HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify(base,mapping):
    for rel,expected in mapping.items():
        p=Path(rel)
        if not p.is_absolute():p=base/p
        assert p.is_file() and sha(p)==expected,('hash_mismatch',str(p))
    return len(mapping)

def main():
    assert not (HERE/'artifact_manifest.json').exists(),'Already sealed'
    protected={}
    for folder,name in [
        ('eta_policy_learning_2026-10-13','artifact_manifest.json'),
        ('research_reset_2026-10-13','artifact_manifest.json'),
        ('reward_regret_learning_screen_2026-10-13','artifact_inventory_learning_screen_2026-10-13.json'),
        ('orientation_validation_2026-10-14','artifact_manifest.json')]:
        base=SEARCH/folder
        protected[folder]=verify(base,read(base/name)['sha256'])
    run=HERE/'run_01';run_files=verify(run,read(run/'artifact_manifest.json')['sha256'])
    result=read(run/'results.json');sources=verify(HERE,result['source_sha256'])
    assert result['status']=='completed' and result['source_hashes_unchanged']
    assert len(result['rows'])==2304 and result['actual_unique_transitions']==29360128
    assert result['logical_prefix_method_charges']==133955584
    assert result['neural_training_updates']==0
    fixture_check=read(HERE/'fixture_preflight.json')
    assert sha(HERE/'prepare_generic_models.py')==fixture_check['source_sha256']
    revision=read(HERE/'protocol_preflight_revision.json')
    assert revision['revision_before_first_research_observation'] and revision['environment_queries_before_revision']==0
    assert sha(HERE/'protocol_generic_learning.json')==revision['post_revision_protocol_sha256']
    core=read(HERE/'nearcritical_full_regret_checks.json')
    assert core['status']=='passed' and core['environment_samples_generated']==0
    assert sha(HERE/'nearcritical_full_regret.md')==core['proof_sha256']
    assert sha(HERE/'nearcritical_full_regret_checks.py')==core['source_sha256']
    verify(HERE,core['protected_previous_artifacts'])
    inclusion=read(HERE/'nearcritical_hard_family_inclusion.json')
    assert inclusion['status']=='passed' and inclusion['environment_samples_generated']==0
    assert sha(HERE/'nearcritical_hard_family_inclusion.md')==inclusion['proof_sha256']
    verify(HERE,inclusion['protected_source_sha256'])
    assert hashlib.sha256(inclusion['verification_program'].encode('utf-8')).hexdigest()==inclusion['verification_program_sha256']
    analysis=read(HERE/'generic_analysis.json');verify(HERE,analysis['sources'])
    diagnostic=read(HERE/'population_diagnostic.json');verify(HERE,diagnostic['sources'])
    assert analysis['population_diagnostic_reproduced'] and analysis['environment_queries']==0
    audit=read(HERE/'audit_generic_learning.json')
    assert audit['status']=='passed'
    report=next(HERE.glob('*2026-10-14.md'));prose=report.read_text(encoding='utf-8')
    links=[]
    for match in re.finditer(r'!?\[[^\]]*\]\(([^)]+)\)',prose):
        rel=unquote(match.group(1)).strip('<>')
        if rel.startswith(('https://','http://')):continue
        assert (HERE/rel.split('#',1)[0]).is_file(),('missing_report_link',rel)
        links.append(rel)
    parsed=0
    for p in HERE.rglob('*.json'):read(p);parsed+=1
    small=[x for x in result['rows'] if abs(x['critical_defect_target'])<.001 and x['row_budget']==32768]
    assert sum(r['joint_sufficient_success'] for r in small if r['method']=='estimated_max_ray')==56
    assert sum(r['joint_sufficient_success'] for r in small if r['method']=='estimated_constrained_regret')==95
    write('final_decision.json',{
        'date':'2026-10-14','stage_status':'completed',
        'research_status':'retain_geometry_and_sample_cost_question; do_not_claim_max_ray_algorithm_dominance',
        'main_new_evidence':[
            'Nearcritical actual-deployment and SAME eta-safe full-regret upper permits a quantitatively small calibration defect.',
            'A shrinking tube of width (8/3)eta in the normal hard family still contains the prior eta^-2 epsilon^-2 lower pair.',
            'Generic finite-MDP learning exposes a max-ray objective gap; stronger constrained optimization improves jointly verified outcomes at small defect.',
            'Perfect-model diagnostics distinguish inference error, safety floors, and policy-choice performance gaps.'],
        'numerical_enclosures_are_not_exact_or_directed_rounding':True,
        'calibration_bound_is_public_class_assumption_not_learned_true_reward_correlation':True,
        'same_eta_safe_full_policy_comparator_preserved':True,
        'small_and_large_tube_comparison_is_not_a_sharp_universal_phase_transition':True,
        'next_focused_question':'Choose a geometry- and uncertainty-dependent safety buffer while preserving the SAME eta-safe optimal performance; retain constrained-regret baselines.',
        'novelty_or_publication_acceptance_established':False,
        'new_actual_research_transitions':29360128,'new_case_seed_runs':128,
        'learning_checkpoints':384,'six_method_policy_rows':2304,
        'no_neural_or_gpu_training':True,'report':report.name})
    write('final_review.json',{
        'date':'2026-10-14','report_sha256':sha(report),
        'nearcritical_and_inclusion_independent_math_review':{'reviewer':'/root/literature','status':'passed_no_material_error'},
        'raw_and_numerical_evaluation_independent_audit':'audit_generic_learning.json',
        'scope_corrections_applied':['normalized hard-tube units and parameter ranges','joint confirmed outcomes separated from unresolved intervals'],
        'visual_QA':'generic_learning_comparison.png inspected at original tool output; labels readable'})
    write('final_integrity_check.json',{
        'date':'2026-10-14','status':'passed','checked_at_utc':datetime.now(timezone.utc).isoformat(),
        'protected_prior_files':protected,'current_frozen_run_files':run_files,
        'learner_source_hashes_verified':sources,'all_recorded_hashes_unchanged':True,
        'report_local_links_checked':len(links),'json_artifacts_parsed':parsed,
        'additional_environment_queries':0,'independent_audit_passed':True,
        'audit_scope_does_not_claim_bitwise_recovery_of_missing_original_V_node_witnesses':True})
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=HERE/'artifact_manifest.json')
    mapping={p.relative_to(HERE).as_posix():sha(p) for p in files}
    write('artifact_manifest.json',{'date':'2026-10-14','files':len(mapping),
          'scope':'Conditional theory extension and broad finite-MDP learning screen; explicit policy limitations, not algorithm dominance or publication readiness.',
          'sha256':mapping})
    assert verify(HERE,mapping)==len(files)
    print(json.dumps({'status':'passed','sealed_files':len(files),'protected_prior_files':protected,'run_files':run_files,'report_links':len(links)}))

if __name__=='__main__':main()
