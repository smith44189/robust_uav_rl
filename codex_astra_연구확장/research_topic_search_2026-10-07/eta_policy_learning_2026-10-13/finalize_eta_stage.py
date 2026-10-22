"""Verify preservation and package the completed, explicitly scoped stage."""
from pathlib import Path
import hashlib
import json
import re
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,x):
    assert not p.exists()
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')


def verify_manifest(folder,name):
    manifest=read(folder/name)
    changed=[n for n,h in manifest['sha256'].items() if sha(folder/n)!=h]
    assert not changed, changed
    return len(manifest['sha256'])


def main():
    previous=HERE.parent/'research_reset_2026-10-13'
    older=HERE.parent/'reward_regret_learning_screen_2026-10-13'
    protected=verify_manifest(previous,'artifact_manifest.json')
    earlier=verify_manifest(older,'artifact_inventory_learning_screen_2026-10-13.json')
    run_files=verify_manifest(HERE/'run_01','artifact_manifest.json')
    orientation_files=verify_manifest(HERE/'orientation_run_01','artifact_manifest.json')
    scalar=read(HERE/'run_01/results.json');angle=read(HERE/'orientation_run_01/results.json')
    scalar_audit=read(HERE/'audit_results.json')
    angle_audit=read(HERE/'orientation_sampling_audit.json')
    assert scalar['source_hashes_unchanged'] and angle['source_hashes_unchanged']
    for result in [scalar,angle]:
        assert all(sha(HERE/n)==h for n,h in result['source_sha256'].items())
    estimated=[o for r in angle['rows'] for o in r['outputs'] if o['method']=='estimated_axis']
    assert len(estimated)==960 and all(o['joint_evaluation_only'] for o in estimated)
    violations=[r for r in scalar['rows'] for m in r['methods'] if m['method']=='ci_minimax'
                and not m['eta_safety_satisfied_evaluation_only']]
    assert len(violations)==1
    missing=[];links=0
    for note in HERE.glob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',note.read_text(encoding='utf8')):
            if '://' in target or target.startswith('#'):continue
            links+=1
            if not (note.parent/target.strip('<>').split('#')[0]).exists():missing.append([note.name,target])
    assert not missing,missing
    decision={'date':'2026-10-13','research_status':'specific_geometry_question_retained; not publication-ready verdict',
              'proved':['scalar-family eta/epsilon minimax lower matching previous upper exponents',
                        'unknown-transition constant-critical orientation family with actual deployment quadratic safety loss',
                        'full eta-safe optimal regret sufficient upper in orientation family under eta<=epsilon^2/16'],
              'known_prior_overlap':'Slater inverse-square product exponent and confidence robustification are existing; not a new general algorithm',
              'empirical_scalar_conclusion':'No improvement over equally safe point-objective baseline in sampled cases; one early CI safety violation retained',
              'empirical_orientation_conclusion':'960 fixed-gain checkpoints succeed, distinct from untested max-ray full-regret construction',
              'next_single_gate':'deployed-policy orientation lower bound and perturbation conditions distinguishing first-order feasibility change from direction-only change',
              'not_proved':['orientation matching lower','general unknown-MDP rate improvement','neural RL superiority','absolute novelty or acceptance'],
              'field_clarification':'orientation results root_row_counts is a legacy field name for the four state-action successor count rows; no root-only sampler in that experiment'}
    write(HERE/'final_decision.json',decision)
    integrity={'status':'passed','previous_reset_files_preserved':protected,'older_frozen_files_preserved':earlier,
               'scalar_run_manifest_files_verified':run_files,'orientation_run_manifest_files_verified':orientation_files,
               'source_hashes_unchanged':True,'local_markdown_links_checked':links,'missing_local_links':[],
               'actual_new_transitions_scalar':scalar['actual_generated_root_transitions'],
               'actual_new_transitions_orientation':angle['actual_generated_transitions'],
               'actual_new_transitions_total':scalar['actual_generated_root_transitions']+angle['actual_generated_transitions'],
               'logical_method_charges_total':scalar['logical_shared_method_charges']+angle['logical_method_charges'],
               'scalar_early_CI_safety_violation_count':len(violations),
               'orientation_fixed_gain_joint_success':len(estimated),'orientation_fixed_gain_denominator':960,
               'independent_audit_statuses':{'scalar':scalar_audit.get('status'),'orientation':angle_audit.get('status')},
               'independent_read_only_full_regret_proof_review':'no material mathematical error, regime and experiment separation retained',
               'neural_training_updates':0,'max_ray_fresh_learning_experiment_performed':False}
    write(HERE/'final_integrity_check.json',integrity)
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                 and p!=HERE/'artifact_manifest.json')
    manifest={'date':'2026-10-13','created_at_utc':datetime.now(timezone.utc).isoformat(),
              'files':len(files),'scope':decision['research_status'],
              'sha256':{p.relative_to(HERE).as_posix():sha(p) for p in files}}
    write(HERE/'artifact_manifest.json',manifest)
    assert all(sha(HERE/n)==h for n,h in manifest['sha256'].items())
    print(json.dumps(integrity,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
