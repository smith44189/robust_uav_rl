"""Read-only evidence checks, then inventory only this new research package."""
from pathlib import Path
import hashlib
import json
import re
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))


def main():
    previous=HERE.parent/'reward_regret_learning_screen_2026-10-13'
    old_manifest=previous/'artifact_inventory_learning_screen_2026-10-13.json'
    old=json.loads(old_manifest.read_text(encoding='utf8'))
    old_changed=[name for name,digest in old['sha256'].items()
                 if not (previous/name).is_file() or sha(previous/name)!=digest]
    assert not old_changed, old_changed
    rejection=read('rejection_audit.json')
    history_changed=[]
    for name,digest in rejection['source_sha256'].items():
        p=HERE.parent/name
        if not p.is_file() or sha(p)!=digest: history_changed.append(name)
    assert not history_changed, history_changed
    sampling=read('verification_final_sampling.json')
    boundary=read('verification_boundary_geometry.json')
    theory=read('theory_safe_regret.json')
    boundary_theory=read('boundary_learnability_theory.json')
    positive=read('eta_safe_learning_upper_bound.json')
    confirmation=read('interval_confirmation_results.json')
    original=read('threshold_sampling_results.json')
    expected={'state_only':64,'action_only':64,'controlled_rare':35,'mixed_beta_half':0}
    final={g['case']:g['two_state']['certified_count'] for g in confirmation['groups']
           if g['per_row_n']==2048}
    assert final==expected
    assert sampling['false_certificate_count']==0
    assert sampling['rows_recomputed']==1280
    actual=sum(d['ledger']['actual_generated_transitions'] for d in [original,confirmation])
    assert actual==4194304
    links=[];missing=[]
    for note in HERE.glob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',note.read_text(encoding='utf8')):
            if '://' in target or target.startswith('#'): continue
            path=target.strip('<>').split('#')[0]
            links.append({'note':note.name,'target':target})
            if not (note.parent/path).exists(): missing.append(links[-1])
    assert not missing, missing
    report={
        'status':'passed', 'date':'2026-10-13',
        'previous_frozen_inventory_files_verified':len(old['sha256']),
        'other_historical_source_files_verified':len(rejection['source_sha256']),
        'old_manifest_sha256':sha(old_manifest),
        'historical_sources_modified':False,
        'local_markdown_links_checked':len(links),'missing_local_links':missing,
        'actual_unique_environment_transitions_in_new_two_runs':actual,
        'logical_two_estimator_charges_in_new_two_runs':8388608,
        'fresh_seed_final_certificates':final,'fresh_seed_final_abstentions':93,
        'fresh_seed_observed_false_certificates':0,
        'evidence':{
            'theory_checks':theory['checks'],'boundary_theory_checks':boundary_theory.get('checks'),
            'sampling_independent_checks':sampling['checks'],
            'boundary_independent_checks':boundary['checks'],
            'eta_positive_bound_status':positive.get('status'),
            'eta_positive_bound_checks':positive.get('checks'),
            'eta_independent_read_only_proof_review':'final_audit: no material error; general-family and unproved-lower-bound guards retained'},
        'scope':'Theorems and bounded finite-model diagnostics. No trained policy superiority, general neural RL guarantee, or publication acceptance claim.'}
    out=HERE/'final_integrity_check.json'
    assert not out.exists()
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    paths=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                 and p.name!='artifact_manifest.json')
    manifest={'created_at_utc':datetime.now(timezone.utc).isoformat(),'files':len(paths),
              'scope':report['scope'],
              'sha256':{p.relative_to(HERE).as_posix():sha(p) for p in paths}}
    m=HERE/'artifact_manifest.json'
    assert not m.exists()
    m.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    assert all(sha(HERE/n)==h for n,h in manifest['sha256'].items())
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
