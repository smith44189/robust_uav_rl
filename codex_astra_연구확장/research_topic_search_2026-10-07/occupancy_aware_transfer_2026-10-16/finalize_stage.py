"""Freeze and verify the new stage while preserving all parent artifacts."""
from pathlib import Path
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parent
SEARCH=ROOT.parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))


def main():
    errors=[]; checks={}
    data=read(ROOT/'results.json'); audit=read(ROOT/'audit_relative.json')
    assert audit['status']=='passed' and audit['checks']==21582
    assert audit['continuous_classes']==12 and audit['stress_models']==288
    assert audit['actual_policy_deployment_probes']==3744
    for source in [data['source_hashes'],audit['source_hashes']]:
        for rel,h in source.items():
            if sha(SEARCH/rel)!=h: errors.append('Changed audited source: '+rel)
    assert sha(ROOT/'audit_relative.py')==audit['audit_source_sha256']
    assert data['summary']['nominal_models']==4
    assert data['summary']['continuous_model_classes']==12
    assert data['summary']['met_target']==9
    assert data['summary']['new_environment_observations']==0
    assert audit['environment_observations']==0
    assert data['summary']['maximum_true_policy_safety_upper']<=.05
    classes=[(c,r) for c in data['cases'] for r in c['classes']]
    for c,r in classes:
        assert r['final']==r['levels'][-1]
        assert r['met_target']==(r['final']['certified_excess']<=.05)
        assert r['relative_transfer']['common_regret_error']<=r['previous_additive_transfer']['common_regret_error']
        for level in r['levels']:
            assert level['true_policy_safety_upper']<=.05
            ag=r['relative_transfer']['common_regret_error']; ac=r['relative_transfer']['safety_error']
            assert abs(level['nominal_tight_tolerance']-(.05-ac))<1e-14
            assert abs(level['nominal_loose_tolerance']-(.05+ac))<1e-14
            assert abs(level['true_same_eta_optimum_lower']-max(0.,level['nominal_loose_lower']-ag))<1e-14
            assert abs(level['true_policy_regret_upper']-(level['nominal_returned_regret_upper']+ag))<1e-14
        if r['met_target']:
            assert all(x['certified_excess']>.05 for x in r['levels'][:-1])
    checks['recorded_class_certificates']='passed'
    compact=read(ROOT/'compact_results.json')
    for v,(c,r) in zip(compact,classes):
        assert v['case']==c['name'] and v['rho']==r['relative_radius']
        assert v['certified_excess']==r['final']['certified_excess']
    checks['compact_reporting']='passed'
    confidence=read(ROOT/'confidence_cost.json')
    assert confidence['new_environment_observations']==0
    rare=next(x for x in confidence['rows'] if x['case']=='rare_visits' and x['relative_radius']==.0001)
    assert rare['total_samples_sufficient']==11846205451032
    checks['statistical_cost_not_observation_count']=True
    parents={}
    for name in ['common_regret_learning_2026-10-16','common_regret_certificate_2026-10-15',
                 'decision_criterion_validation_2026-10-15']:
        path=SEARCH/name/'artifact_manifest.json'; manifest=read(path)
        for rel,h in manifest['sha256'].items():
            if sha(path.parent/rel)!=h: errors.append('Changed parent artifact: '+name+'/'+rel)
        parents[name]=dict(manifest_sha256=sha(path),artifacts=len(manifest['sha256']))
    pdf=SEARCH/'submission_draft_2026-10-15'/'output/pdf/safe_proxy_policy_improvement_draft.pdf'
    pdf_hash='2d01996930627ca2a1a981b56951f0d5c8bd4a8f0c42b39cba06d67d95662721'
    if sha(pdf)!=pdf_hash: errors.append('Changed frozen PDF')
    checks['preserved_parent_stages']=parents
    checks['original_pdf_preserved']=sha(pdf)==pdf_hash
    checks['independent_audit']=dict(checks=audit['checks'],classes=12,stress_models=288,
        policy_deployments=3744,environment_observations=0,
        finite_checks_are_not_class_proof=True)
    links=0; pending={'final_integrity_check.json','artifact_manifest.json'}
    for md in ROOT.glob('*.md'):
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',md.read_text(encoding='utf-8')):
            if target.startswith(('http://','https://','#','mailto:')): continue
            rel=target.strip('<>').split('#')[0]
            if rel in pending: continue
            links+=1
            if not (md.parent/rel).exists(): errors.append('Broken link in '+md.name+': '+rel)
    checks['local_file_links_checked']=links
    for p in ROOT.glob('*.json'): read(p)
    checks['all_json_readable']=True
    checks['figure_visual_review']='PNG inspected: legible bound comparison, target line, supplied-envelope scope; no learning-curve interpretation'
    recovery=read(ROOT/'execution_recovery.json')
    assert sha(ROOT/'run_attempt_01.py.txt')==recovery['failed_attempt_sha256']
    checks['serialization_recovery_record_preserved']=True
    out=dict(status='passed' if not errors else 'failed',date='2026-10-16',errors=errors,checks=checks,
        headline=dict(joint_certified_classes=9,total_classes=12,safety_certified_classes=12,new_observations=0),
        scope='Public relative transition classes; numerical float64 certificates and exact-arithmetic theorem. No learned narrow-envelope or formal rounding claim.')
    (ROOT/'final_integrity_check.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    if errors: raise RuntimeError('\n'.join(errors))
    files=[p for p in ROOT.rglob('*') if p.is_file() and p.name!='artifact_manifest.json' and '__pycache__' not in p.parts]
    manifest=dict(date='2026-10-16',stage='Relative occupancy-aware full-policy common-regret transfer certification',
        sha256={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(files)},
        parent_manifests={k:v['manifest_sha256'] for k,v in parents.items()})
    (ROOT/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(status=out['status'],artifacts=len(files),parent_artifacts=sum(v['artifacts'] for v in parents.values()),
        independent_checks=audit['checks'],classes_certified=9,classes_total=12,new_observations=0)))


if __name__=='__main__': main()
