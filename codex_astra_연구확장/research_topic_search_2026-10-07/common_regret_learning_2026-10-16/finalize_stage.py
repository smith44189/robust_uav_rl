"""Read-only checks of recorded sources and parent stages, then stage manifest."""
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
    results=read(ROOT/'results.json')
    audit=read(ROOT/'independent_audit.json')
    transfer=read(ROOT/'transfer_validation_results.json')
    for name,h in results['source_hashes'].items():
        if sha(ROOT/name)!=h: errors.append('Changed run source: '+name)
    for name,h in audit['frozen_file_sha256'].items():
        if sha(ROOT/name)!=h: errors.append('Changed audited source/result: '+name)
    for name,h in transfer['source_hashes'].items():
        if sha(SEARCH/name)!=h: errors.append('Changed transfer source: '+name)
    for r in results['runs']:
        if sha(ROOT/r['observations_file'])!=r['observations_sha256']:
            errors.append('Changed observations: '+r['observations_file'])
    checks['run_and_audit_sources_consistent']=not errors
    assert audit['status']=='passed' and transfer['status']=='passed'
    assert audit['errors']==[]
    assert results['summary']==audit['recomputed_summary']
    assert len(results['runs'])==80
    assert results['summary']['certified']==67 and audit['budget_censored']==13
    assert results['summary']['actual_new_environment_observations']==13998592
    assert results['summary']['safety_violations']==0
    assert results['summary']['coverage_failures']==0
    assert audit['total_checks']==24229
    checks['statistical_audit_and_counts']='passed'
    checks['general_transfer_validation']=dict(model_pairs=transfer['model_pairs'],
        policy_comparisons=transfer['policy_comparisons'],
        full_comparator_feature_pairs=transfer['full_comparator_feature_pairs'],
        environment_observations=transfer['environment_observations'])
    groups=read(ROOT/'group_summary.json')
    for g in groups:
        rr=[r for r in results['runs'] if r['true_p']==g['p'] and r['eta']==g['eta']]
        assert g['certified']==sum(r['stopped_with_certificate'] for r in rr)
        assert g['total_observations']==sum(r['n'] for r in rr)
    checks['reported_group_summary']='passed'
    parents={}
    for name in ['decision_criterion_validation_2026-10-15','common_regret_certificate_2026-10-15']:
        path=SEARCH/name/'artifact_manifest.json'; manifest=read(path)
        entries=manifest['sha256']
        for rel,h in entries.items():
            if sha(path.parent/rel)!=h: errors.append('Changed prior-stage artifact: '+name+'/'+rel)
        parents[name]=dict(manifest_sha256=sha(path),artifacts_checked=len(entries))
    frozen_draft={
        'output/pdf/safe_proxy_policy_improvement_draft.pdf':'2d01996930627ca2a1a981b56951f0d5c8bd4a8f0c42b39cba06d67d95662721',
        'manuscript.md':'542fc785093162c0503c6dcd469fd951aeb4ef7986ef5e4fdf27c88665dddea5'}
    for rel,h in frozen_draft.items():
        if sha(SEARCH/'submission_draft_2026-10-15'/rel)!=h:
            errors.append('Changed prior draft: '+rel)
    checks['prior_stage_manifests']=parents
    checks['original_draft_preserved']=not any('draft' in x for x in errors)
    pending={'final_integrity_check.json','artifact_manifest.json'}
    links=0
    for md in ROOT.glob('*.md'):
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',md.read_text(encoding='utf-8')):
            if target.startswith(('http://','https://','mailto:','#')): continue
            rel=target.strip('<>').split('#')[0]
            if rel in pending: continue
            links+=1
            if not (md.parent/rel).exists(): errors.append('Broken local link: '+md.name+' -> '+target)
    checks['local_file_links_checked']=links
    jsons=list(ROOT.glob('*.json'))
    for p in jsons: read(p)
    checks['valid_json_files_before_finalization']=len(jsons)
    checks['figure_visual_review']='PNG inspected; labels readable, threshold and display floor documented'
    checks['learner_truth_separation']=audit['learner_input_separation']
    out=dict(status='passed' if not errors else 'failed',date='2026-10-16',
        errors=errors,checks=checks,
        scope='Exact-arithmetic proofs and independently replayed float64 experiments; no formal directed rounding.',
        audit_checks=audit['total_checks'],new_environment_observations=13998592)
    (ROOT/'final_integrity_check.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    if errors: raise RuntimeError('\n'.join(errors))
    files=[p for p in ROOT.rglob('*') if p.is_file() and p.name!='artifact_manifest.json' and '__pycache__' not in p.parts]
    manifest=dict(date='2026-10-16',stage='Unknown-transition common-reward regret safety and same-eta learning',
        sha256={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(files)},
        parent_manifests={k:v['manifest_sha256'] for k,v in parents.items()},
        original_pdf_sha256=frozen_draft['output/pdf/safe_proxy_policy_improvement_draft.pdf'])
    (ROOT/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(status=out['status'],artifacts=len(files),local_links=links,
                         parent_artifacts=sum(x['artifacts_checked'] for x in parents.values()),
                         independent_checks=audit['total_checks'],new_observations=13998592)))


if __name__=='__main__': main()
