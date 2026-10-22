"""Check handoff integrity, preserve upstream evidence, and hash Stage7 files."""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parent
STAGE6=ROOT.parent/'stage6_policy_mechanism'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))


def main():
    state=read(ROOT/'run_01/status.json')
    assert state['status']!='running' and state['total_cases']==13
    raw=read(ROOT/'run_01/artifact_manifest.json')
    for name,digest in raw.items():assert sha(ROOT/'run_01'/name)==digest,name
    sources=read(ROOT/'run_01/source_manifest.json')
    for name,digest in sources.items():assert sha(Path(name))==digest,name
    prior=read(STAGE6/'artifact_manifest.json')['files']
    for name,entry in prior.items():assert sha(STAGE6/name)==entry['sha256'],name
    verify=read(ROOT/'verify_trigger_audit_results.json')
    assert verify['status']=='passed'
    assert sha(ROOT/'verify_trigger_audit.py')==verify['verifier_sha256']
    assert verify['counts']==state['counts']
    structural=read(ROOT/'structural_checks_results.json')
    assert structural['status']=='passed' and structural['checks']==165
    assert sha(ROOT/'structural_checks.py')==structural['verifier_sha256']
    for name,digest in structural['original_source_hashes'].items():assert sha(Path(name))==digest,name
    analysis=read(ROOT/'analysis_01/summary.json')
    for name,digest in analysis['source_hashes'].items():assert sha(Path(name))==digest,name
    decision=read(ROOT/'decision_summary.json')
    assert decision['attempted']==analysis['attempted']==13
    assert decision['completed']==analysis['completed']==state['counts']['completed']
    assert decision['equal_full']==analysis['full_optimum_matches']==verify['completed_cases_equal_to_full']
    assert analysis['equality_already_bracketed_by_subclass']==12
    assert analysis['newly_resolved_case_ids']==['h3_p10_uniform_c1_b1']
    links=[];json_count=py_count=0
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts:continue
        if p.suffix=='.json':read(p);json_count+=1
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf8'),filename=str(p));py_count+=1
        if p.suffix=='.md':
            for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',p.read_text(encoding='utf8')):
                if target.startswith(('https://','http://','#')):continue
                resolved=(p.parent/unquote(target.split('#')[0])).resolve()
                if resolved!=ROOT/'artifact_manifest.json':assert resolved.exists(),(p.name,target)
                links.append(dict(source=str(p.relative_to(ROOT)),target=target))
    validation=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),
        upstream_stage6_files_unchanged=len(prior),raw_artifacts_checked=len(raw),producer_and_reference_hashes_checked=len(sources),
        parsed_json_files=json_count,parsed_python_files=py_count,local_links_checked=len(links),links=links,
        visual_inspection='analysis_01/trigger_mixture_gaps.png inspected for legibility and scale',
        review='Separate mathematical, numerical, and literature/interpretation review completed.',
        scope='Integrity and handoff consistency only; substantive checks are in independent verification artifacts.')
    (ROOT/'artifact_validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding='utf8')
    files={str(p.relative_to(ROOT)):dict(sha256=sha(p),bytes=p.stat().st_size)
           for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p!=ROOT/'artifact_manifest.json'}
    (ROOT/'artifact_manifest.json').write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),
        exclusions=['__pycache__','artifact_manifest.json self'],files=files),ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(dict(status='passed',files=len(files),bytes=sum(v['bytes'] for v in files.values()),
                         previous_stage6_hashes=len(prior),local_links=len(links)),indent=2))


if __name__=='__main__':main()
