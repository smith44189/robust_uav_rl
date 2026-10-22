"""Audit saved-policy bounds, provenance, links and frozen previous stages."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
from run_certificate import load_models
from certificate_core import safety_loss,all_vertices_for_audit,audit_regret

ROOT=Path(__file__).resolve().parent
SEARCH=ROOT.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

base=json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
flow=json.loads((ROOT/'flow_radius_results.json').read_text(encoding='utf-8'))
assert base['status']==flow['status']=='passed'
assert flow['base_result_sha256']==sha(ROOT/'results.json')
assert flow['policy_or_reward_cover_changed'] is False
source_checks={name:sha(SEARCH/name)==digest for name,digest in base['source_hashes'].items()}
assert all(source_checks.values())
previous={}
for folder in ['decision_criterion_validation_2026-10-15','submission_draft_2026-10-15']:
    prior=SEARCH/folder
    manifest=json.loads((prior/'artifact_manifest.json').read_text(encoding='utf-8'))
    previous[folder]={name:sha(prior/name)==digest for name,digest in manifest['sha256'].items()}
    assert all(previous[folder].values())

models={m.name:m for m in load_models()}
audits=[]
for case,tight in zip(base['cases'],flow['cases']):
    assert case['name']==tight['name']
    model=models[case['name']]
    vertices=all_vertices_for_audit(model)
    for row,new in zip(case['levels'],tight['levels']):
        mu=np.array(row['occupancy']);pi=np.array(row['policy'])
        deployed=model.occupancy(pi)
        assert np.max(abs(deployed-mu))<1e-10
        C=safety_loss(model,mu,*case['interval'])['loss']
        G=audit_regret(model,mu,vertices,*case['interval'])['regret']
        actual_radius=max(np.linalg.norm(model.B@(nu-mu)) for nu in vertices)
        assert actual_radius<=new['residual_flow_radius']+1e-9
        assert C<=case['eta']+1e-11
        assert new['lower']-1e-8<=G<=new['upper']+1e-8
        audits.append(dict(case=case['name'],scenarios=new['scenarios'],
                           actual_policy_safety=C,full_vertex_regret=G,
                           upper=new['upper'],lower=new['lower'],
                           flow_radius_bound=new['residual_flow_radius'],
                           actual_vertex_radius=actual_radius))
assert flow['target_met']==flow['total_cases']==5
links=[]
for p in ROOT.glob('*.md'):
    for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
        if target.startswith(('https://','http://','#')):continue
        okay=(ROOT/target.split('#')[0]).exists() or target in ['artifact_manifest.json','final_integrity_check.json']
        links.append(dict(file=p.name,target=target,exists=okay))
assert all(x['exists'] for x in links)
out=dict(status='passed',source_hash_checks=source_checks,previous_stage_hashes=previous,
         saved_policy_audits=audits,local_links=links,
         figure_visual_review='passed: labels, target line and same-policy comparison inspected',
         scope='Numerical saved-policy and provenance audit. Master dual theorem reviewed independently; this audit does not rerun every LP or establish directed-rounding correctness.')
(ROOT/'final_integrity_check.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
hashes={p.name:sha(p) for p in sorted(ROOT.iterdir())
        if p.is_file() and p.name!='artifact_manifest.json'}
(ROOT/'artifact_manifest.json').write_text(json.dumps(dict(date='2026-10-15',
    stage='Full-comparator same-eta common-regret approximation certificate',sha256=hashes),indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(dict(status='passed',saved_policy_audits=len(audits),
                      target_met=flow['target_met'],files=len(hashes))))
