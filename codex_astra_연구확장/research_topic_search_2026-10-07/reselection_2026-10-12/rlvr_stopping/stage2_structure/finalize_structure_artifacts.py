"""Check current provenance and preserve old evidence before inventory creation."""
from pathlib import Path
import hashlib
import json
import re

HERE=Path(__file__).resolve().parent
SEARCH=HERE.parents[2]
MANIFEST=HERE/'artifact_inventory_structure_2026-10-12.json'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    if MANIFEST.exists():raise FileExistsError('existing inventory is preserved')
    preserved=[]
    for root,name in [(HERE.parents[1],'artifact_inventory_reselection_2026-10-12.json'),
                      (SEARCH/'directional_next'/'stage3_update','artifact_inventory_stage3_2026-10-12.json')]:
        old=read(root/name)
        for relative,expected in old['sha256'].items():
            assert digest(root/relative)==expected,(root,relative)
        preserved.append({'inventory':str(root/name),'files_verified_unchanged':len(old['sha256']),
                          'inventory_sha256':digest(root/name)})
    for relative in ['run_structure_01/results.json','run_score_noise_01/results.json']:
        result=read(HERE/relative)
        for name,expected in result['source_hashes'].items():assert digest(HERE/name)==expected,name
    corrected=read(HERE/'structure_verification_after_fix.json')
    assert corrected['status']=='passed' and corrected['inputs_unchanged_during_audit']
    for name,expected in corrected['input_hashes_before_and_after'].items():assert digest(HERE/name)==expected,name
    assert digest(HERE/'verify_structure_after_fix.py')==corrected['verifier_sha256']
    theory=read(HERE/'subgroup_theory_audit.json')
    assert theory['status']=='passed' and theory['inputs_unchanged']
    for name,expected in theory['input_sha256'].items():assert digest(HERE/name)==expected,name
    assert digest(HERE/'verify_subgroup_theory.py')==theory['source_sha256']
    report=HERE/'GRPO_구조판별과_강한기준선_결과_2026-10-12.md'
    checked_links=0
    for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
        if target.startswith(('https://','http://','#')):continue
        assert (HERE/target.split('#')[0]).is_file(),target
        checked_links+=1
    provenance={'date':'2026-10-12','status':'passed','preserved_prior_artifacts':preserved,
                'current_independent_checks':corrected['checks'],'separate_theory_checks':theory['checks'],
                'checks_overlap_not_combined':True,'report_local_links_checked':checked_links,
                'figure_visually_inspected':True,'old_report_and_experiment_sources_modified':False,
                'new_topic_selected':False,'LLM_training_or_GPU_runs':False,
                'scope':'Integrity and declared exact-reference verification; no novelty or practical training benefit'}
    (HERE/'final_integrity_check.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=MANIFEST)
    inventory={'date':'2026-10-12','scope':'GRPO structural screen, corrected prototype, independent audits and report',
               'files':len(files),'sha256':{str(p.relative_to(HERE)).replace('\\','/'):digest(p) for p in files},
               'preserved_prior_artifacts':preserved,
               'updated_plan_sha256':{str(SEARCH/'세부실행계획_2026-10-10.md'):digest(SEARCH/'세부실행계획_2026-10-10.md')}}
    MANIFEST.write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'new_artifact_files':len(files),'prior_files_preserved':[x['files_verified_unchanged'] for x in preserved],
                      'report_links_checked':checked_links,'status':'passed'}))


if __name__=='__main__':main()
