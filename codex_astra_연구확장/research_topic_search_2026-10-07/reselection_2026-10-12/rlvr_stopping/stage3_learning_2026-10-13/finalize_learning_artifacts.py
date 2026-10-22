"""Final integrity inventory; preserve prior screens and all scientific inputs."""
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
SEARCH=HERE.parents[2]
MANIFEST=HERE/'artifact_inventory_learning_2026-10-13.json'


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if MANIFEST.exists():raise FileExistsError('existing inventory is preserved')
    audit=read(HERE/'learning_results_verification.json')
    assert audit['status']=='passed' and audit['inputs_unchanged']
    for name,expected in audit['protected_input_hashes'].items():assert sha(Path(name))==expected,name
    assert sha(HERE/'verify_learning_results.py')==audit['verifier_sha256']
    preserved=[]
    for root,name in [(HERE.parent/'stage2_structure','artifact_inventory_structure_2026-10-12.json'),
                      (HERE.parents[1],'artifact_inventory_reselection_2026-10-12.json'),
                      (SEARCH/'directional_next'/'stage3_update','artifact_inventory_stage3_2026-10-12.json')]:
        inventory=read(root/name)
        for relative,expected in inventory['sha256'].items():assert sha(root/relative)==expected,(root,relative)
        preserved.append({'inventory':str(root/name),'files_verified_unchanged':len(inventory['sha256']),
                          'inventory_sha256':sha(root/name)})
    for name in ['development_01','development_extension_01','confirmation_v2_01']:
        result=read(HERE/name/'results.json')
        assert result['status']=='completed' and result['source_hashes_unchanged']
        for path,expected in result['source_hashes'].items():assert sha(Path(path))==expected,path
    summary=read(HERE/'analysis_01'/'summary.json')
    for name,expected in summary['input_hashes'].items():assert sha(HERE/name)==expected,name
    assert sha(HERE/'analyze_learning.py')==summary['analysis_code_sha256']
    assert not summary['adam_practical_gate_passed']
    assert not audit['independent_confirmation_analysis']['original_both_adam_internal_gate_passed']
    report=HERE/'공유정책_학습비교와_연구후보_판정_2026-10-13.md';checked_links=0
    for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)',report.read_text(encoding='utf-8')):
        if target.startswith(('https://','http://','#')):continue
        assert (HERE/target.split('#')[0]).is_file(),target
        checked_links+=1
    generated=(summary['learning_generated_responses_total']+audit['actual_verification_responses_both_attempts']
               +audit['prior_preflight_verification_responses_separate'])
    assert generated==118046720
    result={'date':'2026-10-13','status':'passed','protected_current_inputs_verified':audit['protected_inputs_count'],
            'preserved_prior_artifacts':preserved,'report_local_links_checked':checked_links,
            'recorded_learning_and_replay_responses':generated,'new_topic_selected':False,
            'synthetic_policy_training_performed':True,'GPU_or_LLM_training':False,
            'plot_visually_inspected':True,'old_sources_and_results_modified':False,
            'scope':'Integrity and declared learning screen; failed practical gate does not refute generic variance reduction'}
    (HERE/'final_integrity_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=MANIFEST)
    inventory={'date':'2026-10-13','scope':'Shared-policy learning, development-only LR extension, frozen confirmation, audits and report',
               'files':len(files),'sha256':{str(p.relative_to(HERE)).replace('\\','/'):sha(p) for p in files},
               'preserved_prior_artifacts':preserved,
               'updated_plan_sha256':{str(SEARCH/'세부실행계획_2026-10-10.md'):sha(SEARCH/'세부실행계획_2026-10-10.md')}}
    MANIFEST.write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','artifact_files':len(files),'protected_current_inputs':audit['protected_inputs_count'],
          'prior_files_preserved':[r['files_verified_unchanged'] for r in preserved],'report_links_checked':checked_links}))


if __name__=='__main__':main()
