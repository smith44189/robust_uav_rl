"""Integrity snapshot for literature/theory screening, no learning claim."""
from pathlib import Path
import hashlib
import json
import re

HERE=Path(__file__).resolve().parent
SEARCH=HERE.parent
MANIFEST=HERE/'artifact_inventory_question_screen_2026-10-13.json'


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if MANIFEST.exists():raise FileExistsError('existing screening inventory is preserved')
    mappings={'reward_regret_math_probe_results.json':'reward_regret_math_probe.py',
              'reward_regret_partition_probe_results.json':'reward_regret_partition_probe.py',
              'offline_source_identifiability_results.json':'offline_source_identifiability_probe.py',
              'critic_derivative_probe_results.json':'critic_derivative_probe.py'}
    for result,source in mappings.items():assert sha(HERE/source)==read(HERE/result)['source_sha256'],source
    raw=read(HERE/'reward_regret_probe_results.json')
    assert raw['status']=='passed' and raw['actual_policy_responses_generated']==0
    for source,expected in raw['source_hashes'].items():assert sha(HERE/source)==expected,source
    verify=read(HERE/'verify_reward_regret_probe_results.json')
    assert verify['status']=='passed' and verify['inputs_before']==verify['inputs_after']
    for source,expected in verify['inputs_after'].items():assert sha(HERE/source)==expected,source
    assert sha(HERE/'verify_reward_regret_probe.py')==verify['verifier_source_sha256']
    assert read(HERE/'observation_ipw_probe_results.json')['all_checks_passed']
    for path in HERE.rglob('*.json'):read(path)
    prior=SEARCH/'reselection_2026-10-12'/'rlvr_stopping'/'stage3_learning_2026-10-13'
    prior_manifest=prior/'artifact_inventory_learning_2026-10-13.json';old=read(prior_manifest)
    for source,expected in old['sha256'].items():assert sha(prior/source)==expected,source
    links=0
    for filename in ['새연구후보_비교와_우선판별_2026-10-13.md','끝점_축약_구조명제와_적용범위_2026-10-13.md']:
        for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)',(HERE/filename).read_text(encoding='utf-8')):
            if target.startswith(('https://','http://','#')):continue
            assert (HERE/target.split('#')[0]).is_file(),target
            links+=1
    result={'date':'2026-10-13','status':'passed','prior_learning_files_preserved':len(old['sha256']),
            'continuum_verification_checks':verify['checks'],'new_policy_responses_generated':0,
            'GPU_or_training_performed':False,'new_3_month_topic_selected':False,
            'conditional_next_question':'Correlation-uncertain robust-value regret, with a72h novelty/statistical-learning gate',
            'report_local_links_checked':links,'scientific_figure_visually_checked':True,
            'prior_cost_addendum':'prior_stage3_cost_addendum_2026-10-13.json'}
    (HERE/'final_integrity_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=MANIFEST)
    inventory={'date':'2026-10-13','scope':'New question primary-source audit and exact structural probes; conditional priority, no novelty or learning claim',
               'files':len(files),'sha256':{str(p.relative_to(HERE)).replace('\\','/'):sha(p) for p in files},
               'preserved_learning_inventory_sha256':sha(prior_manifest),
               'updated_plan_sha256':{str(SEARCH/'세부실행계획_2026-10-10.md'):sha(SEARCH/'세부실행계획_2026-10-10.md')}}
    MANIFEST.write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','files':len(files),'prior_files_preserved':len(old['sha256']),'local_links_checked':links}))


if __name__=='__main__':main()
