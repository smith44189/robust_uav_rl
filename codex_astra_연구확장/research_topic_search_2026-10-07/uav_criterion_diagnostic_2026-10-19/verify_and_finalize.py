"""Independent record-level checks and preservation of all consumed source files."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    protocol=read(HERE/'protocol.json');bank=read(HERE/'policy_bank.json')
    results=read(HERE/'fresh_results.json');development=read(HERE/'development_results.json')
    checks={}
    checks['protocol_hash_unchanged']=results['protocol_sha256']==development['protocol_sha256']==sha(HERE/'protocol.json')
    checks['all_20_policies_retained']=len(bank['policies'])==20 and len(set(p['id'] for p in bank['policies']))==20
    checks['fresh_selection_frozen']=read(HERE/'evaluation_execution.json')['policy_bank_sha256']==sha(HERE/'policy_bank.json')
    checks['no_retraining']=results['counts']['new_training_steps']==0
    checks['expected_new_episode_count']=results['counts']['new_environment_episodes_total']==252
    checks['distinct_target_clusters']=results['distinct_target_count']==20
    checks['full_bank_holdout_G_not_imputed']=results['full_bank_holdout_G'] is None
    allkeys=[]
    for policy in bank['unique_selected']:
        d=read(HERE/'fresh'/f'{policy}.json');rows=d['episodes']
        allkeys.append({(r['seed'],r['scenario']):r['target'] for r in rows})
        checks[f'{policy}_80_rows']=len(rows)==80
        checks[f'{policy}_count_matches']=sum(r['mission_success'] for r in rows)==results['summary'][policy]['mission_success_count']
        checks[f'{policy}_failure_matches']=sum(r['terminated'] or not r['took_off'] for r in rows)==results['summary'][policy]['operational_failure_count']
        checks[f'{policy}_mean_J_matches']=abs(sum(r['J_user'] for r in rows)/80-results['summary'][policy]['metrics']['J_user'])<1e-8
        checks[f'{policy}_protocol_matches']=d['diagnostic_metadata']['protocol_sha256']==sha(HERE/'protocol.json')
        replay=read(HERE/'fresh'/f'replay_{policy}.json')
        checks[f'{policy}_replay_exact']=all(c['passed'] and c['J_user_absolute_error']==0 for c in replay['compatibility_checks'])
    checks['fresh_targets_match']=all(x==allkeys[0] for x in allkeys)
    # Recompute pure-policy regret using direct Python loops, independent of NumPy tensor code.
    policies=development['main']['policy_scores'];weights=protocol['weight_sets']['balanced']
    errors=[]
    for i in policies:
        vals=[]
        for s in range(4):
            for w in weights:
                own=sum(a*b for a,b in zip(w,i['scenario_features'][s]))
                comparator=min(sum(a*b for a,b in zip(w,j['scenario_features'][s])) for j in policies)
                vals.append(own-comparator)
        errors.append(abs(max(vals)-i['common_reward_regret']))
    checks['G_direct_enumeration_matches']=max(errors)<1e-12
    source_files={}
    for file in ['source_snapshot.json','evaluation_source_snapshot.json']:
        for row in read(HERE/file)['files']:
            source_files[row['path']]=row
    preservation=[]
    for name,row in source_files.items():
        p=Path(name);st=p.stat()
        okay=sha(p)==row['sha256'] and st.st_size==row['size'] and st.st_mtime_ns==row['mtime_ns']
        preservation.append(dict(path=name,unchanged=okay))
    checks['consumed_sources_preserved']=all(x['unchanged'] for x in preservation)
    out=dict(all_passed=all(checks.values()),checks=checks,checks_count=len(checks),
             consumed_source_files=len(preservation),source_preservation=preservation,
             max_direct_G_error=max(errors),scope='Consumed source/checkpoint files only; not a rescan of every earlier research folder')
    write(HERE/'final_integrity_check.json',out)
    if not out['all_passed']:raise AssertionError({k:v for k,v in checks.items() if not v})
    artifacts=[]
    for p in sorted(HERE.rglob('*')):
        if p.is_file() and p.name!='artifact_manifest.json' and '__pycache__' not in p.parts:
            artifacts.append(dict(path=str(p.relative_to(HERE)),sha256=sha(p),size=p.stat().st_size))
    write(HERE/'artifact_manifest.json',dict(files=artifacts))
    print(json.dumps(dict(all_passed=True,checks=len(checks),source_files_preserved=len(preservation),artifacts=len(artifacts),max_direct_G_error=max(errors))))


if __name__=='__main__':main()
