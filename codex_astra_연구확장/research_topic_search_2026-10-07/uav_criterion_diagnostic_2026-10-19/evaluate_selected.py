"""Fresh common-target check of policies selected before this script executes."""
from __future__ import annotations

import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT/'experiments/phase6_fourarm_full_s1_20260911/source'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def worker(policy, protocol):
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(SOURCE))
    os.environ['OMP_NUM_THREADS']='1'
    os.environ['MKL_NUM_THREADS']='1'
    import torch
    import robust_uav_rl.eval.mission_phase6 as evaluator
    assert Path(evaluator.__file__).resolve().is_relative_to(SOURCE.resolve())
    assert sha(Path(policy['checkpoint'])) == policy['checkpoint_sha256']
    target = HERE/'fresh'/f"{policy['id']}.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(1)
    historical=json.loads(Path(policy['development_data']).read_text(encoding='utf-8'))
    old_seed=historical['protocol']['seeds'][0]
    replay=evaluator.evaluate_checkpoint(policy['checkpoint'],tuple(protocol['scenarios']),[old_seed])
    checks=[]
    for row in replay['episodes']:
        old=next(r for r in historical['episodes'] if r['scenario']==row['scenario'] and r['seed']==old_seed)
        error=abs(row['J_user']-old['J_user'])
        passed=(error<=1e-4*max(1.,abs(old['J_user'])) and
                all(row[k]==old[k] for k in ['mission_success','terminated','took_off']) and
                max(abs(a-b) for a,b in zip(row['target'],old['target']))<=1e-6)
        checks.append(dict(scenario=row['scenario'],seed=old_seed,J_user_absolute_error=error,
                           J_user_relative_error=error/max(1.,abs(old['J_user'])),passed=passed))
    replay['compatibility_checks']=checks
    dump(HERE/'fresh'/f"replay_{policy['id']}.json",replay)
    if not all(c['passed'] for c in checks):
        raise RuntimeError(f"Historical compatibility check failed for {policy['id']}: {checks}")
    cfg=protocol['fresh_evaluation']
    seeds=range(cfg['seed_start'],cfg['seed_start']+cfg['target_count'])
    started=time.perf_counter()
    result=evaluator.evaluate_checkpoint(policy['checkpoint'],tuple(protocol['scenarios']),seeds)
    result['diagnostic_metadata']=dict(policy_id=policy['id'],protocol_sha256=sha(HERE/'protocol.json'),
        policy_bank_sha256=sha(HERE/'policy_bank.json'),evaluator_path=evaluator.__file__,
        evaluator_sha256=sha(Path(evaluator.__file__)),elapsed_seconds=time.perf_counter()-started,
        new_training_steps=0)
    dump(target,result)
    return dict(policy=policy['id'],episodes=len(result['episodes']),replay_episodes=len(replay['episodes']),
                elapsed_seconds=result['diagnostic_metadata']['elapsed_seconds'])


def main():
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    bank=json.loads((HERE/'policy_bank.json').read_text(encoding='utf-8'))
    selected=[p for p in bank['policies'] if p['id'] in bank['unique_selected']]
    if len(selected)<2:
        raise RuntimeError('Fresh evaluation gate did not trigger')
    (HERE/'fresh').mkdir(exist_ok=True)
    code_files=sorted(SOURCE.rglob('*.py'))
    import gym_pybullet_drones
    simulator_root=Path(gym_pybullet_drones.__file__).resolve().parents[1]
    top=subprocess.run(['git','-C',str(simulator_root),'rev-parse','--show-toplevel'],capture_output=True,text=True,check=True).stdout.strip()
    parent_commit=subprocess.run(['git','-C',str(simulator_root),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    own_git=Path(top).resolve()==simulator_root.resolve()
    snapshot=dict(simulator_root=str(simulator_root),simulator_commit=parent_commit if own_git else None,
        git_toplevel=top,parent_repository_commit=parent_commit,
        provenance_note='Simulator is a local source copy without its own git history. The parent UAV repository HEAD is not the simulator commit. Record content hashes and require historical replay compatibility before fresh evaluation.',
        compatibility_gate='For each selected policy replay four scenarios at first historical seed; mission/failure flags exact, target error <=1e-6, J relative error <=1e-4. This is behavioral compatibility, not proof of upstream commit identity.',
        packages={p:importlib.metadata.version(p) for p in ['numpy','scipy','torch','pybullet']},
        files=[dict(path=str(p),sha256=sha(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
               for p in code_files + sorted((simulator_root/'gym_pybullet_drones').rglob('*.py'))])
    dump(HERE/'evaluation_source_snapshot.json',snapshot)
    started=time.perf_counter()
    results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(3,len(selected))) as pool:
        futures=[pool.submit(worker,p,protocol) for p in selected]
        for future in concurrent.futures.as_completed(futures):
            item=future.result();results.append(item)
            print(json.dumps(item),flush=True)
    dump(HERE/'evaluation_execution.json',dict(results=results,total_episodes=sum(x['episodes'] for x in results),
        historical_replay_episodes=sum(x['replay_episodes'] for x in results),
        wall_seconds=time.perf_counter()-started,workers=min(3,len(selected)),new_training_steps=0,
        protocol_sha256=sha(HERE/'protocol.json'),policy_bank_sha256=sha(HERE/'policy_bank.json')))


if __name__=='__main__':
    main()
