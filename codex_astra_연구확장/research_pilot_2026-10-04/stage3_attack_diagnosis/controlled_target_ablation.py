"""Predeclared, paired network-only BR warm restart: victim target noise ON/OFF.

Original source/checkpoints are read-only. No endpoint selection or test tuning.
The only learning-rule difference is one scalar multiplying an already drawn
victim target noise tensor; adversary target smoothing remains unchanged.
"""
from __future__ import annotations
import os
import sys
sys.dont_write_bytecode = True
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import argparse
import contextlib
import difflib
import hashlib
import importlib.util
import io
import json
import pickle
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
OUT = HERE/'ablation_run_01'
import run_diagnosis as evaluation
from robust_uav_rl.algos.rddpg_asym import RDDPGAsym as OriginalAgent
SPEC = importlib.util.spec_from_file_location('robust_uav_rl.algos.controlled_rddpg_asym', HERE/'controlled_rddpg_asym.py')
CONTROLLED = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CONTROLLED
SPEC.loader.exec_module(CONTROLLED)
Agent = CONTROLLED.RDDPGAsym
NETS = ['user_actor','user_actor_anchor','adv_actor','critic','user_actor_target','adv_actor_target','critic_target']
REPLAY = ['state','obs','next_state','next_obs','user_action','adv_action','adv_mu_prev','cost','done']
OPTIMIZERS = ['user_actor_opt','adv_actor_opt','critic_opt']
METRICS = ['discounted_J_game','discounted_J_user','J_game','J_user','J_track','J_crash','mission_success','operational_failure','mean_error_m','mu_energy_m2s','box_saturation_fraction','mean_request_rate_mps','mean_executed_rate_mps']
KW = dict(state_dim=52,obs_dim=52,user_dim=4,adv_dim=3,user_max_action=1.,adv_max_action=[1.,1.,1.],
    critic_mode='both',twin_reduce='min',actor_update='simultaneous',adv_stochastic=False,
    adv_episode_z=False,adv_action_mode='velocity',critic_adv_projection='projected',dt=1/30,
    mu_box=[1.,1.,.3],critic_loss='mse',freeze_user=True,lr_actor=1e-4,lr_adv=1e-4,lr_critic=1e-3,
    gamma=.99,tau=.005,sigma=.2,target_noise=.2,target_noise_clip=.5,policy_freq=2,actor_delay=0,
    actor_anchor_coef=0.,actor_grad_clip=0.,actor_residual_scale=1.,batch_size=256,buffer_size=120000,
    hidden_dim=256,device='cpu')

def write(path, obj):
    evaluation.write(path, obj)

def sha(path):
    return evaluation.sha(path)

def digest(obj):
    h=hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            a=x.detach().cpu().contiguous().numpy();h.update(str((a.shape,str(a.dtype))).encode());h.update(a.tobytes())
        elif isinstance(x,np.ndarray):
            h.update(str((x.shape,str(x.dtype))).encode());h.update(x.tobytes())
        elif isinstance(x,dict):
            for key in sorted(x,key=str):h.update(str(key).encode());visit(x[key])
        elif isinstance(x,(list,tuple)):
            for item in x:visit(item)
        else:h.update(repr(x).encode())
    visit(obj);return h.hexdigest()

def networks(a):
    return {k:digest(getattr(a,k).state_dict()) for k in NETS}

def optimizers(a):
    return {k:digest(getattr(a,k).state_dict()) for k in OPTIMIZERS}

def rng_state():
    return dict(numpy=np.random.get_state(),torch=torch.get_rng_state())

def seed_rng(seed):
    np.random.seed(seed);torch.manual_seed(seed)

def replay_arrays(a):
    return {k:getattr(a.replay_buffer,k)[:a.replay_buffer.size].copy() for k in REPLAY}

def fixed_victim(a,v):
    expected=torch.load(v['checkpoint'],map_location='cpu',weights_only=False)['user_actor']
    ref=digest(expected)
    result={k:digest(getattr(a,k).state_dict())==ref for k in ['user_actor','user_actor_anchor','user_actor_target']}
    assert all(result.values()),result
    return dict(passed=True,expected_weights=ref,networks=result)

def new_agent(v,scale,original=False):
    evaluation.configure();a=(OriginalAgent if original else Agent)(**KW)
    ck=torch.load(v['br_checkpoint'],map_location='cpu',weights_only=False)
    assert ck['critic_mode']=='both' and ck['adv_action_mode']=='velocity'
    assert ck.get('twin_reduce')=='min' and ck.get('critic_loss')=='mse'
    assert not ck.get('adv_stochastic') and not ck.get('adv_episode_z')
    assert ck.get('critic_adv_projection','projected')=='projected'
    assert float(ck.get('actor_residual_scale',1.))==1.
    for key in NETS:getattr(a,key).load_state_dict(ck.get(key,ck['user_actor']) if key=='user_actor_anchor' else ck[key])
    a.actor_residual_scale=float(ck.get('actor_residual_scale',1.))
    a._total_it=int(ck['total_it']);a.br_victim_noise_scale=float(scale)
    assert a._total_it in (50000,100000) and a._total_it%2==0
    for key in OPTIMIZERS:assert not getattr(a,key).state
    fixed_victim(a,v)
    return a

def install_buffer(a,buf):
    n=len(buf['state']);assert n==2048
    for key in REPLAY:getattr(a.replay_buffer,key)[:n]=buf[key]
    a.replay_buffer.size=n;a.replay_buffer.ptr=n

def one_transition(a,env,state,obs):
    u=a.select_user_action(obs,add_noise=False)
    requested=a.select_adv_action(state,add_noise=True,mu=env._mu.copy())
    ns,no,cost,term,trunc,info=env.step(u,requested)
    a.store(state,obs,u,np.asarray(info['mu_dot'],np.float32),float(cost),ns,no,float(term),adv_mu_prev=np.asarray(info['mu_prev'],np.float32))
    assert np.linalg.norm(info['mu_dot'])<=1.0001
    return ns,no,bool(term),bool(trunc)

def warmup(v,seed,folder):
    folder.mkdir(parents=True,exist_ok=False)
    a=new_agent(v,1);seed_rng(seed)
    env=evaluation.env_for(v);state,obs,_=env.reset(seed=seed)
    episodes=0;started=time.perf_counter()
    try:
        for _ in range(2048):
            ns,no,term,trunc=one_transition(a,env,state,obs)
            if term or trunc:
                episodes+=1;state,obs,_=env.reset()
            else:state,obs=ns,no
    finally:env.close()
    buf=replay_arrays(a);np.savez_compressed(folder/'warmup_buffer.npz',**buf)
    info=dict(transitions=2048,completed_episodes=episodes,collection='Frozen original BR with sigma=0.2 Gaussian action exploration; no gradient updates.',
        seed=seed,content_sha256=digest(buf),file_sha256=sha(folder/'warmup_buffer.npz'),elapsed_s=time.perf_counter()-started,
        original_networks=networks(a),fresh_optimizer_hashes=optimizers(a),start_total_it=a._total_it)
    write(folder/'warmup.json',info)
    return buf,info

def train_arm(v,seed,scale,buf,folder,updates,original=False):
    folder.mkdir(parents=True,exist_ok=False)
    a=new_agent(v,scale,original);install_buffer(a,buf)
    # Reset AFTER constructor/checkpoint restoration; identical arms start with identical RNG.
    seed_rng(seed)
    env=evaluation.env_for(v);state,obs,_=env.reset(seed=seed)
    initial=dict(networks=networks(a),optimizers=optimizers(a),replay=digest(replay_arrays(a)),
        rng=digest(rng_state()),environment_initial=digest(dict(state=state,obs=obs,mu=env._mu,target=env.target_pos)),
        total_it=a._total_it,replay_size=a.replay_buffer.size,fixed_victim=fixed_victim(a,v))
    write(folder/'initial_state.json',initial)
    torch.save(rng_state(),folder/'initial_rng.pt')
    start_it=a._total_it;start=time.perf_counter();actor_updates=0;metrics=[];episode_resets=0
    try:
        for i in range(updates):
            ns,no,term,trunc=one_transition(a,env,state,obs)
            m=a.train();assert m and all(np.isfinite(z) for z in m.values())
            actor_updates+=int('actor_loss' in m)
            metrics.append(dict(update=i+1,total_it=a._total_it,**m))
            if term or trunc:
                episode_resets+=1;state,obs,_=env.reset()
            else:state,obs=ns,no
            if (i+1)%1000==0:
                write(folder/'status.json',dict(status='training',updates=i+1,elapsed_s=time.perf_counter()-start))
                print(f'{v["id"]} seed={seed} noise={scale} update={i+1}/{updates}',flush=True)
    finally:env.close()
    elapsed=time.perf_counter()-start
    assert a._total_it-start_it==updates and actor_updates==updates//2
    assert a.replay_buffer.size==2048+updates
    assert networks(a)['adv_actor']!=initial['networks']['adv_actor']
    result=dict(victim=v['id'],seed=seed,noise_scale=scale,original_source=original,
        start_total_it=start_it,end_total_it=a._total_it,updates=updates,actor_updates=actor_updates,
        online_transitions=updates,replay_size=a.replay_buffer.size,episode_resets=episode_resets,
        initial=initial,final_networks=networks(a),final_optimizers=optimizers(a),final_rng=digest(rng_state()),
        final_replay=digest(replay_arrays(a)),fixed_victim=fixed_victim(a,v),elapsed_training_s=elapsed)
    with contextlib.redirect_stdout(io.StringIO()):a.save(str(folder/'endpoint.pt'))
    np.savez_compressed(folder/'final_replay.npz',**replay_arrays(a))
    torch.save({k:getattr(a,k).state_dict() for k in OPTIMIZERS},folder/'final_optimizers.pt')
    torch.save(rng_state(),folder/'final_rng.pt')
    result['endpoint_sha256']=sha(folder/'endpoint.pt')
    write(folder/'training_metrics.json',metrics);write(folder/'training_result.json',result)
    write(folder/'status.json',dict(status='training_completed',updates=updates,elapsed_s=elapsed))
    return a,result

def evaluate(v,a,seeds,folder):
    env=evaluation.env_for(v);rows=[];start=time.perf_counter()
    mdl=dict(user=a.user_actor,br=a.adv_actor)
    attack=dict(kind='br',wrapper=dict(tau_s=0.,gain=1.))
    try:
        for seed in seeds:rows.append(evaluation.one_rollout(env,mdl,attack,seed))
    finally:env.close()
    result=dict(episodes=rows,episode_queries=len(rows),simulator_transitions=sum(r['steps'] for r in rows),
        summary={k:float(np.mean([r[k] for r in rows])) for k in METRICS},elapsed_s=time.perf_counter()-start)
    write(folder/'evaluation.json',result);return result

def pair_job(job):
    v,seed,root,seeds=job;folder=Path(root)/'pairs'/f'{v["id"]}__{seed}'
    buf,warm=warmup(v,seed,folder);results={}
    for scale in [1,0]:
        arm_folder=folder/f'noise_{scale}';a,tr=train_arm(v,seed,scale,buf,arm_folder,5000)
        ev=evaluate(v,a,seeds,arm_folder);results[str(scale)]=dict(training=tr,evaluation=ev)
        del a
    assert results['1']['training']['initial']==results['0']['training']['initial']
    # With all draws retained, fixed count updates consume exactly the same global RNG.
    assert results['1']['training']['final_rng']==results['0']['training']['final_rng']
    paired={k:[float(off[k])-float(on[k]) for off,on in zip(results['0']['evaluation']['episodes'],results['1']['evaluation']['episodes'])] for k in METRICS}
    result=dict(victim=v['id'],training_seed=seed,warmup=warm,initial_states_identical=True,
        final_global_rng_identical=True,arms=results,noise_off_minus_on={k:float(np.mean(x)) for k,x in paired.items()},paired_goal_differences=paired)
    write(folder/'pair_result.json',result)
    return result

def source_check():
    original=evaluation.SOURCE/'robust_uav_rl/algos/rddpg_asym.py';controlled=HERE/'controlled_rddpg_asym.py'
    old=original.read_bytes();new=controlled.read_bytes()
    needle=b'u_tilde = (self._user_policy(next_obs, target=True) + noise_u).clamp('
    changed=b'u_tilde = (self._user_policy(next_obs, target=True) + self.br_victim_noise_scale * noise_u).clamp('
    assert old.count(needle)==1 and old.replace(needle,changed)==new
    diff=list(difflib.unified_diff(old.decode('utf-8').splitlines(),new.decode('utf-8').splitlines(),fromfile=str(original),tofile=str(controlled),lineterm=''))
    return dict(original_sha256=sha(original),controlled_sha256=sha(controlled),exact_single_line_change=True,diff=diff)

def protocol():
    prior=evaluation.read(HERE/'run_01/protocol.json')
    seeds=list(range(26105000,26105003));tests=list(range(26106000,26106032))
    assert not set(tests)&set(prior['test_seeds']+prior['validation_seeds']+seeds)
    return dict(created_utc=datetime.now(timezone.utc).isoformat(),victims=prior['victims'],training_seeds=seeds,test_seeds=tests,
        engineering_seed=26104000,engineering_updates=100,updates_per_arm=5000,warmup_transitions=2048,
        noise_scales=[1,0],workers=3,hyperparameters=KW,env=evaluation.BASE_ENV,
        intervention='Only multiplier of the already drawn victim noise_u in target user action: 1 versus 0. Adversary smoothing remains 0.2; RNG draw retained.',
        warm_restart='All seven available network state dictionaries and total_it restored. Fresh identical Adam; no historical replay/Adam/RNG exists in saved checkpoint. This is NOT exact training resumption.',
        warmup='One common frozen BR with sigma .2 exploration buffer per victim and training seed; 2048 transitions. Arms start a fresh common seeded episode after warmup.',
        objective='Discounted original game cost gamma=.99; eta=0 for rarl30 (equal to user cost), eta=2 for rddpg30. Bootstrap timeouts; terminate only true terminal.',
        selection='No intermediate evaluation or checkpoint selection. Exactly final endpoint after 5000 updates, all 12 arms reported.',
        primary='Higher discounted_J_game means stronger attack. Paired OFF minus ON, first averaged across the same 32 goals within each training seed.',
        planned_test_episodes=448,limitations=['Two fixed defender checkpoints, three paired attacker training seeds, 5000-update local network warm restart only.',
            'Fresh optimizer/replay may itself change both arms; original BR evaluated on same goals as reference.',
            'Online replay diverges after policy updates as an endogenous treatment consequence.',
            'Finite rollout scoring and timeout-bootstrapped training objectives retain the original discrepancy.',
            'This intervention tests a local training-rule effect, not a definitive historical failure cause or global worst-case attack.'],
        investment_gate=dict(path=str(HERE/'ablation_investment_gate.json'),sha256=sha(HERE/'ablation_investment_gate.json'),contents=evaluation.read(HERE/'ablation_investment_gate.json')),
        source_change=source_check())

def engineering():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir();p=protocol();write(OUT/'protocol.json',p)
    tracked=[Path(__file__),HERE/'controlled_rddpg_asym.py',HERE/'run_diagnosis.py',HERE/'ablation_investment_gate.json']
    tracked+=list((evaluation.SOURCE/'robust_uav_rl').rglob('*.py'))
    tracked+=list(Path(evaluation.gym_pybullet_drones.__file__).parent.rglob('*.py'))
    tracked+=list(Path(evaluation.gym_pybullet_drones.__file__).parent.rglob('*.urdf'))
    for v in p['victims']:tracked += [Path(v['checkpoint']),Path(v['br_checkpoint'])]
    write(OUT/'source_manifest.json',dict(sources={str(x):sha(x) for x in sorted(set(tracked))},protocol_sha256=sha(OUT/'protocol.json'),python=sys.version,numpy=np.__version__,torch=torch.__version__))
    v=p['victims'][0];seed=p['engineering_seed'];folder=OUT/'engineering'
    buf,_=warmup(v,seed,folder)
    a,ra=train_arm(v,seed,1,buf,folder/'controlled_on',100)
    b,rb=train_arm(v,seed,1,buf,folder/'original_on',100,original=True)
    for k in ['initial','final_networks','final_optimizers','final_rng','final_replay']:assert ra[k]==rb[k],k
    # OFF consumes identical random draws despite an intentionally different target.
    c,rc=train_arm(v,seed,0,buf,folder/'controlled_off',100)
    assert ra['initial']==rc['initial'] and ra['final_rng']==rc['final_rng']
    assert ra['final_networks']['critic']!=rc['final_networks']['critic']
    checks=[]
    for v in p['victims']:
        base=new_agent(v,1);env=evaluation.env_for(v);seed=p['engineering_seed']
        try:
            actual=evaluation.one_rollout(env,dict(user=base.user_actor,br=base.adv_actor),dict(kind='br',wrapper=dict(tau_s=0.,gain=1.)),seed)
            ref=evaluation.old_rollout(env,base.user_actor,None,[seed],attacker=base.adv_actor)['episodes'][0]
            delta={k:abs(float(actual[k])-float(ref[k])) for k in ['J_user','J_game','discounted_J_user','discounted_J_game','mu_energy_m2s','duration_s','mean_error_m']}
            assert max(delta.values())<.02
            checks.append(dict(victim=v['id'],max_metric_differences=delta))
        finally:env.close()
    result=dict(passed=True,on_original_bitwise_equal=True,on_off_initial_and_final_rng_equal=True,
        on_off_critic_differs=True,engineering_updates_per_run=100,engineering_train_runs=3,
        seconds_per_update=np.mean([x['elapsed_training_s']/100 for x in [ra,rb,rc]]),
        estimated_serial_60000_update_s=float(sum(x['elapsed_training_s'] for x in [ra,rb,rc])/300*60000),
        evaluation_regression_checks=checks,planned_workers=3)
    write(OUT/'engineering_result.json',result);print(json.dumps(result,indent=2),flush=True)

def run():
    p=evaluation.read(OUT/'protocol.json');e=evaluation.read(OUT/'engineering_result.json')
    assert e['passed'];assert not (OUT/'run_started.json').exists()
    manifest=evaluation.read(OUT/'source_manifest.json')
    assert all(sha(path)==expected for path,expected in manifest['sources'].items())
    assert sha(OUT/'protocol.json')==manifest['protocol_sha256']
    write(OUT/'run_started.json',dict(started_utc=datetime.now(timezone.utc).isoformat()))
    started=time.perf_counter();baseline=[]
    for v in p['victims']:
        folder=OUT/'baseline'/v['id'];folder.mkdir(parents=True,exist_ok=False)
        a=new_agent(v,1);ev=evaluate(v,a,p['test_seeds'],folder)
        baseline.append(dict(victim=v['id'],evaluation=ev));del a
    pairs=[]
    with ProcessPoolExecutor(max_workers=p['workers']) as pool:
        futures=[pool.submit(pair_job,(v,seed,str(OUT),p['test_seeds'])) for v in p['victims'] for seed in p['training_seeds']]
        for f in as_completed(futures):
            r=f.result();pairs.append(r)
            print(f'Completed pair {len(pairs)}/6: {r["victim"]} {r["training_seed"]}',flush=True)
            write(OUT/'status.json',dict(status='running',completed_pairs=len(pairs),total_pairs=6,elapsed_s=time.perf_counter()-started))
    summaries=[]
    for v in p['victims']:
        rows=sorted([r for r in pairs if r['victim']==v['id']],key=lambda r:r['training_seed'])
        summaries.append(dict(victim=v['id'],original_BR=next(x['evaluation']['summary'] for x in baseline if x['victim']==v['id']),
            seed_results=[dict(training_seed=r['training_seed'],on=r['arms']['1']['evaluation']['summary'],off=r['arms']['0']['evaluation']['summary'],off_minus_on=r['noise_off_minus_on']) for r in rows],
            on_mean={k:float(np.mean([r['arms']['1']['evaluation']['summary'][k] for r in rows])) for k in METRICS},
            off_mean={k:float(np.mean([r['arms']['0']['evaluation']['summary'][k] for r in rows])) for k in METRICS},
            off_minus_on_mean={k:float(np.mean([r['noise_off_minus_on'][k] for r in rows])) for k in METRICS},
            off_minus_on_seed_sd={k:float(np.std([r['noise_off_minus_on'][k] for r in rows],ddof=1)) for k in METRICS}))
    queries=sum(x['evaluation']['episode_queries'] for x in baseline)+sum(r['arms'][scale]['evaluation']['episode_queries'] for r in pairs for scale in ['0','1'])
    assert queries==448
    unchanged={path:sha(path)==expected for path,expected in manifest['sources'].items()};assert all(unchanged.values())
    result=dict(status='completed',test_episodes=queries,trained_arms=12,paired_seeds=6,updates=60000,
        elapsed_wall_s=time.perf_counter()-started,summaries=summaries,all_initial_pairs_equal=all(r['initial_states_identical'] for r in pairs),
        all_final_rng_pairs_equal=all(r['final_global_rng_identical'] for r in pairs),sources_unchanged=unchanged,
        limitations=p['limitations'])
    write(OUT/'results.json',result)
    files=[x for x in OUT.rglob('*') if x.is_file() and x.name!='artifact_manifest.json']
    write(OUT/'artifact_manifest.json',{str(x.relative_to(OUT)):sha(x) for x in sorted(files)})
    print(json.dumps(dict(status='completed',elapsed_wall_s=result['elapsed_wall_s'],test_episodes=queries,
        effects=[dict(victim=s['victim'],discounted_J_game_OFF_minus_ON=s['off_minus_on_mean']['discounted_J_game']) for s in summaries]),indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',required=True,choices=['engineering','run']);args=parser.parse_args()
    engineering() if args.phase=='engineering' else run()
