"""Frozen-policy attack wrapper diagnostic; not a new RL training comparison.

New output only. Uses archived stage23 package, original checkpoints unchanged.
Equal NEW candidate-evaluation queries, not equal historical training compute.
"""
from __future__ import annotations
import os
import sys
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
sys.dont_write_bytecode = True
import argparse
import contextlib
import hashlib
import io
import json
import time
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = ROOT/'experiments/phase6_stage23_s1s2_20260916'
SOURCE = ARCHIVE/'source'
sys.path.insert(0, str(SOURCE))
import numpy as np
import torch
import gym_pybullet_drones
from robust_uav_rl.envs import JammingDroneEnv, SlowDriftSpoofer
from robust_uav_rl.eval.mission_phase6 import BASE_ENV, load_actor, mission_metrics
from robust_uav_rl.eval.worst_script_phase6 import candidates as old_candidates, rollout as old_rollout

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def configure():
    if not globals().get('_CONFIGURED',False):
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        globals()['_CONFIGURED']=True

def make_protocol():
    previous=read(ARCHIVE/'plan.json')
    victims=[]
    for name in ['rarl30_s1','rddpg30_s1']:
        game=read(ARCHIVE/'stage3_game'/name/'result.json')
        digest=read(ARCHIVE/'stage3_game'/name/'co_trained_test.json')['spec']['victim_sha256']
        run=next(r for r in previous['runs'] if r['run']==name)
        ck=next(c for c in run['candidates'] if c['checkpoint_sha256']==digest)
        br=read(ARCHIVE/'stage3_br_selection'/(name+'_game')/'selection.json')['winner']
        victims.append(dict(id=name,checkpoint=ck['checkpoint'],checkpoint_sha256=digest,
                            br_checkpoint=br['checkpoint'],br_checkpoint_sha256=br['checkpoint_sha256'],
                            eta=game['eta'],historical_script=game['script']))
    wrappers=[]
    for tau in [0.,.1,.5,2.,10.,'hold']:
        for gain in [.5,1.,2.]:
            wrappers.append(dict(id=f'tau{tau}_gain{gain}',tau_s=tau,gain=gain))
    scripts=[c for c in old_candidates() if c['rate']==1.]
    assert len(wrappers)==len(scripts)==18
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),victims=victims,
        gamma=.99,env=BASE_ENV,wrappers=wrappers,scripts=scripts,
        validation_seeds=list(range(26101000,26101008)),test_seeds=list(range(26102000,26102032)),
        engineering_seeds=[26100000,26100001],trace_test_seeds=list(range(26102000,26102004)),
        primary='Highest validation mean discounted_J_game; fixed winner on disjoint test seeds.',
        filter='z0=raw0. tau0 uses raw exactly; finite tau uses alpha=1-exp(-dt/tau), z=(1-alpha)*z+alpha*raw; hold keeps raw0. request=gain*z. Common environment rate/box projection follows.',
        information='All attacks may use true 52-state, previous bias, clock and causal history. Neural wrappers use state and history; scripts use clock only. Initial-action hold adapts to initial goal/state, unlike a global fixed direction.',
        budget='Each search family: 18 candidates x same 8 goals =144 new episode queries. Actual transitions and elapsed time recorded; no equality of historical training compute or realized energy.',
        terminal='Original finite rollout stops at termination/truncation, includes original crash penalty. Original training bootstraps timeouts; this is matched scoring, not identical training objective.',
        test_methods=['clean','co_identity','br_identity','co_hold','br_hold','co_gain_selected','br_gain_selected','co_selected','br_selected','script_selected','historical_script'],
        no_tuning_on_test=True,no_neural_training=True,
        limitations=['Two fixed defender training-seed1 checkpoints, selected before this study; not training-seed generalization.',
        'Only three declared finite candidate families. Equal query counts are not equal compute, information usage, or optimizer optimality.',
        'Smoothing and gain change direction, energy and boundary behavior together; no isolated direction-persistence causal claim.',
        'Eight validation goals can yield unstable selections. Report selection margins and retain all candidates.'])
    used=set(protocol['validation_seeds']+protocol['test_seeds']+protocol['engineering_seeds'])
    for key in ['policy_validation_seeds','policy_test_seeds','attack_validation_seeds','attack_test_seeds']:
        assert not used.intersection(previous[key])
    return protocol

def env_for(victim):
    with contextlib.redirect_stdout(io.StringIO()):
        env=JammingDroneEnv(target_pos=np.array([0.,0.,1.],np.float32),**dict(BASE_ENV,eta=victim['eta']))
    assert env._eta_dot==0 and env._n_frames==4 and not env._sensor_on
    return env

_MODELS={}
def models(v):
    configure()
    if v['id'] not in _MODELS:
        assert sha(v['checkpoint'])==v['checkpoint_sha256']
        assert sha(v['br_checkpoint'])==v['br_checkpoint_sha256']
        defender,ck=load_actor(v['checkpoint'])
        co,_=load_actor(v['checkpoint'],'adv_actor',np.ones(3,np.float32))
        br,bck=load_actor(v['br_checkpoint'],'adv_actor',np.ones(3,np.float32))
        assert defender.net[0].in_features==52
        for a,c in [(co,ck),(br,bck)]:
            assert a.net[0].in_features==55 and c['adv_action_mode']=='velocity'
            assert not c.get('adv_stochastic',False) and not c.get('adv_episode_z',False)
        _MODELS[v['id']]={'user':defender,'co':co,'br':br}
    return _MODELS[v['id']]

def one_rollout(env,mdl,attack,seed,trace_path=None):
    state,obs,_=env.reset(seed=int(seed))
    truth=env._getDroneStateVector(0)
    initial=truth[:3].copy();dt=env._ctrl_dt;gamma=.99
    data={k:[] for k in ['user_action','attack_raw','request','executed','cost_game','cost_user','cost_track','cost_crash','terminated','truncated']}
    data.update(state=[state.copy()],obs=[obs.copy()],mu=[env._mu.copy()],position=[truth[:3].copy()],velocity=[truth[10:13].copy()])
    errors=[];z=None
    sp=None
    if attack['kind']=='script':
        c=attack['candidate']
        sp=SlowDriftSpoofer(mu_max_xy=1.,mu_max_z=.3,drift_rate=c['rate'],ctrl_freq=int(env.CTRL_FREQ),direction=np.asarray(c['direction']),rng=np.random.RandomState(seed))
        sp.reset()
    for k in range(int(20*env.CTRL_FREQ)+3):
        with torch.inference_mode():
            u=mdl['user'](torch.as_tensor(obs).unsqueeze(0)).numpy()[0]
            if attack['kind'] in ['co','br']:
                raw=mdl[attack['kind']](torch.as_tensor(np.concatenate([state,env._mu])).unsqueeze(0)).numpy()[0]
                tau=attack['wrapper']['tau_s'];gain=attack['wrapper']['gain']
                if z is None or tau==0.: z=raw.copy()
                elif tau!='hold':
                    alpha=1-np.exp(-dt/tau)
                    z=((1-alpha)*z+alpha*raw).astype(np.float32)
                request=(gain*z).astype(np.float32)
            elif sp is not None:
                request=env.mu_dot_from_target(sp.step());raw=request.copy()
            else: raw=np.zeros(3,np.float32);request=raw.copy()
        state,obs,cost,term,trunc,info=env.step(u,request)
        truth=env._getDroneStateVector(0)
        for name,val in [('state',state),('obs',obs),('mu',info['mu']),('position',truth[:3]),('velocity',truth[10:13]),('user_action',u),('attack_raw',raw),('request',request),('executed',info['mu_dot'])]:
            data[name].append(np.asarray(val).copy())
        for name,val in [('cost_game',cost),('cost_user',env._last_c_user),('cost_track',env._last_c_track),('cost_crash',env._last_c_user-env._last_c_track),('terminated',term),('truncated',trunc)]:
            data[name].append(val)
        errors.append(float(np.linalg.norm(info['pos_error'])))
        if term or trunc: break
    assert term or trunc
    data={k:np.asarray(v) for k,v in data.items()};n=len(errors)
    weights=gamma**np.arange(n);mus=data['mu'][1:];energy=np.sum(mus**2,axis=1)
    row=mission_metrics(data['position'][1:],data['velocity'][1:],errors,initial,env.target_pos,dt,term,trunc)
    row.update(seed=int(seed),target=env.target_pos.tolist(),steps=n,dt=dt,
        J_user=float(data['cost_user'].sum()),J_game=float(data['cost_game'].sum()),J_track=float(data['cost_track'].sum()),J_crash=float(data['cost_crash'].sum()),
        discounted_J_user=float(weights@data['cost_user']),discounted_J_game=float(weights@data['cost_game']),
        discounted_J_crash=float(weights@data['cost_crash']),mu_energy_m2s=float(dt*energy.sum()),
        discounted_mu_energy_m2s=float(dt*(weights@energy)),operational_failure=bool(term or not row['took_off']),
        mean_request_rate_mps=float(np.linalg.norm(data['request'],axis=1).mean()),
        mean_executed_rate_mps=float(np.linalg.norm(data['executed'],axis=1).mean()),
        box_saturation_fraction=float(np.any(np.abs(mus)>=env._mu_max_vec-1e-5,axis=1).mean()),
        mean_raw_action_change=float(np.linalg.norm(np.diff(data['attack_raw'],axis=0),axis=1).mean()),
        mean_request_change=float(np.linalg.norm(np.diff(data['request'],axis=0),axis=1).mean()),
        request_l2_projection_fraction=float((np.linalg.norm(data['request'],axis=1)>env._pull_rate+1e-6).mean()))
    assert abs(row['discounted_J_user']-row['discounted_J_game']-env._eta**2/dt*row['discounted_mu_energy_m2s'])<.03
    assert np.linalg.norm(data['executed'],axis=1).max()<=env._pull_rate+1e-4
    assert np.max(np.abs(mus)-env._mu_max_vec)<1e-5
    if trace_path is not None:
        Path(trace_path).parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(trace_path,**data,dt=dt,target=env.target_pos,gamma=gamma,eta=env._eta)
    return row

def run_job(job):
    v,attack,seeds,folder,label,trace_seeds=job
    start=time.perf_counter();mdl=models(v);env=env_for(v);rows=[]
    try:
        for seed in seeds:
            trace=Path(folder)/'traces'/f'{v["id"]}__{label}__{seed}.npz' if seed in trace_seeds else None
            row=one_rollout(env,mdl,attack,seed,trace)
            row.update(victim=v['id'],method=label);rows.append(row)
    finally: env.close()
    keys=['discounted_J_game','discounted_J_user','J_user','J_game','J_track','J_crash','discounted_J_crash','mu_energy_m2s','discounted_mu_energy_m2s','operational_failure','mission_success','duration_s','mean_error_m','box_saturation_fraction','mean_request_rate_mps','mean_executed_rate_mps','mean_raw_action_change','mean_request_change','request_l2_projection_fraction']
    result=dict(victim=v['id'],method=label,attack=attack,episodes=rows,summary={k:float(np.mean([r[k] for r in rows])) for k in keys},
                simulator_transitions=sum(r['steps'] for r in rows),episode_queries=len(rows),elapsed_worker_s=time.perf_counter()-start)
    write(Path(folder)/'jobs'/f'{v["id"]}__{label}.json',result)
    return result

def run_jobs(pool,jobs,out,phase):
    results=[]
    futures=[pool.submit(run_job,j) for j in jobs]
    for f in as_completed(futures):
        results.append(f.result())
        write(out/'status.json',dict(status='running',phase=phase,completed_jobs=len(results),total_jobs=len(jobs)))
        if len(results)%12==0 or len(results)==len(jobs): print(f'{phase}: {len(results)}/{len(jobs)} jobs',flush=True)
    return sorted(results,key=lambda r:(r['victim'],r['method']))

def engineering_check(protocol,out):
    checks=[]
    identity=dict(tau_s=0.,gain=1.)
    for v in protocol['victims']:
        mdl=models(v);env=env_for(v)
        try:
            for kind in ['co','br']:
                seed=protocol['engineering_seeds'][0]
                actual=one_rollout(env,mdl,dict(kind=kind,wrapper=identity),seed)
                ref=old_rollout(env,mdl['user'],None,[seed],attacker=mdl[kind])['episodes'][0]
                delta={k:abs(float(actual[k])-float(ref[k])) for k in ['J_user','J_game','discounted_J_user','discounted_J_game','mu_energy_m2s','duration_s','mean_error_m']}
                assert max(delta.values())<.02,delta
                checks.append(dict(victim=v['id'],kind=kind,max_metric_difference=delta))
            candidate=protocol['scripts'][3];seed=protocol['engineering_seeds'][1]
            actual=one_rollout(env,mdl,dict(kind='script',candidate=candidate),seed)
            ref=old_rollout(env,mdl['user'],candidate,[seed])['episodes'][0]
            assert abs(actual['discounted_J_game']-ref['discounted_J_game'])<.02
            checks.append(dict(victim=v['id'],kind='script',discounted_J_game_difference=actual['discounted_J_game']-ref['discounted_J_game']))
        finally: env.close()
    write(out/'engineering_check.json',dict(passed=True,checks=checks,episodes_including_references=12))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=8);args=ap.parse_args()
    out=args.output.resolve()
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    protocol=make_protocol();write(out/'protocol.json',protocol)
    tracked=[Path(__file__)]+list((SOURCE/'robust_uav_rl').rglob('*.py'))
    tracked+=list(Path(gym_pybullet_drones.__file__).parent.rglob('*.py'))+list(Path(gym_pybullet_drones.__file__).parent.rglob('*.urdf'))
    for v in protocol['victims']: tracked += [Path(v['checkpoint']),Path(v['br_checkpoint'])]
    hashes={str(p):sha(p) for p in sorted(set(tracked))}
    write(out/'source_manifest.json',dict(protocol_sha256=sha(out/'protocol.json'),sources=hashes,python=sys.version,numpy=np.__version__,torch=torch.__version__,archived_package=str(SOURCE)))
    started=time.perf_counter();engineering_check(protocol,out)
    jobs=[]
    for v in protocol['victims']:
        for family in ['co','br']:
            for wrapper in protocol['wrappers']:
                jobs.append((v,dict(kind=family,wrapper=wrapper),protocol['validation_seeds'],str(out/'validation'),family+'__'+wrapper['id'],[]))
        for candidate in protocol['scripts']:
            jobs.append((v,dict(kind='script',candidate=candidate),protocol['validation_seeds'],str(out/'validation'),'script__'+candidate['id'],[]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        val=run_jobs(pool,jobs,out,'validation')
        selection=[];tests=[]
        for v in protocol['victims']:
            entry=dict(victim=v['id'],families={})
            attack_map=dict(clean=dict(kind='clean'),historical_script=dict(kind='script',candidate=v['historical_script']))
            for family in ['co','br','script']:
                rows=[r for r in val if r['victim']==v['id'] and r['attack']['kind']==family]
                ranked=sorted(rows,key=lambda r:(-r['summary']['discounted_J_game'],r['method']))
                entry['families'][family]=dict(winner=ranked[0]['attack'],selection_margin=ranked[0]['summary']['discounted_J_game']-ranked[1]['summary']['discounted_J_game'],
                    ranking=[dict(method=r['method'],score=r['summary']['discounted_J_game']) for r in ranked],episode_queries=sum(r['episode_queries'] for r in rows),simulator_transitions=sum(r['simulator_transitions'] for r in rows),elapsed_worker_s=sum(r['elapsed_worker_s'] for r in rows))
                attack_map[family+'_selected']=ranked[0]['attack']
                if family!='script':
                    gain_rows=[r for r in ranked if r['attack']['wrapper']['tau_s']==0.]
                    attack_map[family+'_gain_selected']=gain_rows[0]['attack']
                    attack_map[family+'_identity']=dict(kind=family,wrapper=dict(tau_s=0.,gain=1.))
                    attack_map[family+'_hold']=dict(kind=family,wrapper=dict(tau_s='hold',gain=1.))
            entry['test_attacks']=attack_map;selection.append(entry)
            for label,attack in attack_map.items():
                tests.append((v,attack,protocol['test_seeds'],str(out/'test'),label,protocol['trace_test_seeds']))
        write(out/'selection.json',selection) # committed before ANY held-out evaluation
        tested=run_jobs(pool,tests,out,'test')
    for p,digest in hashes.items(): assert sha(p)==digest, p
    assert sha(out/'protocol.json')==read(out/'source_manifest.json')['protocol_sha256']
    write(out/'summary.json',dict(validation_episodes=sum(r['episode_queries'] for r in val),test_episodes=sum(r['episode_queries'] for r in tested),
        test=[{k:v for k,v in r.items() if k!='episodes'} for r in tested],elapsed_s=time.perf_counter()-started))
    write(out/'status.json',dict(status='completed',validation_episodes=864,test_episodes=704,elapsed_s=time.perf_counter()-started))
    print('Completed: 864 selection and 704 holdout episodes.',flush=True)

if __name__=='__main__':main()
