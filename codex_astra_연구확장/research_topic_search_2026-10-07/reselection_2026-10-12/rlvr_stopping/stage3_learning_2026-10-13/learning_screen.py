"""Actual sampled shared-policy learning; fixed protocol and isolated outputs."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'stage2_structure'
sys.path.insert(0,str(PRIOR))
from subgroup_loss import signed_coefficients


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
def sigmoid(x):return 1/(1+np.exp(-x))


def source_hashes():
    return {str(path):sha(path) for path in [HERE/'learning_screen.py',HERE/'protocol.json',HERE/'freeze_selection.py',PRIOR/'subgroup_loss.py']}


def references(cfg):
    angle=np.arange(8)*2*np.pi/8
    positive=np.c_[np.ones(8),.6*np.cos(angle),.6*np.sin(angle)]
    X=np.r_[positive,-positive]
    p=np.r_[np.arange(1,9)*.05,.5+np.arange(8)*.05]
    offset=np.log(p/(1-p))
    az=np.arange(16)*2*np.pi/16+.3
    Z=np.c_[np.cos(az),np.sin(az),.5*(-1.)**np.arange(16)]
    Z/=np.linalg.norm(Z,axis=1)[:,None]
    started=time.perf_counter();tables={}
    for n in [16,32]:
        table=np.zeros((n+1,2))
        for s in range(n+1):
            rewards=np.r_[np.ones(s),np.zeros(n-s)]
            coeff=signed_coefficients(rewards,8,ddof=cfg['normalization_ddof'],normalization_epsilon=cfg['normalization_epsilon'])
            table[s,1]=coeff['mean'][0] if s else 0.
            table[s,0]=coeff['mean'][-1] if s<n else 0.
        tables[str(n)]=table.tolist()
    return {'X':X.tolist(),'Z':Z.tolist(),'offset':offset.tolist(),'initial_probabilities':p.tolist(),
            'hard_indices':np.argsort(p)[:4].tolist(),'tables':tables,
            'lookup_preprocessing_seconds':time.perf_counter()-started}


def block_advantage(R,k,cfg):
    shaped=R.reshape(len(R),-1,k)
    mean=shaped.mean(axis=2,keepdims=True)
    std=shaped.std(axis=2,ddof=cfg['normalization_ddof'],keepdims=True)
    return ((shaped-mean)/(std+cfg['normalization_epsilon'])).reshape(R.shape)


def advantages(R,method,cfg,ref,partition_rng):
    if method.startswith('grpo'):return block_advantage(R,int(method[4:]),cfg)
    if method=='rloo32':return (R-R.mean(axis=1,keepdims=True))*32/31
    if method.startswith('u8_n'):
        n=int(method[4:]);table=np.asarray(ref['tables'][str(n)])
        shaped=R.reshape(len(R),-1,n);counts=shaped.sum(axis=2).astype(int)
        return np.where(shaped==1,table[counts,1][:,:,None],table[counts,0][:,:,None]).reshape(R.shape)
    repeats=int(method.split('_')[0][6:]);total=np.zeros_like(R)
    for _ in range(repeats):
        perm=np.argsort(partition_rng.random(R.shape),axis=1)
        ordered=np.take_along_axis(R,perm,axis=1)
        mapped=block_advantage(ordered,8,cfg)
        restored=np.zeros_like(R);np.put_along_axis(restored,perm,mapped,axis=1)
        total+=restored
    return total/repeats


def surrogate_gradient(theta,R,Y,A,old_p,old_mean,X,Z,c,cfg):
    p=sigmoid(np.asarray(cfg['_offset'])+X@theta)
    mean=c*(Z@theta)
    logratio=(R*np.log(p[:,None]/old_p[:,None])+(1-R)*np.log((1-p[:,None])/(1-old_p[:,None]))
              -.5*((Y-mean[:,None])**2-(Y-old_mean[:,None])**2))
    rho=np.exp(logratio)
    clipped=np.clip(rho,1-cfg['clip_epsilon'],1+cfg['clip_epsilon'])
    objective=float(np.minimum(rho*A,clipped*A).mean())
    active=((A>0)&(rho<=1+cfg['clip_epsilon']))|((A<0)&(rho>=1-cfg['clip_epsilon']))
    weight=rho*A*active
    grad=(X.T@(weight*(R-p[:,None])).sum(axis=1)+c*Z.T@(weight*(Y-mean[:,None])).sum(axis=1))/R.size
    count=int(np.count_nonzero(A))
    suppressed=(np.count_nonzero((A!=0)&~active)/count) if count else 0.
    return grad,objective,float(suppressed),float(rho.min()),float(rho.max())


def metrics(theta,ref,X):
    p=sigmoid(np.asarray(ref['offset'])+X@theta)
    return np.asarray([p.mean(),np.sort(p)[:4].mean(),p[np.asarray(ref['hard_indices'])].mean()])


def train(payload):
    cfg,ref,case,opt,method,lr,seed,out=payload
    start=time.perf_counter();X,Z=np.asarray(ref['X']),np.asarray(ref['Z'])
    cfg=dict(cfg,_offset=ref['offset']);c=case['noise_scale']
    sampler=np.random.default_rng(np.random.SeedSequence([seed,113]))
    partitions=np.random.default_rng(np.random.SeedSequence([seed,887]))
    theta=np.zeros(X.shape[1]);m=np.zeros_like(theta);v=np.zeros_like(theta)
    curve=[np.r_[0,metrics(theta,ref,X)]];diag=[];first={}
    update=0;projected=0;grad_seconds=0.;sample_seconds=0.;adv_seconds=0.
    for batch in range(cfg['batches']):
        old_p=sigmoid(np.asarray(ref['offset'])+X@theta);old_mean=c*(Z@theta)
        t=time.perf_counter();uniform=sampler.random((len(X),cfg['responses_per_prompt_per_batch']))
        R=(uniform<old_p[:,None]).astype(float)
        Y=old_mean[:,None]+sampler.standard_normal(R.shape)
        sample_seconds+=time.perf_counter()-t
        t=time.perf_counter();A=advantages(R,method,cfg,ref,partitions);adv_seconds+=time.perf_counter()-t
        if batch==0:
            first={'R':R,'Y':Y,'A':A,'old_p':old_p,'old_mean':old_mean,
                   'theta':[theta.copy()],'grad':[],'m':[],'v':[]}
        diagnostics=[]
        for _ in range(cfg['inner_updates']):
            t=time.perf_counter();g,objective,clip_fraction,rmin,rmax=surrogate_gradient(theta,R,Y,A,old_p,old_mean,X,Z,c,cfg)
            grad_seconds+=time.perf_counter()-t
            assert np.isfinite(g).all() and np.isfinite(objective)
            update+=1
            if opt=='adam':
                m=cfg['adam_beta1']*m+(1-cfg['adam_beta1'])*g
                v=cfg['adam_beta2']*v+(1-cfg['adam_beta2'])*g*g
                direction=(m/(1-cfg['adam_beta1']**update))/(np.sqrt(v/(1-cfg['adam_beta2']**update))+cfg['adam_epsilon'])
            else:direction=g
            theta+=lr*direction
            norm=np.linalg.norm(theta)
            if norm>cfg['parameter_radius']:
                theta*=cfg['parameter_radius']/norm;projected+=1
            diagnostics.append([clip_fraction,np.linalg.norm(g),rmin,rmax,objective])
            if batch==0:
                for key,value in [('theta',theta),('grad',g),('m',m),('v',v)]:first[key].append(value.copy())
        diag.append(np.asarray(diagnostics));curve.append(np.r_[(batch+1)*R.size,metrics(theta,ref,X)])
    curve=np.asarray(curve);diag=np.asarray(diag)
    auc=float(np.trapz(curve[:,1],curve[:,0])/curve[-1,0])
    identifier=f"{case['name']}__{opt}__{method}__lr{lr:g}__seed{seed}"
    folder=Path(out)/'runs';folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/(identifier+'.npz'),curve=curve,diagnostics=diag,theta=theta,
                        **{'first_'+key:np.asarray(value) for key,value in first.items()})
    row={'case':case['name'],'optimizer':opt,'method':method,'lr':lr,'seed':seed,'auc_reward':auc,
         'final_reward':float(curve[-1,1]),'final_bottom_four':float(curve[-1,2]),'final_initial_hard_four':float(curve[-1,3]),
         'actual_generated_responses':int(curve[-1,0]),'binary_action_draws':int(curve[-1,0]),'gaussian_action_draws':int(curve[-1,0]),
         'optimizer_updates':update,'projected_updates':projected,'mean_active_clip_fraction':float(diag[:,:,0].mean()),
         'max_gradient_norm':float(diag[:,:,1].max()),'ratio_min':float(diag[:,:,2].min()),'ratio_max':float(diag[:,:,3].max()),
         'sample_seconds':sample_seconds,'advantage_seconds':adv_seconds,'gradient_seconds':grad_seconds,
         'elapsed_seconds':time.perf_counter()-start,'artifact':str(Path('runs')/(identifier+'.npz'))}
    write(folder/(identifier+'.json'),row)
    return row


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['development','confirmation']);args=parser.parse_args()
    cfg=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'));hashes=source_hashes()
    out=HERE/('development_01' if args.phase=='development' else 'confirmation_01');out.mkdir(exist_ok=False)
    if args.phase=='development':
        ref=references(cfg);selection=None;seeds=cfg['development_seeds']
    else:
        selection=json.loads((HERE/'selection_freeze.json').read_text(encoding='utf-8'))
        assert selection['source_hashes']==hashes
        assert sha(HERE/'development_01'/'results.json')==selection['development_results_sha256']
        ref=json.loads((HERE/'development_01'/'references.json').read_text(encoding='utf-8'));seeds=cfg['confirmation_seeds']
    write(out/'references.json',ref);write(out/'provenance.json',{'protocol':cfg,'source_hashes':hashes,'phase':args.phase,
            'selection_sha256':sha(HERE/'selection_freeze.json') if selection else None,
            'sampling':'actual Bernoulli and Gaussian response arrays; no sufficient-statistic shortcut'})
    payloads=[]
    for case in cfg['cases']:
        for opt in cfg['optimizers']:
            for method in cfg['methods']:
                lrs=cfg['learning_rate_grids'][opt] if selection is None else [selection['choices'][case['name']][opt][method]['lr']]
                for lr in lrs:
                    for seed in seeds:payloads.append((cfg,ref,case,opt,method,lr,seed,str(out)))
    started=time.perf_counter();rows=[]
    write(out/'status.json',{'status':'running','completed':0,'total':len(payloads)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
        futures=[pool.submit(train,payload) for payload in payloads]
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())
            if len(rows)%64==0:
                status={'status':'running','completed':len(rows),'total':len(payloads),'elapsed_seconds':time.perf_counter()-started}
                write(out/'status.json',status);print(json.dumps(status),flush=True)
    assert hashes==source_hashes()
    rows.sort(key=lambda r:(r['case'],r['optimizer'],r['method'],r['lr'],r['seed']))
    result={'status':'completed','phase':args.phase,'rows':rows,'protocol':cfg,'source_hashes':hashes,
            'actual_generated_responses_all_arms':sum(r['actual_generated_responses'] for r in rows),
            'exact_evaluation_generated_responses':0,'lookup_preprocessing_seconds':ref['lookup_preprocessing_seconds'],
            'runtime_seconds':time.perf_counter()-started,'source_hashes_unchanged':True}
    write(out/'results.json',result);write(out/'status.json',{'status':'completed','completed':len(rows),'total':len(payloads)})
    print(json.dumps({'phase':args.phase,'runs':len(rows),'responses':result['actual_generated_responses_all_arms'],
                      'runtime_seconds':result['runtime_seconds']}),flush=True)


if __name__=='__main__':main()
