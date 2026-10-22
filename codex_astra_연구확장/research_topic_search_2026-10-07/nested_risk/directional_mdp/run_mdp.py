"""Finite-H4 genuine-trajectory directional-certificate screen; frozen protocol."""
from __future__ import annotations
import concurrent.futures
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np

HERE=Path(__file__).resolve().parent
SUBSETS=np.asarray(list(itertools.combinations(range(4),2)))
COMPLEMENTS=np.asarray([[i for i in range(4) if i not in s] for s in SUBSETS])


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')


def dp(base,delta,theta):
    p=1/(1+np.exp(-theta)); prob=0.; derivative=0.; value=0.; grad=0.
    trans=np.asarray(base)+p*np.asarray(delta)
    for _ in range(3):
        derivative=p*(1-p)*(delta[0]*(1-prob)+delta[1]*prob)+(trans[1]-trans[0])*derivative
        prob=trans[0]+(trans[1]-trans[0])*prob
        value+=.075*prob;grad+=.075*derivative
    return float(value),float(grad)


def enumerate_paths(task,theta=0.):
    p=1/(1+np.exp(-theta)); records=[]
    for actions in itertools.product([0,1],repeat=3):
        for successors in itertools.product([0,1],repeat=3):
            s=0; probability=1.; state_sum=0
            for a,nxt in zip(actions,successors):
                t=task['base'][s]+task['delta'][s]*a
                probability*=((p if a else 1-p)*(t if nxt else 1-t))
                s=nxt;state_sum+=s
            ret=task['offset']+.075*state_sum
            score=sum(a-p for a in actions)
            grad=(ret-task['offset']-.15)*score
            records.append([probability,ret,grad])
    x=np.asarray(records)
    return {'mass':float(x[:,0].sum()),'mean':float(x[:,0]@x[:,1]),'gradient':float(x[:,0]@x[:,2]),
            'return_variance':float(x[:,0]@(x[:,1]**2)-(x[:,0]@x[:,1])**2),
            'gradient_variance':float(x[:,0]@(x[:,2]**2)-(x[:,0]@x[:,2])**2),
            'support_return':[float(x[:,1].min()),float(x[:,1].max())],
            'support_gradient':[float(x[:,2].min()),float(x[:,2].max())]}


def crn_difference(t2,t3):
    paths=[(0,0,0.,1.)]
    for _ in range(3):
        new=[]
        for s2,s3,total,prob in paths:
            for a in [0,1]:
                p2=t2['base'][s2]+t2['delta'][s2]*a
                p3=t3['base'][s3]+t3['delta'][s3]*a
                joint=[(1,1,min(p2,p3)),(1,0,max(0.,p2-p3)),
                       (0,1,max(0.,p3-p2)),(0,0,1-max(p2,p3))]
                for y2,y3,pt in joint:
                    if pt>0:new.append((y2,y3,total+.075*(y2-y3),prob*.5*pt))
        paths=new
    differences=np.asarray([t2['offset']-t3['offset']+x[2] for x in paths])
    probs=np.asarray([x[3] for x in paths]);mean=probs@differences
    return {'mean_return2_minus_return3':float(mean),'variance':float(probs@(differences-mean)**2),
            'min':float(differences.min()),'max':float(differences.max()),'path_probability_sum':float(probs.sum()),
            'scope':'Same global action and transition uniforms across tasks. Diagnostic only; primary sampler uses independent task streams.'}


def create_games(cfg):
    result={}
    for condition in cfg['conditions']:
        for epsilon in cfg['epsilons']:
            targets=[.25,.5,.5+epsilon,.75]
            dynamics=[([.25,.75],[-.05,-.05]),([.25,.75],[.25,.25]),
                      ([.2,.7],[.3,.25]) if condition=='positive_boundary' else ([.25,.75],[-.2,-.5]),
                      ([.25,.75],[-.2,-.5])]
            tasks=[]
            for target,(base,delta) in zip(targets,dynamics):
                value,grad=dp(base,delta,0.)
                task={'base':base,'delta':delta,'offset':target-value,'mean':target,'gradient':grad}
                exact=enumerate_paths(task)
                assert abs(exact['mass']-1)<1e-13 and abs(exact['mean']-target)<1e-13 and abs(exact['gradient']-grad)<1e-13
                fd=(dp(base,delta,1e-5)[0]-dp(base,delta,-1e-5)[0])/2e-5
                assert abs(fd-grad)<1e-10
                assert task['offset']>=0 and task['offset']+.225<=1
                assert exact['support_gradient'][0]>=-.225-1e-13 and exact['support_gradient'][1]<=.225+1e-13
                task['exact_path_reference']=exact;task['finite_difference_gradient']=fd;tasks.append(task)
            k=cfg['tail_count'];true=float(np.mean([t['gradient'] for t in tasks[:k]]))
            changes={}
            for step in [.01,.1,.3]:
                means=np.asarray([t['offset']+dp(t['base'],t['delta'],step)[0] for t in tasks])
                changes[str(step)]={'task_means':means.tolist(),'task_cvar':float(np.sort(means)[:k].mean()),
                                    'gain':float(np.sort(means)[:k].mean()-.375)}
            name=f'{condition}_eps{epsilon:g}'
            result[name]={'name':name,'condition':condition,'epsilon':epsilon,'tasks':tasks,'true_directional_derivative':true,
                          'finite_step_diagnostic':changes,'CRN_boundary_difference_diagnostic':crn_difference(tasks[1],tasks[2])}
    return result


def box_bounds(lm,um,lg,ug,k=2):
    assert k==2 and len(lm)==4
    feasible=np.max(lm[SUBSETS],axis=1)<=np.min(um[COMPLEMENTS],axis=1)
    assert feasible.any()
    low=np.mean(lg[SUBSETS],axis=1);high=np.mean(ug[SUBSETS],axis=1)
    return float(np.min(low[feasible])),float(np.max(high[feasible]))


def radii(count,ranges,cfg):
    return np.asarray(ranges)*np.sqrt(np.log(2*cfg['tasks']*np.pi**2*count**2/(3*cfg['delta']))/(2*count))


class Streams:
    def __init__(self,game,seed,cfg):
        self.game=game;self.cfg=cfg;self.count=np.zeros(4,dtype=int)
        self.rng=[np.random.default_rng(np.random.SeedSequence([seed,i])) for i in range(4)]
        self.rsum=np.zeros((4,cfg['max_total_samples']+1));self.gsum=np.zeros_like(self.rsum)
        self.actual_action_transitions=0
    def ensure(self,i,wanted):
        old=self.count[i]
        if wanted<=old:return
        new=min(self.cfg['max_total_samples'],max(wanted,old+4096));amount=new-old
        task=self.game['tasks'][i]
        uniforms=self.rng[i].random((amount,3,2))
        state=np.zeros(amount,dtype=int);state_sum=np.zeros(amount);score=np.zeros(amount)
        for t in range(3):
            action=(uniforms[:,t,0]<.5).astype(int)
            pg=np.asarray(task['base'])[state]+np.asarray(task['delta'])[state]*action
            state=(uniforms[:,t,1]<pg).astype(int)
            state_sum+=state;score+=action-.5
        reward=task['offset']+.075*state_sum
        gradient=(reward-task['offset']-.15)*score
        assert np.all((gradient>=-.225-1e-12)&(gradient<=.225+1e-12))
        self.rsum[i,old+1:new+1]=self.rsum[i,old]+np.cumsum(reward)
        self.gsum[i,old+1:new+1]=self.gsum[i,old]+np.cumsum(gradient)
        self.count[i]=new;self.actual_action_transitions+=3*amount
    def means(self,count):
        for i,n in enumerate(count):self.ensure(i,int(n))
        return self.rsum[np.arange(4),count]/count,self.gsum[np.arange(4),count]/count


def run_method(cfg,game,streams,method,seed):
    count=np.full(4,cfg['initial_samples_per_task'],dtype=int)
    mu=np.asarray([t['mean'] for t in game['tasks']]);g=np.asarray([t['gradient'] for t in game['tasks']])
    offsets=np.asarray([t['offset'] for t in game['tasks']]);true_set=np.argsort(mu)[:2]
    history=[];coverage_violation=False
    while True:
        mr,mg=streams.means(count)
        rm,rg=radii(count,.225,cfg),radii(count,.45,cfg)
        lm=np.maximum(offsets,mr-rm);um=np.minimum(offsets+.225,mr+rm)
        lg=np.maximum(-.225,mg-rg);ug=np.minimum(.225,mg+rg)
        # Evaluation-only: this flag never affects stopping or task selection.
        event_bad=bool(np.any((mu<lm)|(mu>um)))
        order=np.argsort(mr);inside=order[:2];outside=order[2:]
        tail_known=bool(um[inside].max()<lm[outside].min())
        subset_radius=None
        if method=='uniform_subset_sum':
            assert np.all(count==count[0])
            subset_radius=.45*np.sqrt(np.log(2*len(SUBSETS)*np.pi**2*count[0]**2/(3*cfg['delta']))/(2*2*count[0]))
            point_lo,point_hi=box_bounds(lm,um,mg,mg)
            lo,hi=point_lo-subset_radius,point_hi+subset_radius
            event_bad|=bool(np.any(np.abs(g[SUBSETS].mean(1)-mg[SUBSETS].mean(1))>subset_radius))
        elif method=='oracle_tail_known':lo,hi=float(lg[true_set].mean()),float(ug[true_set].mean())
        elif method=='tail_identification_first':lo,hi=(float(lg[inside].mean()),float(ug[inside].mean())) if tail_known else (-np.inf,np.inf)
        else:lo,hi=box_bounds(lm,um,lg,ug)
        if method!='uniform_subset_sum':event_bad|=bool(np.any((g<lg)|(g>ug)))
        coverage_violation|=event_bad
        history.append(np.r_[count,mr,mg,lo,hi,int(tail_known)])
        sign=1 if lo>0 else -1 if hi<0 else 0
        if sign or count.sum()>=cfg['max_total_samples']:
            actual=game['true_directional_derivative']
            result={'case':game['name'],'method':method,'seed':seed,'sign':sign,'true_gradient':actual,
                    'false_certificate':bool(sign and sign*actual<=0),'samples':int(count.sum()),
                    'lower':lo if np.isfinite(lo) else None,'upper':hi if np.isfinite(hi) else None,
                    'tail_identified':tail_known,'counts':count.tolist(),'return_estimates':mr.tolist(),'gradient_estimates':mg.tolist(),
                    'intervals':{'mean_lower':lm.tolist(),'mean_upper':um.tolist(),'gradient_lower':lg.tolist(),'gradient_upper':ug.tolist()},
                    'direct_subset_gradient_radius':float(subset_radius) if subset_radius is not None else None,
                    'gradient_intervals_are_used_for_stopping':method!='uniform_subset_sum',
                    'iterations':len(history)-1,'any_observed_confidence_event_violation':coverage_violation,
                    'censored':bool(sign==0),'local_certificate_only':True}
            return result,np.asarray(history)
        if method=='uniform_subset_sum':
            amount=min(int(count[0]),cfg['maximum_batch'],(cfg['max_total_samples']-int(count.sum()))//4)
            assert amount>0
            count+=amount
            continue
        if method=='oracle_tail_known':chosen=[int(true_set[np.argmin(count[true_set])])]
        elif method=='uniform_functional':chosen=[int(np.argmin(count))]
        elif method=='tail_identification_first':
            chosen=[int(inside[np.argmin(count[inside])])] if tail_known else [int(inside[np.argmax(um[inside])]),int(outside[np.argmin(lm[outside])])]
        else:
            gains=[]
            for i in range(4):
                future=count.copy();amt=min(int(count[i]),cfg['maximum_batch']);future[i]+=amt
                rmi,rgi=radii(future,.225,cfg),radii(future,.45,cfg)
                fl,fu=box_bounds(np.maximum(offsets,mr-rmi),np.minimum(offsets+.225,mr+rmi),
                                 np.maximum(-.225,mg-rgi),np.minimum(.225,mg+rgi))
                gains.append(((hi-lo)-(fu-fl))/amt)
            chosen=[int(np.argmax(gains))] if max(gains)>1e-15 else [int(np.argmin(count))]
        for i in chosen:
            amount=min(int(count[i]),cfg['maximum_batch'],cfg['max_total_samples']-int(count.sum()))
            if amount>0:count[i]+=amount


def job(payload):
    cfg,game,seed,out=payload
    start=time.perf_counter();streams=Streams(game,seed,cfg);rows=[];histories={}
    for method in cfg['methods']:
        row,history=run_method(cfg,game,streams,method,seed);rows.append(row);histories[method]=history
    folder=Path(out)/'cases'/game['name'];folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/f'seed_{seed}_histories.npz',**histories)
    result={'rows':rows,'unique_generated_trajectories':int(streams.count.sum()),'generated_per_task':streams.count.tolist(),
            'actual_generated_action_transitions':int(streams.actual_action_transitions),'elapsed_seconds':time.perf_counter()-start}
    write(folder/f'seed_{seed}.json',result)
    return result


def main():
    cfg=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'));out=HERE/'run_02';out.mkdir(exist_ok=False)
    started=time.perf_counter();games=create_games(cfg)
    source_hashes={'run_mdp.py':sha(__file__),'protocol.json':sha(HERE/'protocol.json')}
    write(out/'references.json',games);write(out/'provenance.json',{'source_hashes':source_hashes,'sampling':'actual vectorized Markov trajectories, no multinomial sufficient-statistic shortcut'})
    write(out/'status.json',{'status':'running','completed':0,'total':len(games)*cfg['seeds']})
    payloads=[(cfg,game,cfg['seed_base']+j,str(out)) for game in games.values() for j in range(cfg['seeds'])]
    all_results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(job,p) for p in payloads]
        for future in concurrent.futures.as_completed(futures):
            all_results.append(future.result())
            if len(all_results)%16==0:
                status={'status':'running','completed':len(all_results),'total':len(payloads),'elapsed_seconds':time.perf_counter()-started}
                write(out/'status.json',status);print(json.dumps(status),flush=True)
    rows=sorted([r for result in all_results for r in result['rows']],key=lambda r:(r['case'],r['method'],r['seed']))
    groups=[]
    for name in games:
        for method in cfg['methods']:
            rr=[r for r in rows if r['case']==name and r['method']==method]
            groups.append({'case':name,'method':method,'mean_samples':float(np.mean([r['samples'] for r in rr])),
                'median_samples':float(np.median([r['samples'] for r in rr])),
                'certificate_count':sum(bool(r['sign']) for r in rr),'false_certificates':sum(r['false_certificate'] for r in rr),
                'censored_count':sum(r['censored'] for r in rr),
                'certified_without_tail_id':sum(bool(r['sign']) and not r['tail_identified'] for r in rr),
                'observed_CI_violation_runs':sum(r['any_observed_confidence_event_violation'] for r in rr)})
    assert sha(__file__)==source_hashes['run_mdp.py'] and sha(HERE/'protocol.json')==source_hashes['protocol.json']
    result={'status':'completed','protocol':cfg,'rows':rows,'groups':groups,
            'unique_generated_trajectories':sum(r['unique_generated_trajectories'] for r in all_results),
            'charged_logical_trajectories_all_arms':sum(r['samples'] for r in rows),
            'runtime_seconds':time.perf_counter()-started,'source_hashes_unchanged':True}
    write(out/'results.json',result);write(out/'status.json',{'status':'completed','completed':len(payloads),'total':len(payloads),'elapsed_seconds':result['runtime_seconds']})
    write(out/'artifact_manifest.json',{'sha256':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
    print(json.dumps({'groups':groups,'runtime_seconds':result['runtime_seconds']},indent=2),flush=True)


if __name__=='__main__':main()
