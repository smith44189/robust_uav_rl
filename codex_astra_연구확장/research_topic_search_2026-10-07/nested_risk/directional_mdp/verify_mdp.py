"""Saved-history and independent dynamics audit; no producer imports."""
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np

HERE=Path(__file__).resolve().parent
CHECKS=0;MAXERR=0.
SUB=np.asarray(list(itertools.combinations(range(4),2)))
COMP=np.asarray([[i for i in range(4) if i not in s] for s in SUB])


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def check(v,msg):
    global CHECKS
    CHECKS+=1
    if not bool(v):raise AssertionError(msg)
def close(a,b,msg,tol=1e-9):
    global MAXERR
    a,b=np.asarray(a),np.asarray(b)
    check(a.shape==b.shape,msg+' shape')
    finite=np.isfinite(a)&np.isfinite(b)
    error=float(np.max(np.abs(a[finite]-b[finite]))) if finite.any() else 0.
    MAXERR=max(MAXERR,error)
    check(error<=tol and np.array_equal(np.isinf(a),np.isinf(b)) and np.array_equal(np.sign(a[~finite]),np.sign(b[~finite])),msg+str(error))


def matrix_value(task,theta):
    p=1/(1+np.exp(-theta));t=np.asarray(task['base'])+p*np.asarray(task['delta'])
    P=np.column_stack((1-t,t));state=np.asarray([1.,0.],dtype=P.dtype)
    total=0.+0j if np.iscomplexobj(theta) else 0.
    for _ in range(4):
        total+=state[1]
        state=state@P
    return task['offset']+.075*total


def crn_moment_dp(a,b):
    p=np.zeros((2,2));m=np.zeros((2,2));s=np.zeros((2,2));p[0,0]=1
    for _ in range(3):
        pn=np.zeros_like(p);mn=np.zeros_like(p);sn=np.zeros_like(p)
        for x in range(2):
            for y in range(2):
                for act in range(2):
                    pa=a['base'][x]+a['delta'][x]*act;pb=b['base'][y]+b['delta'][y]*act
                    table=np.asarray([[1-max(pa,pb),max(pb-pa,0)],[max(pa-pb,0),min(pa,pb)]])*.5
                    for xn in range(2):
                        for yn in range(2):
                            prob=table[xn,yn];d=.075*(xn-yn)
                            pn[xn,yn]+=prob*p[x,y]
                            mn[xn,yn]+=prob*(m[x,y]+d*p[x,y])
                            sn[xn,yn]+=prob*(s[x,y]+2*d*m[x,y]+d*d*p[x,y])
        p,m,s=pn,mn,sn
    return a['offset']-b['offset']+m.sum(),s.sum()-m.sum()**2


def main():
    started=time.perf_counter();run=HERE/'run_02';dest=HERE/'verification_results.json'
    check(not dest.exists(),'new output')
    inputs=[HERE/'protocol.json',HERE/'run_mdp.py',*sorted(p for p in run.rglob('*') if p.is_file())]
    hashes={str(p.relative_to(HERE)):sha(p) for p in inputs}
    cfg=json.loads((HERE/'protocol.json').read_text());data=json.loads((run/'results.json').read_text())
    refs=json.loads((run/'references.json').read_text());prov=json.loads((run/'provenance.json').read_text())
    check(data['protocol']==cfg,'protocol snapshot')
    for name,digest in prov['source_hashes'].items():check(sha(HERE/name)==digest,'executed source hash')
    manifest=json.loads((run/'artifact_manifest.json').read_text())['sha256']
    for name,digest in manifest.items():check(sha(run/name)==digest,'artifact hash '+name)
    check(len(data['rows'])==960 and len(data['groups'])==30,'full grid')
    reference_error=0.;crn=[]
    for name,game in refs.items():
        mu=[];gg=[]
        for task in game['tasks']:
            value=float(matrix_value(task,0.));gradient=float(np.imag(matrix_value(task,1e-20j))/1e-20)
            mu.append(value);gg.append(gradient)
            close(value,task['mean'],'matrix value',1e-13);close(gradient,task['gradient'],'complex-step derivative',1e-13)
            close(gradient,task['exact_path_reference']['gradient'],'64 path LR gradient',1e-13)
            check(task['offset']>=0 and task['offset']+.225<=1,'return bounds')
            check(np.all(np.asarray(task['base'])>=0) and np.all(np.asarray(task['base'])<=1) and
                  np.all(np.asarray(task['base'])+np.asarray(task['delta'])>=0) and
                  np.all(np.asarray(task['base'])+np.asarray(task['delta'])<=1),'valid transitions')
        close(np.asarray(gg)[np.argsort(mu)[:2]].mean(),game['true_directional_derivative'],'tail derivative',1e-13)
        for step,record in game['finite_step_diagnostic'].items():
            new=np.asarray([matrix_value(t,float(step)) for t in game['tasks']])
            close(new,record['task_means'],'finite step task means',1e-13)
            close(np.sort(new)[:2].mean()-.375,record['gain'],'finite step gain',1e-13)
        cm,cv=crn_moment_dp(game['tasks'][1],game['tasks'][2]);rr=game['CRN_boundary_difference_diagnostic']
        close(cm,rr['mean_return2_minus_return3'],'CRN mean',1e-13);close(cv,rr['variance'],'CRN variance',1e-13)
        check(cv>0,'CRN does not give exact constant contrast')
        crn.append({'case':name,'mean':float(cm),'variance':float(cv)})
    histories=0;prefix_checks=0;unique=0;logical=0
    index={(r['case'],r['seed'],r['method']):r for r in data['rows']}
    for name,game in refs.items():
        offset=np.asarray([t['offset'] for t in game['tasks']]);mu=np.asarray([t['mean'] for t in game['tasks']]);g=np.asarray([t['gradient'] for t in game['tasks']]);true_set=np.argsort(mu)[:2]
        for seed in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']):
            folder=run/'cases'/name
            saved=np.load(folder/f'seed_{seed}_histories.npz')
            meta=json.loads((folder/f'seed_{seed}.json').read_text())
            unique+=meta['unique_generated_trajectories']
            check(meta['actual_generated_action_transitions']==3*meta['unique_generated_trajectories'],'three transitions per generated episode')
            check(set(saved.files)==set(cfg['methods']),'all methods history')
            for method in cfg['methods']:
                h=saved[method];n=h[:,:4].astype(int);mr=h[:,4:8];mg=h[:,8:12]
                histories+=len(h);row=index[(name,seed,method)];logical+=row['samples']
                check(np.all(n[0]==256),'initial count');check(np.all(np.diff(n,axis=0)>=0),'count monotonic')
                check(np.max(np.diff(n,axis=0),initial=0)<=1024,'maximum batch')
                check(np.all(n.sum(1)<=1000000),'cap')
                log=np.log(2*4*np.pi**2*n*n/(3*cfg['delta']))
                rm=.225*np.sqrt(log/(2*n));rg=.45*np.sqrt(log/(2*n))
                lm=np.maximum(offset,mr-rm);um=np.minimum(offset+.225,mr+rm)
                lg=np.maximum(-.225,mg-rg);ug=np.minimum(.225,mg+rg)
                order=np.argsort(mr,axis=1);inside=order[:,:2];outside=order[:,2:]
                known=np.max(np.take_along_axis(um,inside,axis=1),axis=1)<np.min(np.take_along_axis(lm,outside,axis=1),axis=1)
                close(known.astype(float),h[:,14],'tail ID at every round',0)
                feasible=np.max(lm[:,SUB],axis=2)<=np.min(um[:,COMP],axis=2)
                if method=='oracle_tail_known':lo=lg[:,true_set].mean(1);hi=ug[:,true_set].mean(1)
                elif method=='tail_identification_first':
                    lo=np.where(known,np.take_along_axis(lg,inside,axis=1).mean(1),-np.inf)
                    hi=np.where(known,np.take_along_axis(ug,inside,axis=1).mean(1),np.inf)
                elif method=='uniform_subset_sum':
                    check(np.all(n==n[:,0,None]),'equal-n direct subset CS')
                    rad=.45*np.sqrt(np.log(2*6*np.pi**2*n[:,0]**2/(3*cfg['delta']))/(4*n[:,0]))
                    centers=mg[:,SUB].mean(2)
                    lo=np.min(np.where(feasible,centers,np.inf),axis=1)-rad
                    hi=np.max(np.where(feasible,centers,-np.inf),axis=1)+rad
                else:
                    lo=np.min(np.where(feasible,lg[:,SUB].mean(2),np.inf),axis=1)
                    hi=np.max(np.where(feasible,ug[:,SUB].mean(2),-np.inf),axis=1)
                close(lo,h[:,12],'lower bound history',1e-12);close(hi,h[:,13],'upper bound history',1e-12)
                signs=np.where(lo>0,1,np.where(hi<0,-1,0))
                check(np.all(signs[:-1]==0),'first valid stop only');check(int(signs[-1])==row['sign'],'saved sign')
                check(int(n[-1].sum())==row['samples'],'sample budget accounting')
                check(bool(signs[-1]) or row['samples']==cfg['max_total_samples'],'certificate or cap')
                check(row['false_certificate']==bool(row['sign'] and row['sign']*game['true_directional_derivative']<=0),'false certificate flag')
                if method=='uniform_functional':check(np.all(n.max(1)-n.min(1)<=1024),'uniform imbalance')
                if method=='oracle_tail_known':check(np.all(n[:,2:]==256),'oracle does not acquire non-tail')
            # Independently regenerate twelve fixed job streams in8192 chunks.
            if seed in [cfg['seed_base'],cfg['seed_base']+cfg['seeds']-1]:
                for task_index,task in enumerate(game['tasks']):
                    need=max(int(saved[m][:,task_index].max()) for m in cfg['methods'])
                    rng=np.random.default_rng(np.random.SeedSequence([seed,task_index]));rs=np.zeros(need+1);gs=np.zeros(need+1)
                    cursor=0
                    while cursor<need:
                        amount=min(8192,need-cursor);u=rng.random((amount,3,2));state=np.zeros(amount,dtype=int);st=np.zeros(amount);sc=np.zeros(amount)
                        for t in range(3):
                            a=(u[:,t,0]<.5).astype(int);pp=np.asarray(task['base'])[state]+np.asarray(task['delta'])[state]*a
                            state=(u[:,t,1]<pp).astype(int);st+=state;sc+=a-.5
                        ret=task['offset']+.075*st;grad=(ret-task['offset']-.15)*sc
                        rs[cursor+1:cursor+amount+1]=rs[cursor]+np.cumsum(ret)
                        gs[cursor+1:cursor+amount+1]=gs[cursor]+np.cumsum(grad);cursor+=amount
                    for method in cfg['methods']:
                        h=saved[method];counts=h[:,task_index].astype(int)
                        close(rs[counts]/counts,h[:,4+task_index],'independent trajectory-prefix returns',2e-11)
                        close(gs[counts]/counts,h[:,8+task_index],'independent trajectory-prefix gradients',2e-11);prefix_checks+=len(counts)
    check(unique==data['unique_generated_trajectories'],'unique generation total')
    check(logical==data['charged_logical_trajectories_all_arms'],'logical charged total')
    for group in data['groups']:
        rr=[r for r in data['rows'] if r['case']==group['case'] and r['method']==group['method']]
        close(np.mean([r['samples'] for r in rr]),group['mean_samples'],'group mean',0)
        close(np.median([r['samples'] for r in rr]),group['median_samples'],'group median',0)
        check(sum(bool(r['sign']) for r in rr)==group['certificate_count'],'group certificate count')
        check(sum(bool(r['sign']) and not r['tail_identified'] for r in rr)==group['certified_without_tail_id'],'group no-ID count')
    for path in inputs:check(sha(path)==hashes[str(path.relative_to(HERE))],'input unchanged')
    result={'status':'passed','checks':CHECKS,'max_numeric_error':MAXERR,'checked_history_rows':histories,
            'independently_regenerated_prefix_checks':prefix_checks,'input_count':len(inputs),
            'exact_Crn_moment_DP_checks':crn,'unique_generated_trajectories':unique,'logical_charged_trajectories':logical,
            'confidence_math':'Each coordinate/statistic/n two-sided failure<=3delta/(K*pi²*n²); summing2K streams givesdelta. Subset baseline separately allocatesdelta/2 means anddelta/2 to6 direct k*n bounded-gradient sums. No joint-five-method or192-case familywise claim.',
            'notes':['Oracle uses coordinate-average bounds and is not an optimal oracle.',
                     'Known offsets are subtracted only in score baseline, retained in selection returns.',
                     'Primary access is independent task trajectories. CRN diagnostic does not establish advantage against a CRN sampling baseline.',
                     'Local derivative certification does not imply finite-step improvement. Direct step-value tests remain a required comparator.'],
            'input_hashes_before_after':hashes,'runtime_seconds':time.perf_counter()-started}
    dest.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({k:result[k] for k in ['status','checks','max_numeric_error','checked_history_rows','runtime_seconds']},indent=2))


if __name__=='__main__':main()
