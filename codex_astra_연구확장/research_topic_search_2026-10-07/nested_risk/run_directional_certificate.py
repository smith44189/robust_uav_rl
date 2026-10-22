import json
import time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def box_bounds(lm,um,lg,ug,k):
    tt=np.unique(np.r_[lm,um])
    forced=um[None,:]<tt[:,None]
    amb=(lm[None,:]<=tt[:,None]) & (um[None,:]>=tt[:,None])
    nf=forced.sum(1)
    take=k-nf
    valid=(take>=0)&(take<=amb.sum(1))
    forced,amb,take=forced[valid],amb[valid],take[valid]
    ll=np.sort(np.where(amb,lg[None,:],np.inf),axis=1)
    uu=-np.sort(np.where(amb,-ug[None,:],np.inf),axis=1)
    cl=np.c_[np.zeros(len(take)),np.cumsum(ll,axis=1)]
    cu=np.c_[np.zeros(len(take)),np.cumsum(uu,axis=1)]
    lower=((forced*lg).sum(1)+cl[np.arange(len(take)),take])/k
    upper=((forced*ug).sum(1)+cu[np.arange(len(take)),take])/k
    return float(lower.min()),float(upper.max())


def games(n):
    # Distinct task means throughout; tiny gaps may make rank recovery expensive.
    tiny=np.linspace(.499,.501,n)
    return {
        'common_gradient_tiny_rank_gap':(tiny,np.full(n,.05)),
        'mandatory_good_ambiguous_mild':(np.r_[.20,.22,np.linspace(.499,.501,8),np.linspace(.75,.90,6)],
            np.r_[.15,.15,np.full(8,-.02),np.full(6,-.15)]),
        'conflicting_boundary_tiny_gap':(np.r_[.20,.22,np.linspace(.499,.501,8),np.linspace(.75,.90,6)],
            np.r_[.015,.015,.08,-.02,np.full(6,-.08),np.full(6,.03)]),
        'clear_tail_mixed_gradient':(np.linspace(.2,.9,n),np.r_[.02,.03,.05,.08,np.full(n-4,-.1)]),
        'negative_common_gradient':(tiny,np.full(n,-.05)),
        'zero_gradient':(tiny,np.zeros(n)),
    }


def radius(n,sigma,p):
    return sigma*np.sqrt(2*np.log(2*p['tasks']*np.pi**2*n*n/(3*p['delta']))/n)


def one(p,mu,g,method,seed):
    nn=len(mu);k=p['tail_count']
    true_set=np.argsort(mu)[:k]
    actual=float(g[true_set].mean())
    rngs=[np.random.default_rng(np.random.SeedSequence([seed,i])) for i in range(nn)]
    count=np.zeros(nn,dtype=int)
    total_r=np.zeros(nn);total_g=np.zeros(nn)
    def draw(i,amt):
        z=rngs[i].normal(size=(amt,2))
        noise_g=p['pair_correlation']*z[:,0]+np.sqrt(1-p['pair_correlation']**2)*z[:,1]
        total_r[i]+=amt*mu[i]+p['mean_sigma']*z[:,0].sum()
        total_g[i]+=amt*g[i]+p['gradient_sigma']*noise_g.sum()
        count[i]+=amt
    for i in range(nn):draw(i,p['initial_samples_per_task'])
    loops=0
    while True:
        mr=total_r/count;mg=total_g/count
        rm=radius(count,p['mean_sigma'],p);rg=radius(count,p['gradient_sigma'],p)
        lm,um,lg,ug=mr-rm,mr+rm,mg-rg,mg+rg
        order=np.argsort(mr);inside=order[:k];outside=order[k:]
        tail_known=bool(um[inside].max()<lm[outside].min())
        if method=='oracle_tail_known':lo,hi=float(lg[true_set].mean()),float(ug[true_set].mean())
        elif method=='tail_identification_first':
            lo,hi=(float(lg[inside].mean()),float(ug[inside].mean())) if tail_known else (-np.inf,np.inf)
        else:lo,hi=box_bounds(lm,um,lg,ug,k)
        sign=1 if lo>0 else -1 if hi<0 else 0
        if sign or count.sum()>=p['max_total_samples']:
            return dict(method=method,seed=seed,true_gradient=actual,sign=sign,
                false_certificate=bool(sign and sign*actual<=0),samples=int(count.sum()),
                lower=lo if np.isfinite(lo) else None,upper=hi if np.isfinite(hi) else None,
                tail_identified=tail_known,counts=count.tolist(),iterations=loops)
        if method=='oracle_tail_known':chosen=[int(true_set[np.argmin(count[true_set])])]
        elif method=='uniform_functional':chosen=[int(np.argmin(count))]
        elif method=='tail_identification_first':
            chosen=[int(inside[np.argmin(count[inside])])] if tail_known else [int(inside[np.argmax(um[inside])]),int(outside[np.argmin(lm[outside])])]
        else:
            gains=[]
            for i in range(nn):
                future=count.copy();amt=min(int(count[i]),1024);future[i]+=amt
                rmi=radius(future,p['mean_sigma'],p);rgi=radius(future,p['gradient_sigma'],p)
                fl,fu=box_bounds(mr-rmi,mr+rmi,mg-rgi,mg+rgi,k)
                gains.append(((hi-lo)-(fu-fl))/amt)
            chosen=[int(np.argmax(gains))] if max(gains)>1e-15 else [int(np.argmin(count))]
        for i in chosen:
            amt=min(int(count[i]),1024,p['max_total_samples']-int(count.sum()))
            if amt>0:draw(i,amt)
        loops+=1


def run():
    p=json.loads((HERE/'directional_certificate_protocol_01.json').read_text())
    out=HERE/'directional_certificate_run_01'
    out.mkdir(exist_ok=False)
    rows=[];started=time.perf_counter()
    all_games=games(p['tasks'])
    for name in p['games']:
        mu,g=all_games[name]
        for method in p['methods']:
            for si in range(p['seeds']):
                row=one(p,mu,g,method,p['seed_base']+si)
                row['game']=name;rows.append(row)
            subset=[r for r in rows if r['game']==name and r['method']==method]
            print(json.dumps(dict(game=name,method=method,median_samples=float(np.median([r['samples'] for r in subset])),
                certificates=sum(bool(r['sign']) for r in subset),elapsed=time.perf_counter()-started)),flush=True)
        (out/'partial_results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    groups=[]
    for name in p['games']:
        for method in p['methods']:
            rr=[r for r in rows if r['game']==name and r['method']==method]
            groups.append(dict(game=name,method=method,mean_samples=float(np.mean([r['samples'] for r in rr])),
                median_samples=float(np.median([r['samples'] for r in rr])),
                certificate_count=sum(bool(r['sign']) for r in rr),
                false_certificates=sum(r['false_certificate'] for r in rr),
                stopped_without_tail_id=sum(bool(r['sign']) and not r['tail_identified'] for r in rr)))
    (out/'results.json').write_text(json.dumps(dict(protocol=p,rows=rows,groups=groups,
        games={name:dict(mu=mu.tolist(),gradient=g.tolist()) for name,(mu,g) in all_games.items()},
        runtime_seconds=time.perf_counter()-started),indent=2),encoding='utf-8')


if __name__=='__main__':
    run()
