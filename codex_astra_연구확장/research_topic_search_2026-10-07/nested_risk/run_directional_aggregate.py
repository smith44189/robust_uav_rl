import json
import math
from pathlib import Path
import numpy as np
from run_directional_certificate import games, radius, box_bounds

HERE=Path(__file__).resolve().parent


def main():
    p=json.loads((HERE/'directional_certificate_protocol_01.json').read_text())
    protocol=json.loads((HERE/'directional_aggregate_protocol_02.json').read_text())
    out=HERE/'directional_aggregate_run_02'
    out.mkdir(exist_ok=False)
    nn=p['tasks'];k=p['tail_count'];maxn=p['max_total_samples']//nn
    schedule=sorted(set([maxn]+[a*2**j for j in range(20) for a in [16,24] if a*2**j<=maxn]))
    rows=[]
    for name,(mu,g) in games(nn).items():
        for si in range(p['seeds']):
            seed=p['seed_base']+si
            rngs=[np.random.default_rng(np.random.SeedSequence([seed,i])) for i in range(nn)]
            mr=np.zeros(nn);mg=np.zeros(nn);previous=0
            for n in schedule:
                for i in range(nn):
                    z=rngs[i].normal(size=(n-previous,2))
                    mr[i]+=(n-previous)*mu[i]+p['mean_sigma']*z[:,0].sum()
                    mg[i]+=(n-previous)*g[i]+p['gradient_sigma']*(p['pair_correlation']*z[:,0]+np.sqrt(1-p['pair_correlation']**2)*z[:,1]).sum()
                mean=mr/n;grad=mg/n
                rm=radius(np.full(nn,n),p['mean_sigma'],p)
                gr=p['gradient_sigma']*np.sqrt(2*np.log(2*math.comb(nn,k)*np.pi**2*n*n/(3*p['delta']))/(k*n))
                lo,hi=box_bounds(mean-rm,mean+rm,grad,grad,k)
                lo-=gr;hi+=gr
                sign=1 if lo>0 else -1 if hi<0 else 0
                if sign or n==maxn:break
                previous=n
            order=np.argsort(mean)
            tail_identified=bool((mean+rm)[order[:k]].max()<(mean-rm)[order[k:]].min())
            truth=float(g[np.argsort(mu)[:k]].mean())
            rows.append(dict(game=name,seed=seed,method=protocol['method'],samples=nn*n,
                sign=sign,true_gradient=truth,false_certificate=bool(sign and sign*truth<=0),
                lower=lo,upper=hi,tail_identified=tail_identified))
    groups=[]
    for name in p['games']:
        rr=[r for r in rows if r['game']==name]
        groups.append(dict(game=name,method=protocol['method'],mean_samples=float(np.mean([r['samples'] for r in rr])),
            median_samples=float(np.median([r['samples'] for r in rr])),certificates=sum(bool(r['sign']) for r in rr),
            false_certificates=sum(r['false_certificate'] for r in rr),stopped_without_tail_id=sum(bool(r['sign']) and not r['tail_identified'] for r in rr)))
    (out/'results.json').write_text(json.dumps(dict(protocol=protocol,rows=rows,groups=groups),indent=2),encoding='utf-8')
    print(json.dumps(groups,indent=2))


if __name__=='__main__':main()
