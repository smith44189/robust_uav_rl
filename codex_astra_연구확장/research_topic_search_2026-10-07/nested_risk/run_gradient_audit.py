import json
import time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def tail_mask(means,alpha):
    n=means.shape[-1]
    k=int(round(alpha*n))
    assert k>=1 and abs(k-alpha*n)<1e-10
    order=np.argsort(means,axis=-1,kind='stable')
    mask=np.zeros_like(means,dtype=float)
    np.put_along_axis(mask,order[...,:k],1.,axis=-1)
    return mask


def estimators(returns,gradients,mu,alpha):
    m=returns.shape[-1]
    own=tail_mask(returns.mean(-1),alpha)
    same=(own*gradients.mean(-1)).mean(-1)/alpha
    half=m//2
    left=tail_mask(returns[...,:half].mean(-1),alpha)
    right=tail_mask(returns[...,half:].mean(-1),alpha)
    split=(left*gradients[...,half:].mean(-1)+right*gradients[...,:half].mean(-1)).mean(-1)/(2*alpha)
    loo=np.zeros(returns.shape[0])
    totals=returns.sum(-1)
    for held in range(m):
        mask=tail_mask((totals-returns[...,held])/(m-1),alpha)
        loo+=(mask*gradients[...,held]).mean(-1)/(alpha*m)
    oracle=(tail_mask(mu,alpha)*gradients.mean(-1)).mean(-1)/alpha
    return {'same_batch':same,'crossfit_twofold':split,'crossfit_loo':loo,'population_tail_oracle':oracle}


def main():
    p=json.loads((HERE/'protocol_01.json').read_text())
    out=HERE/'gradient_run_01'
    out.mkdir(exist_ok=False)
    started=time.perf_counter()
    rows=[]
    arrays={}
    case=0
    probability=1/(1+np.exp(-p['theta']))
    for delta in p['deltas']:
        for sigmas in p['noise_pairs']:
            for m in p['replications_per_task']:
                rng=np.random.default_rng(p['seed_base']+case)
                n=p['trajectories_per_batch']//m
                batches=p['independent_batches']
                z=rng.uniform(-1,1,size=(batches,n))
                actions=rng.binomial(1,probability,size=(batches,n,m))
                noise=rng.standard_normal((batches,n,m))
                returns=z[...,None]+delta*actions+np.where(actions,sigmas[1],sigmas[0])*noise
                mu=z+delta*probability
                for baseline in p['baselines']:
                    b=0 if baseline=='zero' else mu[...,None]
                    gradients=(returns-b)*(actions-probability)
                    samples=estimators(returns,gradients,mu,p['tail_fraction'])
                    for method,g in samples.items():
                        true=delta*probability*(1-probability)
                        ident=f'd{delta:g}_s{sigmas[1]:g}_m{m}_{baseline}_{method}'
                        arrays[ident]=g
                        rows.append({'id':ident,'delta':delta,'sigmas':sigmas,'M':m,'N':n,
                                     'baseline':baseline,'method':method,'true_gradient':true,
                                     'mean':float(np.mean(g)),'se':float(np.std(g,ddof=1)/np.sqrt(batches)),
                                     'variance':float(np.var(g,ddof=1)),'bias':float(np.mean(g)-true),
                                     'batch_count':batches})
                case+=1
    np.savez_compressed(out/'gradient_samples.npz',**arrays)
    (out/'results.json').write_text(json.dumps({'protocol':p,'rows':rows,'runtime_seconds':time.perf_counter()-started},indent=2),encoding='utf-8')
    print(json.dumps([r for r in rows if r['sigmas'][1]==2 and r['baseline']=='oracle_task_mean'],indent=2))


if __name__=='__main__':
    main()
