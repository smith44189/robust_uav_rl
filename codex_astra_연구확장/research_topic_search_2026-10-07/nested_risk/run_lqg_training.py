import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from run_lqg_audit import tasks, exact, rollout
from run_gradient_audit import estimators, tail_mask

HERE=Path(__file__).resolve().parent


def run():
    p=json.loads((HERE/'lqg_protocol_01.json').read_text())
    cfg=json.loads((HERE/'lqg_training_protocol_01.json').read_text())
    out=HERE/'lqg_training_run_01'
    out.mkdir(exist_ok=False)
    task=tasks(p)
    alpha=p['tail_fraction']
    def evaluate(k):
        mu=exact(p,task,k)[0]
        return float(np.sort(mu)[:int(alpha*len(mu))].mean()),float(mu.mean())
    res=minimize_scalar(lambda k:-evaluate(k)[0],bounds=cfg['projection'],method='bounded',options={'xatol':1e-12})
    grid=np.linspace(*cfg['projection'],10001)
    grid_val=np.array([evaluate(k)[0] for k in grid])
    assert -res.fun >= grid_val.max()-1e-8
    optimum={'gain':float(res.x),'value':float(-res.fun),'grid_best':float(grid_val.max())}
    rows,arrays=[],{}
    started=time.perf_counter()
    for initial in cfg['initial_gains']:
        for seed_idx in range(cfg['seeds_per_initial_gain']):
            for method in cfg['methods']:
                rng=np.random.default_rng(cfg['seed_base']+seed_idx)
                k=initial
                ema=None
                hist=[]
                for t in range(cfg['updates']):
                    value,mean=evaluate(k)
                    rr,gg,mu,tg=rollout(p,task,k,cfg['replications'],1,rng)
                    g=gg['oracle_reward_to_go']
                    if method=='erm':
                        estimate=float(g.mean())
                    elif method=='lagged_task_mean':
                        estimate=float(g.mean()) if ema is None else float((tail_mask(ema,alpha)*g.mean(-1)).mean()/alpha)
                    else:
                        estimate=float(estimators(rr,g,mu[None,:],alpha)[method][0])
                    ema=rr.mean(-1) if ema is None else .8*ema+.2*rr.mean(-1)
                    hist.append((k,value,mean,estimate))
                    k=float(np.clip(k+cfg['learning_rate']/np.sqrt(1+t/40)*estimate,*cfg['projection']))
                value,mean=evaluate(k)
                ident=f'init{initial:g}_seed{seed_idx}_{method}'
                arrays[ident]=np.array(hist)
                rows.append(dict(id=ident,initial=initial,seed=seed_idx,method=method,final_gain=k,
                    final_cvar=value,final_mean=mean,regret=optimum['value']-value,
                    last40_cvar=float(np.mean(np.array(hist)[-40:,1]))))
            print(json.dumps({'initial':initial,'seed':seed_idx,'elapsed':time.perf_counter()-started}),flush=True)
    np.savez_compressed(out/'training_curves.npz',**arrays)
    groups=[]
    for initial in cfg['initial_gains']:
        for method in cfg['methods']:
            group=[r for r in rows if r['initial']==initial and r['method']==method]
            groups.append(dict(initial=initial,method=method,
                mean_final_cvar=float(np.mean([r['final_cvar'] for r in group])),
                se_final_cvar=float(np.std([r['final_cvar'] for r in group],ddof=1)/np.sqrt(len(group))),
                mean_regret=float(np.mean([r['regret'] for r in group])),
                mean_last40_cvar=float(np.mean([r['last40_cvar'] for r in group]))))
    (out/'results.json').write_text(json.dumps(dict(protocol=cfg,optimum=optimum,rows=rows,groups=groups,
        runtime_seconds=time.perf_counter()-started),indent=2),encoding='utf-8')
    print(json.dumps(groups,indent=2))


if __name__=='__main__':
    run()
