import json
import time
from pathlib import Path
import numpy as np
from run_boundary_audit import data, kernel, weight, soft_quantile
from run_gradient_audit import tail_mask

HERE=Path(__file__).resolve().parent


def moments(mu,g,pred,gpred,w,kh,kappa,sigma,m):
    rr=np.stack([mu+4*g*(a-.5)+sigma*e for a in (0,1) for e in (-1,1)],axis=1)
    ss=np.array([a-.5 for a in (0,1) for e in (-1,1)])
    hh=rr*ss[None,:]
    ff=w[:,None]*(hh-kappa)-kh[:,None]*(gpred-kappa)[:,None]*(rr-pred[:,None])
    mean=ff.mean(-1)
    second=mean**2+ff.var(-1)/m
    return mean,second


def run():
    base=json.loads((HERE/'boundary_protocol_01.json').read_text())
    cfg=json.loads((HERE/'active_boundary_protocol_01.json').read_text())
    out=HERE/'active_boundary_run_01'
    out.mkdir(exist_ok=False)
    rows,arrays=[],{}
    started=time.perf_counter()
    max_q_error=0.
    for ni,n in enumerate(cfg['training_tasks']):
        storage={}
        for ds in range(cfg['datasets']):
            rng=np.random.default_rng(cfg['seed_base']+10000*ni+ds)
            f,r,obs,_,_=data(n,base,rng)
            beta_mu=np.linalg.lstsq(f,r,rcond=None)[0]
            beta_g=np.linalg.lstsq(f,obs,rcond=None)[0]
            xv=rng.uniform(-1,1,(cfg['candidate_pool_size'],2))
            fe=np.column_stack([np.ones(len(xv)),xv])
            pred=fe@beta_mu
            gp=fe@beta_g
            # True pool outcomes below are evaluation-only. Proposals use pred/gp.
            mu=xv[:,0]
            g=fe@np.array(base['gradient_coefficients'])
            size=len(mu)
            for alpha in cfg['tail_fractions']:
                truth=float(np.mean(tail_mask(mu,alpha)*g)/alpha)
                hard=tail_mask(pred,alpha)
                mm,ss=moments(mu,g,pred,gp,hard,np.zeros(size),0.,base['reward_noise_sigma'],cfg['replications_per_query'])
                est=mm.mean()/alpha
                variance=(ss.mean()-mm.mean()**2)/(cfg['evaluation_queries']*alpha**2)
                storage.setdefault((alpha,0.,'hard_plugin_uniform'),[]).append([est-truth,variance,(est-truth)**2+variance])
                for h in cfg['bandwidths']:
                    quant=soft_quantile(pred,h,alpha)
                    ww=weight((pred-quant)/h)
                    kh=kernel((pred-quant)/h)/h
                    kp=float(np.sum(kh*gp)/kh.sum())
                    mm,ss=moments(mu,g,pred,gp,ww,np.zeros(size),kp,base['reward_noise_sigma'],cfg['replications_per_query'])
                    est=kp+mm.mean()/alpha
                    variance=(ss.mean()-mm.mean()**2)/(cfg['evaluation_queries']*alpha**2)
                    storage.setdefault((alpha,h,'soft_plugin_uniform'),[]).append([est-truth,variance,(est-truth)**2+variance])
                    mm,ss=moments(mu,g,pred,gp,ww,kh,kp,base['reward_noise_sigma'],cfg['replications_per_query'])
                    est=kp+mm.mean()/alpha
                    scores={'uniform':np.ones(size),'low_value_tail':hard,'boundary_only':kh,
                            'boundary_gradient_contrast':kh*np.abs(gp-kp)}
                    for sampler,score in scores.items():
                        mix=cfg['uniform_proposal_fraction']
                        qq=mix/size+(1-mix)*score/score.sum()
                        max_q_error=max(max_q_error,abs(qq.sum()-1))
                        variance=(np.sum(ss/(size**2*qq))-mm.mean()**2)/(cfg['evaluation_queries']*alpha**2)
                        assert variance>=-1e-12
                        storage.setdefault((alpha,h,'corrected_'+sampler),[]).append([est-truth,variance,(est-truth)**2+variance])
        for (alpha,h,method),values in storage.items():
            vv=np.array(values)
            ident=f'n{n}_a{alpha:g}_h{h:g}_{method}'
            arrays[ident]=vv
            rows.append(dict(id=ident,n_train=n,alpha=alpha,h=h,method=method,
                mean_bias=float(vv[:,0].mean()),mean_squared_bias=float((vv[:,0]**2).mean()),
                mean_query_variance=float(vv[:,1].mean()),mean_mse=float(vv[:,2].mean()),
                se_mse=float(vv[:,2].std(ddof=1)/np.sqrt(len(vv)))))
        print(json.dumps({'n_train':n,'elapsed':time.perf_counter()-started}),flush=True)
    np.savez_compressed(out/'conditional_moments.npz',**arrays)
    (out/'results.json').write_text(json.dumps(dict(protocol=cfg,rows=rows,max_proposal_sum_error=max_q_error,
        runtime_seconds=time.perf_counter()-started),indent=2),encoding='utf-8')
    print(json.dumps({'rows':len(rows),'runtime_seconds':time.perf_counter()-started}))


if __name__=='__main__':
    run()
