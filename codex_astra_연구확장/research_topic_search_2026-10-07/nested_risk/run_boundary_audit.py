import json
import time
from pathlib import Path
import numpy as np
from run_gradient_audit import tail_mask

HERE=Path(__file__).resolve().parent


def kernel(u):
    return np.where(np.abs(u)<1, .75*(1-u*u), 0.)


def weight(u):
    return np.where(u<=-1,1.,np.where(u>=1,0.,.5-.75*u+.25*u**3))


def soft_quantile(values,h,alpha):
    low,high=values.min()-h,values.max()+h
    for _ in range(35):
        mid=(low+high)/2
        if weight((values-mid)/h).mean()<alpha:
            low=mid
        else:
            high=mid
    return (low+high)/2


def data(n,p,rng):
    xv=rng.uniform(-1,1,(n,2))
    feat=np.column_stack([np.ones(n),xv])
    g=feat@np.array(p['gradient_coefficients'])
    act=rng.integers(0,2,(n,p['replications']))
    eps=2*rng.integers(0,2,act.shape)-1
    rr=xv[:,0,None]+4*g[:,None]*(act-.5)+p['reward_noise_sigma']*eps
    hh=rr*(act-.5)
    return feat,rr.mean(-1),hh.mean(-1),xv[:,0],g


def run():
    p=json.loads((HERE/'boundary_protocol_01.json').read_text())
    out=HERE/'boundary_run_01'
    out.mkdir(exist_ok=False)
    alpha=p['tail_fraction']
    coeff=p['gradient_coefficients']
    true=coeff[0]-coeff[1]/2
    arrays,rows={},[]
    started=time.perf_counter()
    max_mass_error=0.
    for ni,n in enumerate(p['training_tasks']):
        values={('hard_model_selection',0.):[],('true_mean_selection_oracle',0.):[]}
        fit_errors=[]
        for h in p['bandwidths']:
            values[('soft_model_selection',h)]=[]
            values[('soft_boundary_corrected',h)]=[]
        for ds in range(p['independent_datasets']):
            rng=np.random.default_rng(p['seed_base']+10000*ni+ds)
            f,r,gobs,mu,g=data(n,p,rng)
            beta_mu=np.linalg.lstsq(f,r,rcond=None)[0]
            beta_g=np.linalg.lstsq(f,gobs,rcond=None)[0]
            fe,re,he,mue,ge=data(p['evaluation_tasks'],p,rng)
            pred=fe@beta_mu
            gp=fe@beta_g
            fit_errors.append((np.mean((pred-mue)**2),np.mean((gp-ge)**2)))
            values[('hard_model_selection',0.)].append(float(np.mean(tail_mask(pred,alpha)*he)/alpha))
            values[('true_mean_selection_oracle',0.)].append(float(np.mean(tail_mask(mue,alpha)*he)/alpha))
            for h in p['bandwidths']:
                q=soft_quantile(pred,h,alpha)
                u=(pred-q)/h
                w=weight(u)
                kh=kernel(u)/h
                kappa=float(np.sum(kh*gp)/kh.sum())
                plug=kappa+np.mean(w*(he-kappa))/alpha
                corrected=kappa+np.mean(w*(he-kappa)-kh*(gp-kappa)*(re-pred))/alpha
                values[('soft_model_selection',h)].append(float(plug))
                values[('soft_boundary_corrected',h)].append(float(corrected))
                max_mass_error=max(max_mass_error,abs(w.mean()-alpha))
        arrays[f'n{n}_fit_mse']=np.array(fit_errors)
        for (method,h),vv in values.items():
            vv=np.array(vv)
            ident=f'n{n}_h{h:g}_{method}'
            arrays[ident]=vv
            smooth_true=true+coeff[1]*h*h/10
            rows.append(dict(id=ident,training_tasks=n,evaluation_tasks=p['evaluation_tasks'],h=h,method=method,
                true_hard_gradient=true,true_soft_gradient=smooth_true,
                mean=float(vv.mean()),se=float(vv.std(ddof=1)/np.sqrt(len(vv))),bias=float(vv.mean()-true),
                variance=float(vv.var(ddof=1)),mse=float(np.mean((vv-true)**2)),
                mse_to_soft_target=float(np.mean((vv-smooth_true)**2))))
        print(json.dumps({'training_tasks':n,'elapsed':time.perf_counter()-started}),flush=True)
    np.savez_compressed(out/'samples.npz',**arrays)
    (out/'results.json').write_text(json.dumps(dict(protocol=p,rows=rows,max_soft_mass_error=max_mass_error,
        runtime_seconds=time.perf_counter()-started),indent=2),encoding='utf-8')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    run()
