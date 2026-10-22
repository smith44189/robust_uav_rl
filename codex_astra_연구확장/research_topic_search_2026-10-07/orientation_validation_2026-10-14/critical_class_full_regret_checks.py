"""Population checks for generic critical-class max-ray upper lemmas."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
checks=0;max_error=0.
def close(a,b,tol=3e-11):
    global checks,max_error
    checks+=1;gap=float(np.max(abs(np.asarray(a)-np.asarray(b))))
    max_error=max(max_error,gap);assert gap<=tol,(a,b,gap)
def sha(name):return hashlib.sha256((HERE/name).read_bytes()).hexdigest()
def occupancy(P,pi,rho,gamma):
    T=np.einsum('sa,san->sn',pi,P)
    d=np.linalg.solve(np.eye(len(rho))-gamma*T.T,(1-gamma)*rho)
    return (d[:,None]*pi).ravel()
def geo(P,R,ref,rho,gamma):
    S,A,_=P.shape;q=occupancy(P,ref,rho,gamma);D=np.sqrt(q)
    sigma=np.sqrt(q@(R-q@R)**2);w=(R-q@R)/sigma
    E=np.repeat(np.eye(S),A,axis=1)-gamma*P.reshape(S*A,S).T
    matrix=E*D[None,:];row,_=np.linalg.qr(matrix.T);Pi=np.eye(S*A)-row@row.T
    v=D*w;projected=Pi@v;c=np.linalg.norm(projected);u=projected/c
    ray=float(np.min(D[u<0]/(-u[u<0])))
    return {'q':q,'D':D,'sigma':sigma,'v':v,'E':E,'Pi':Pi,'c':c,'s':np.sqrt(max(0,1-c*c)),'u':u,'tau':ray}
def bounds(S,A,gamma,q0,sigma0,c0,s0,Rmax,ell,high):
    B=gamma/(1-gamma);qb=q0/2;sb=sigma0/np.sqrt(2);cb=c0/2
    W=2*Rmax/sb;Cw=Rmax/sb+3*Rmax**3/sb**3
    Cv=B*(W/(2*np.sqrt(qb))+Cw)
    CA=gamma+(np.sqrt(A)+gamma*np.sqrt(S*A))*B/(2*np.sqrt(qb))
    lam=(1-gamma)*np.sqrt(qb/S);CPi=2*CA/lam;T=Cv+CPi;Cu=2*T/cb
    Z=np.sqrt(1/qb-1);tmin=np.sqrt(qb);g0=tmin/Z
    Cdeploy=B*(2/np.sqrt(qb)+Z/(2*qb));Cstar=Cdeploy+Z*Cu
    Ctau=B/(np.sqrt(qb)*g0)+2*Z*Cu/g0;Cmodel=Cstar+Ctau
    Csafe=Cstar*Cstar/(s0*tmin)
    cstar=np.sqrt(1-ell*ell);ah=high*cstar-np.sqrt(1-high*high)*ell
    Ce=np.sqrt(2*ell*Z/cstar+1/(cstar*cstar));Ceta=ah*Ce/g0
    floor=min(q0/(2*B),sigma0*sigma0/(6*Rmax*Rmax*B),c0/(2*T))
    local=min(floor,tmin/(2*Cstar),g0/(2*Cu))
    return {'qbar':qb,'sigmabar':sb,'cbar':cb,'Z':Z,'tmin':tmin,'g0':g0,
        'Cv':Cv,'Cu':Cu,'T':T,'Cstar':Cstar,'Ctau':Ctau,'Cmodel':Cmodel,'Csafe':Csafe,
        'Ce':Ce,'Ceta':Ceta,'floor_error':floor,'local_error':local,'ah':ah}
def main():
    rng=np.random.default_rng(27424005);gamma=.6;ell=1/np.sqrt(2);high=.9
    pairs=0;eta_probes=0;source_models=0;examples=[];class_violating_hats=0
    for S in [3,5]:
        A=2;ref=np.ones((S,A))/2;rho=np.ones(S)/S;q0=(1-gamma)/(S*A)
        for index in range(6):
            P=rng.dirichlet(np.ones(S),size=(S,A));q=occupancy(P,ref,rho,gamma)
            E=np.repeat(np.eye(S),A,axis=1)-gamma*P.reshape(S*A,S).T
            row,_=np.linalg.qr((E*np.sqrt(q)[None,:]).T);Pi=np.eye(S*A)-row@row.T
            noise=rng.normal(size=S*A);normal=row@(row.T@noise);normal-=np.sqrt(q)*(np.sqrt(q)@normal);normal/=np.linalg.norm(normal)
            tangent=Pi@rng.normal(size=S*A);tangent/=np.linalg.norm(tangent)
            # A separate known-proxy population fixture for each MDP. Proxy stays
            # fixed for that fixture's true/empirical-model perturbation pair.
            R=(normal+tangent)/(np.sqrt(2)*np.sqrt(q))
            true=geo(P,R,ref,rho,gamma);close(true['c'],ell);close(true['sigma'],1)
            constants=bounds(S,A,gamma,q0,1.,.5,.5,max(abs(R)),ell,high)
            assert constants['ah']>0;source_models+=1
            another=rng.dirichlet(np.ones(S),size=(S,A))
            for fraction in [.01,.1,.4]:
                mixing=fraction*constants['local_error']/2
                Phat=(1-mixing)*P+mixing*another;hat=geo(Phat,R,ref,rho,gamma)
                error=np.max(abs(P-Phat).sum(2));assert error<=constants['local_error']
                assert hat['q'].min()>=constants['qbar']-1e-12
                assert hat['sigma']>=constants['sigmabar'] and hat['c']>=constants['cbar']
                if abs(hat['c']-ell)>1e-12:class_violating_hats+=1
                assert constants['tmin']<=hat['tau']<=constants['Z']
                assert abs(hat['tau']-true['tau'])<=constants['Ctau']*error+2e-12
                nominal=hat['q']+hat['D']*hat['tau']*hat['u']
                assert nominal.min()>=-1e-12
                pi=np.maximum(nominal,0).reshape(S,A);pi/=pi.sum(1)[:,None]
                actual=occupancy(P,pi,rho,gamma);z=(actual-true['q'])/true['D']
                z0=true['tau']*true['u']
                assert np.linalg.norm(z-z0)<=constants['Cmodel']*error+2e-11
                alpha=true['u']@z;e=z-alpha*true['u'];s=true['s'];c=true['c']
                assert alpha>=constants['tmin']/2-1e-11
                loss=c*(e@e)/(np.sqrt(s*s*alpha*alpha+e@e)+s*alpha)
                assert loss<=constants['Csafe']*error*error+2e-11
                close(true['E']@actual,(1-gamma)*rho);pairs+=1
            eaxis=true['Pi']@rng.normal(size=S*A);eaxis-=true['u']*(true['u']@eaxis);eaxis/=np.linalg.norm(eaxis)
            for eta in [1e-6,1e-4,.001]:
                for sign in [-1,1]:
                    e=.1*np.sqrt(eta)*sign*eaxis
                    limits=(true['D'][true['u']<0]+e[true['u']<0])/(-true['u'][true['u']<0])
                    alpha=float(min(limits));z=alpha*true['u']+e
                    mu=true['q']+true['D']*z
                    assert mu.min()>=-2e-12 and alpha>0
                    close(true['E']@mu,(1-gamma)*rho)
                    loss=true['c']*(e@e)/(np.sqrt(true['s']**2*alpha**2+e@e)+true['s']*alpha)
                    assert loss<=eta+1e-12
                    assert np.linalg.norm(e)<=constants['Ce']*np.sqrt(eta)
                    assert alpha<=true['tau']+np.linalg.norm(e)/constants['g0']+1e-12
                    x=true['v']@z;y=np.linalg.norm(z-x*true['v'])
                    highvalue=high*x-np.sqrt(1-high*high)*y
                    M0=constants['ah']*true['tau']
                    assert highvalue-M0<=constants['Ceta']*np.sqrt(eta)+1e-12
                    eta_probes+=1
            if index==0:examples.append({'states':S,'actions':A,'public_q0':q0,'proxy_Rmax':max(abs(R)),'constants':constants})
    # Facet ties: ratio minimum is Lipschitz although its derivative has a kink.
    qt=np.ones(4)/4;u0=np.array([1.,1.,-1.,-1.])/2;split=np.array([0.,0.,-1.,1.])/np.sqrt(2)
    ties=[]
    for angle in [-.05,-.01,-.001,0,.001,.01,.05]:
        u=np.cos(angle)*u0+np.sin(angle)*split
        limit=float(min(np.sqrt(qt[u<0])/(-u[u<0])))
        close(limit,1/(np.cos(angle)+np.sqrt(2)*abs(np.sin(angle))))
        assert abs(limit-1)<=2*abs(angle)+1e-12
        ties.append({'angle':angle,'maximum_ray_length':limit,'active_coordinates':np.where(abs(np.sqrt(qt)/(-np.where(u<0,u,np.nan))-limit)<1e-12)[0].tolist()})
    report={'status':'passed','checks':checks,'maximum_numeric_error':max_error,
        'population_true_models':source_models,'actual_max_ray_deployment_pairs':pairs,
        'estimated_models_with_noncritical_c':class_violating_hats,'eta_safe_boundary_probes':eta_probes,
        'facet_tie_fixture':ties,'constant_examples':examples,
        'environment_transition_samples':0,'producer_code_imported':False,
        'scope':['Checks validate finite deterministic upper lemmas, not a new empirical learned-policy experiment.','Each population fixture has its own fixed known proxy; these fixtures are not one common dataset or a claim of uniform calibration across unrelated proxies.','Estimated models need not have the true critical scalar.','Actual occupancy is recomputed after policy conversion at an estimated facet endpoint.','Eta-safe full optimum is not numerically solved here; the full-regret bound follows the analytic comparator argument.','Public floor and local-entry constants can be extremely conservative.','Generic bounded reward scaling requires s<=sqrt(q0)/2 for the whole reward ambiguity class.'],
        'sources':{'critical_class_full_regret.md':sha('critical_class_full_regret.md'),'critical_class_full_regret_checks.py':sha('critical_class_full_regret_checks.py')}}
    target=HERE/'critical_class_full_regret.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
