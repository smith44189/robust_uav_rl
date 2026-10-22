"""Deterministic upper-proof reduction checks; no environment observations."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np

HERE=Path(__file__).resolve().parent
checks=0;maxima={}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(ok,message):
    global checks
    checks+=1
    if not bool(ok):raise AssertionError(message)
def bound(name,lhs,rhs,tol=1e-11):
    violation=float(np.max(np.asarray(lhs)-np.asarray(rhs)));maxima[name]=max(maxima.get(name,0.),violation,0.)
    require(violation<=tol,(name,violation,tol))

def f(ell,s,alpha,e):
    return ell*np.sqrt(1-s*s)*alpha-np.sqrt(1-ell*ell)*np.sqrt(s*s*alpha*alpha+e@e)
def gradient(ell,s,alpha,e):
    R=np.sqrt(s*s*alpha*alpha+e@e);B=np.sqrt(1-ell*ell)
    return np.r_[ell*np.sqrt(1-s*s)-B*s*s*alpha/R,-B*e/R]

def occupancy(P,pi,rho,gamma):
    T=np.einsum('sa,san->sn',pi,P)
    d=np.linalg.solve(np.eye(2)-gamma*T.T,(1-gamma)*rho)
    return (d[:,None]*pi).ravel()

def geometry(P,raw,ref,rho,gamma):
    q=occupancy(P,ref,rho,gamma);D=np.sqrt(q);sigma=float(np.sqrt(q@(raw-q@raw)**2))
    v=D*(raw-q@raw)/sigma
    E=np.asarray([[1,1,0,0],[0,0,1,1]])-gamma*P.reshape(4,2).T
    A=E*D;projector=np.eye(4)-A.T@np.linalg.solve(A@A.T,A)
    w=projector@v;c=float(np.linalg.norm(w));u=w/c;s=np.sqrt(max(0,1-c*c))
    return dict(q=q,D=D,v=v,sigma=sigma,E=E,projector=projector,c=c,s=s,u=u)

def coords(g,mu):
    z=(mu-g['q'])/g['D'];alpha=float(z@g['u']);e=z-alpha*g['u']
    return z,alpha,e
def values(g,mu,rs):
    z=(mu-g['q'])/g['D'];x=g['v']@z;y=np.linalg.norm(z-x*g['v'])
    return rs*x-np.sqrt(1-rs*rs)*y

def main():
    start=time.perf_counter();rng=np.random.default_rng(518030)
    old_names=['../geometry_certification_2026-10-14/geometry_safe_transfer.md',
               '../calibration_robustness_2026-10-14/nearcritical_same_optimum.md',
               '../joint_regime_varying_q_2026-10-14/anisotropic_transfer.md']
    old_hashes={name:sha(HERE/name) for name in old_names}
    ell=1/np.sqrt(2);B0=np.sqrt(1-ell*ell);a0=.2;Z=2.;Lalpha=3.;Le=4.;Kx=5.
    coordinate_pairs=0
    for kappa in [0.,.001,.01]:
        smin,smax=ell-kappa,ell+kappa;cmin=np.sqrt(1-smax*smax)
        b=Z*kappa/cmin;Ke=np.sqrt(2*smax*Z/cmin+1/cmin**2)
        LH=2*B0/(smin*a0);Cn=Z/cmin
        for _ in range(2500):
            sq,sp=rng.uniform(smin,smax,2) if kappa else (ell,ell)
            aq=rng.uniform(a0,1.5);e=rng.normal(size=3);e*=rng.uniform(0,.25)/max(np.linalg.norm(e),1e-300)
            eps=10**rng.uniform(-10,-2);da=rng.uniform(-1,1)*Lalpha*eps
            de=rng.normal(size=3);de*=rng.uniform(0,1)*Le*eps/max(np.linalg.norm(de),1e-300)
            ap=aq+da;ep=e+de;t=max(0.,-f(ell,sq,aq,e))
            require(ap>=a0/2 and t+b<=1,'Taylor domain and near-safe budget')
            bound('quadratic_near_safe_error_bound',np.linalg.norm(e),Ke*np.sqrt(t+b))
            dx=np.r_[da,de];dq=f(ell,sq,ap,ep)-f(ell,sq,aq,e)
            bound('C11_Taylor_remainder',abs(dq-gradient(ell,sq,aq,e)@dx),.5*LH*(dx@dx))
            taylor=LH*Ke*Kx*np.sqrt(t+b)*eps+.5*LH*Kx*Kx*eps*eps+kappa*Lalpha/cmin*eps+Cn*abs(sp-sq)
            bound('abstract_Taylor_safety_transfer',abs(f(ell,sp,ap,ep)-f(ell,sq,aq,e)),taylor)
            kd=2*B0*(Lalpha+Le/smin)/a0
            direct=kd*Ke*np.sqrt(t+b)*eps+kd*Le*eps*eps+kappa*Lalpha/cmin*eps+Cn*abs(sp-sq)
            bound('existing_coordinate_safety_transfer',abs(f(ell,sp,ap,ep)-f(ell,sq,aq,e)),direct)
            simplified=(kd*Ke+Lalpha/Z)*np.sqrt(t+b)*eps+kd*Le*eps*eps+Cn*abs(sp-sq)
            bound('bias_absorption',direct,simplified)
            # Hessian of the norm is computed independently at the actual coordinate.
            A=np.diag(np.r_[sq,np.ones(3)]);xx=np.r_[aq,e];v=A@xx;R=np.linalg.norm(v)
            Hess=-B0*A.T@(np.eye(4)/R-np.outer(v,v)/R**3)@A
            bound('explicit_Hessian_operator_bound',np.linalg.norm(Hess,2),LH)
            coordinate_pairs+=1
    repair_fixtures=0
    for _ in range(10000):
        eta=10**rng.uniform(-8,-.30103);b=rng.uniform(0,.95)*eta;Delta=rng.uniform(0,1)*(eta-b)
        beta=eta-Delta;lam=2*Delta/(eta+Delta-b)
        require(0<=lam<=1+1e-15,'convex anchor weight')
        bound('anchor_budget_identity',abs((1-lam)*(eta+Delta)+lam*b-beta),0.,1e-15)
        slack=rng.uniform(0,1);Rstar=rng.uniform(0,1);M=rng.uniform(0,1)
        Rx=Rstar+slack;Ra=Rstar+M
        bound('convex_regret_anchor_cost',((1-lam)*Rx+lam*Ra)-Rx,lam*M)
        rho=.4;rhoD=.3;Cgap=2.
        bb=rho*eta;dd=rhoD*eta
        exact=2*dd/(eta+dd-bb)*(Cgap*np.sqrt(eta+dd+bb)+bb)
        H=2*(Cgap*np.sqrt(1+rho+rhoD)+rho)/(1-rho)
        bound('narrow_tube_anchor_conditioning',exact,H*dd/np.sqrt(eta))
        repair_fixtures+=1
    # Fixed raw/reference, two model parameters, independently computed actual flows.
    g=np.asarray([1,1,-1,-1])/2;bv=np.asarray([1,-1,1,-1])/2
    n=(-17*g+4*bv)/np.sqrt(305);m=(4*g+17*bv)/np.sqrt(305);raw=2*(n+m)/np.sqrt(2)
    ref=np.full((2,2),.5);rho=np.full(2,.5);gamma=.8;q0=.2;sigma0=.8;B=gamma/(1-gamma)
    Rmax=max(abs(raw));W=2*Rmax/sigma0;Cw=Rmax/sigma0+3*Rmax**3/sigma0**3
    Lz=B*(2/np.sqrt(q0)+Z/(2*q0));Cv=B*(W/(2*np.sqrt(q0))+Cw)
    CA=gamma+(np.sqrt(2)+gamma*np.sqrt(4))*B/(2*np.sqrt(q0));lambda0=(1-gamma)*np.sqrt(q0/2)
    CPi=2*CA/lambda0;Lc=Cv+CPi;kappa=.02;smin,smax=ell-kappa,ell+kappa
    cmin=np.sqrt(1-smax*smax);cmax=np.sqrt(1-smin*smin);Cu=2*Lc/cmin
    La=Lz+Z*Cu;Lee=Lz+2*Z*Cu;LF=2*Lz+3*Z*Cv;Ls=cmax*Lc/smin
    Ke=np.sqrt(2*smax*Z/cmin+1/cmin**2);bb=Z*kappa/cmin;Cn=Z/cmin
    kd=2*B0*(La+Lee/smin)/a0;aa=kd*Ke+La/Z;dd=kd*Lee
    def model(t):
        p=np.asarray([[.2+t[0],.4],[.6,.8+t[1]]]);return np.stack((1-p,p),axis=2)
    deployment_pairs=0;qrecords=[];rgrid=np.linspace(ell,.9,101)
    for _ in range(300):
        tq=rng.uniform(-.005,.005,2);tp=tq+rng.uniform(-1,1,2)*10**rng.uniform(-10,-6)
        P,Q=model(tp),model(tq);gp,gq=geometry(P,raw,ref,rho,gamma),geometry(Q,raw,ref,rho,gamma)
        for gg in [gp,gq]:
            require(min(gg['q'])>=q0 and gg['sigma']>=sigma0 and smin<=gg['s']<=smax,'tested population public floors')
        # A feasible off-axis nominal occupancy, not an optimizer selected by KKT.
        evec=gq['projector']@rng.normal(size=4);evec-=gq['u']*(gq['u']@evec)
        evec*=rng.uniform(0,.01)/max(np.linalg.norm(evec),1e-300)
        muq=gq['q']+gq['D']*(rng.uniform(.3,.5)*gq['u']+evec)
        require(muq.min()>0,'constructed nominal occupancy nonnegative')
        pi=muq.reshape(2,2);pi=pi/pi.sum(1)[:,None]
        close_mu=occupancy(Q,pi,rho,gamma);bound('nominal_stationary_realization',np.linalg.norm(close_mu-muq),0.)
        mup=occupancy(P,pi,rho,gamma);zq,aq,eq=coords(gq,muq);zp,ap,ep=coords(gp,mup)
        eps=float(np.max(np.sum(abs(P-Q),axis=2)));en=abs(gp['s']-gq['s'])
        require(eps<=a0/(2*La) and aq>=a0 and ap>=a0/2,'actual transfer local entry')
        bound('actual_occupancy_transport',np.linalg.norm(mup-muq,1),B*eps)
        bound('actual_reference_q_transport',np.linalg.norm(gp['q']-gq['q'],1),B*eps)
        bound('actual_whitening_transport',np.linalg.norm(zp-zq),Lz*eps)
        bound('actual_proxy_axis_transport',np.linalg.norm(gp['v']-gq['v']),Cv*eps)
        bound('actual_tangent_axis_transport',np.linalg.norm(gp['u']-gq['u']),Cu*eps)
        bound('actual_alpha_transport',abs(ap-aq),La*eps)
        bound('actual_perpendicular_transport',np.linalg.norm(ep-eq),Lee*eps)
        bound('actual_critical_transport',en,Ls*eps)
        fq,fp=values(gq,muq,rgrid),values(gp,mup,rgrid)
        bound('actual_uniform_value_transport',abs(fp-fq),LF*eps)
        t=max(0.,-fq[0]);require(t+bb<=1,'near-safe actual test range')
        modulus=min(LF*eps,aa*np.sqrt(t+bb)*eps+dd*eps*eps+Cn*en)
        bound('actual_calibration_sensitive_transfer',abs(fp[0]-fq[0]),modulus)
        qrecords.extend([gp['q'],gq['q']]);deployment_pairs+=1
    qrecords=np.asarray(qrecords);require(np.max(np.ptp(qrecords,axis=0))>1e-4,'actual reference q is genuinely varying')
    # Nonunique full optimizers: F_r(alpha,e)=-e^2 for every r on a rectangle.
    # R=e^2, all (alpha,0) optimize; Hessian is singular along the whole optimizer set.
    optimizers=np.c_[np.linspace(.25,1,101),np.zeros(101)]
    require(np.unique(optimizers,axis=0).shape[0]==101,'distinct exact optimizer witnesses')
    bound('nonunique_exact_regret',optimizers[:,1]**2,0.,0.)
    bound('nonunique_exact_safety',abs(-optimizers[:,1]**2),0.,0.)
    Hess=np.diag([0.,-2.]);require(np.linalg.det(Hess)==0,'no nonsingular optimizer Hessian')
    for name,digest in old_hashes.items():require(sha(HERE/name)==digest,'frozen proof unchanged '+name)
    result=dict(status='passed',checks=checks,coordinate_pairs=coordinate_pairs,anchor_repair_fixtures=repair_fixtures,
                actual_varying_q_deployment_pairs=deployment_pairs,actual_q_coordinate_range=np.ptp(qrecords,axis=0).tolist(),
                nonunique_optimizer_witnesses=len(optimizers),maximum_positive_violations=maxima,
                sources={name:sha(HERE/name) for name in ['abstract_modulus_reduction.md','abstract_modulus_reduction_checks.py']},
                frozen_proofs_read_and_unchanged=old_hashes,environment_transition_queries=0,
                deterministic_fixtures_not_experimental_samples=True,optimizer_trajectory_or_regular_KKT_assumption_used=False,
                formal_directed_rounding_proof=False,seconds=time.perf_counter()-start)
    (HERE/'abstract_modulus_reduction_checks.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
