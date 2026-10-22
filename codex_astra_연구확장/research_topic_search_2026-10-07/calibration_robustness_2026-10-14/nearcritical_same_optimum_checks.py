"""Deterministic near-critical proof checks, with no environment samples."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.linalg import null_space

ROOT=Path(__file__).resolve().parent
CHECKS=0
MAX_ERROR=0.
GAMMA=.8
ELL=1/np.sqrt(2)
HIGH=.9
G=np.array([1.,1.,-1.,-1.])/2
BASIS_B=np.array([1.,-1.,1.,-1.])/2
K=np.array([1.,-1.,-1.,1.])/2
N=(-17*G+4*BASIS_B)/np.sqrt(305)
M=(4*G+17*BASIS_B)/np.sqrt(305)
V=(N+M)/np.sqrt(2)
RAW=2*V
PLANE=(M-N)/np.sqrt(2)
STATE=np.array([[1.,1.,0.,0.],[0.,0.,1.,1.]])
PBASE=np.array([[.8,.6,.4,.2],[.2,.4,.6,.8]])
EBASE=STATE-GAMMA*PBASE


def check(ok,label):
    global CHECKS
    CHECKS+=1
    if not bool(ok):raise AssertionError(label)


def close(a,b,label,tol=5e-11):
    global MAX_ERROR
    error=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    MAX_ERROR=max(MAX_ERROR,error)
    check(error<=tol,f'{label}: {error}')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def rotate(theta):
    return np.eye(4)+(np.cos(theta)-1)*(np.outer(PLANE,PLANE)+np.outer(K,K))+np.sin(theta)*(np.outer(K,PLANE)-np.outer(PLANE,K))


def normal(phi):
    return np.eye(4)+(np.cos(phi)-1)*(np.outer(N,N)+np.outer(M,M))+np.sin(phi)*(np.outer(N,M)-np.outer(M,N))


def family(theta,phi):
    # Composition order is important: S_phi R_theta, not R_theta S_phi.
    E=EBASE@normal(phi)@rotate(theta)
    return ((STATE-E)/GAMMA).T.reshape(2,2,2)


def occupancy(P,pi):
    T=np.einsum('sa,sat->st',pi,P)
    d=np.linalg.solve(np.eye(2)-GAMMA*T.T,np.full(2,.1))
    return (d[:,None]*pi).ravel()


def context(P):
    check(np.min(P)>0 and np.max(P)<1,'strict transition support')
    close(P.sum(axis=2),1.,'stochastic transition rows')
    q=occupancy(P,np.full((2,2),.5))
    w=RAW-q@RAW;sigma=np.sqrt(q@w**2);v=np.sqrt(q)*w/sigma
    E=STATE-GAMMA*P.reshape(4,2).T
    basis=null_space(E*np.sqrt(q)[None,:])
    proj=basis@(basis.T@v);c=np.linalg.norm(proj);s=np.sqrt(1-c*c);u=proj/c
    orth=basis[:,0]-u*(u@basis[:,0])
    if np.linalg.norm(orth)<1e-5:orth=basis[:,1]-u*(u@basis[:,1])
    orth/=np.linalg.norm(orth)
    tau=min(np.sqrt(q[u<0])/(-u[u<0]))
    return {'P':P,'q':q,'sigma':sigma,'v':v,'E':E,'c':c,'s':s,'u':u,'orth':orth,'tau':tau}


def parts(ctx,mu):
    z=(mu-ctx['q'])/np.sqrt(ctx['q']);alpha=ctx['u']@z
    return z,float(alpha),z-alpha*ctx['u']


def own_G(ctx,alpha,e):
    d=np.sqrt(ctx['s']**2*alpha**2+e@e)
    if alpha>=0 and d+ctx['s']*alpha>0:return -ctx['c']*(e@e)/(d+ctx['s']*alpha)
    return ctx['c']*(ctx['s']*alpha-d)


def F(ctx,alpha,e,r):
    return r*ctx['c']*alpha-np.sqrt(1-r*r)*np.sqrt(ctx['s']**2*alpha**2+e@e)


def on_public_boundary(ctx,alpha,t,sign=1):
    e2=((ELL*ctx['c']*alpha+t)/np.sqrt(1-ELL*ELL))**2-ctx['s']**2*alpha**2
    check(e2>=-1e-12,'public boundary exists above ray loss')
    e=sign*np.sqrt(max(0.,e2))*ctx['orth']
    mu=ctx['q']+np.sqrt(ctx['q'])*(alpha*ctx['u']+e)
    return mu,e


def get_constants(q0,sigma0,kappa,a0=.1):
    sm=ELL-kappa;sp=ELL+kappa;cm=np.sqrt(1-sp*sp);cp=np.sqrt(1-sm*sm)
    Z=np.sqrt(1/q0-1);B=GAMMA/(1-GAMMA);R=np.max(np.abs(RAW))
    Cv=B*(R/sigma0/np.sqrt(q0)+R/sigma0+3*R**3/sigma0**3)
    CA=GAMMA+(np.sqrt(2)+2*GAMMA)*B/(2*np.sqrt(q0))
    Lc=Cv+2*CA/((1-GAMMA)*np.sqrt(q0/2));Ls=cp/sm*Lc;Cu=2*Lc/cm
    Lz=B*(2/np.sqrt(q0)+Z/(2*q0));La=Lz+Z*Cu;Le=Lz+2*Z*Cu
    Ke=np.sqrt(2*sp*Z/cm+1/cm**2)
    Kd=2*cp/a0*(La+Le/sm)+Lc+cp*Ls/sm
    ahmax=HIGH*cp-np.sqrt(1-HIGH*HIGH)*sm
    return {'smin':sm,'smax':sp,'cmin':cm,'cmax':cp,'Z':Z,'b':Z*kappa/cm,
            'Lz':Lz,'La':La,'Le':Le,'Lc':Lc,'Ls':Ls,'Cu':Cu,'Ke':Ke,
            'A':Kd*Ke,'D':Kd*Le,'LF':2*Lz+3*Z*Cv,'a0':a0,
            'Cgap':ahmax*Ke/(np.sqrt(q0)/Z)}


def main():
    protected=[]
    for dirname in ['geometry_certification_2026-10-14','orientation_validation_2026-10-14']:
        protected.extend(p for p in (ROOT.parent/dirname).glob('*') if p.is_file())
    before={str(p):sha(p) for p in protected}
    models=[]
    for theta in [-.06,0.,.06]:
        for phi in [-1e-4,0.,1e-4]:
            ctx=context(family(theta,phi))
            close(ctx['q'],.25,'structured family reference q')
            close(ctx['s'],(np.cos(phi)+np.sin(phi))/np.sqrt(2),'Sphi Rtheta critical value')
            close(ctx['c'],(np.cos(phi)-np.sin(phi))/np.sqrt(2),'Sphi Rtheta projected fraction')
            ctx['tag']={'theta':theta,'phi':phi};models.append(ctx)
    # Two additional valid population MDPs vary q as well as critical value.
    for shift in [-1e-4,1e-4]:
        P=family(0.,0.);P[0,0,1]+=shift;P[0,0,0]-=shift
        ctx=context(P);ctx['tag']={'varying_q_row_shift':shift};models.append(ctx)
    constants=get_constants(.22,.85,.0002)
    b=constants['b']
    for ctx in models:
        check(abs(ctx['s']-ELL)<=.0002,'common near-critical class')
        check(ctx['q'].min()>=.22 and ctx['sigma']>=.85,'public floors')
    check(np.ptp(np.stack([x['q'] for x in models]),axis=0).max()>1e-6,'q genuinely varies')

    pairs=0;nonaxis=0;max_local_ratio=0.
    for Q in models:
        for eta in [.003,.006,.02]:
            check(b<eta/3,'small b corollary range in population check')
            for fraction in [.4,.65,.8]:
                alpha=fraction*Q['tau']
                for sign in [-1,1]:
                    nominal,e=on_public_boundary(Q,alpha,eta,sign)
                    if nominal.min()<0:continue
                    pi=nominal.reshape(2,2);pi=pi/pi.sum(axis=1,keepdims=True)
                    close(occupancy(Q['P'],pi),nominal,'nominal policy reproduces occupancy')
                    _,aq,eq=parts(Q,nominal)
                    close(F(Q,aq,eq,ELL),-eta,'public eta boundary')
                    check(abs(F(Q,aq,eq,ELL)-own_G(Q,aq,eq))<=b+2e-12,'nominal calibration envelope')
                    for P in models:
                        pairs+=1;nonaxis+=int(np.linalg.norm(eq)>1e-10)
                        actual=occupancy(P['P'],pi);z,ap,ep=parts(P,actual)
                        eps=np.abs(P['P']-Q['P']).sum(axis=2).max()
                        check(min(aq,ap)>=constants['a0']/2,'direct population axial floor')
                        close(P['E']@actual,np.full(2,.1),'actual deployment flow')
                        da=abs(ap-aq);de=np.linalg.norm(ep-eq)
                        dc=abs(P['c']-Q['c']);ds=abs(P['s']-Q['s'])
                        check(dc<=constants['Lc']*eps+2e-12,'c perturbation')
                        check(ds<=constants['Ls']*eps+2e-12,'s perturbation')
                        check(da<=constants['La']*eps+2e-12,'alpha perturbation')
                        check(de<=constants['Le']*eps+2e-12,'e perturbation')
                        gp=own_G(P,ap,ep);gq=own_G(Q,aq,eq)
                        critical_bound=constants['A']*np.sqrt(eta+b)*eps+constants['D']*eps**2
                        check(abs(gp-gq)<=critical_bound+2e-12,'varying-critical own-G transfer')
                        tight=(np.linalg.norm(eq)+de)*(2*constants['cmax']/constants['a0']*(da+de/constants['smin'])+dc+constants['cmax']/constants['smin']*ds)
                        check(abs(gp-gq)<=tight+2e-12,'parameter-plus-coordinate gradient integral')
                        if tight>1e-12:max_local_ratio=max(max_local_ratio,abs(gp-gq)/tight)
                        fp=F(P,ap,ep,ELL);fq=F(Q,aq,eq,ELL)
                        check(abs(fp-gp)<=b+2e-12,'true calibration envelope')
                        combined=min(constants['LF']*eps,critical_bound+2*b)
                        check(abs(fp-fq)<=combined+2e-12,'minimum of ordinary and geometric public transfer')
                        for r in np.linspace(ELL,HIGH,9):
                            check(abs(F(P,ap,ep,r)-F(Q,aq,eq,r))<=constants['LF']*eps+2e-12,'uniform utility including moving normalization')
                        public_loss=max(0.,-fp)
                        ah=HIGH*P['c']-np.sqrt(1-HIGH*HIGH)*P['s']
                        improvement=F(P,ap,ep,HIGH)-ah*P['tau']
                        check(improvement<=constants['Cgap']*np.sqrt(public_loss+b)+2e-12,'anchor full-regret cost ingredient')

    mixture_count=0
    for Q in models:
        ray=Q['q']+np.sqrt(Q['q'])*Q['tau']*Q['u']
        close(Q['E']@ray,np.full(2,.1),'ray flow')
        ray_low=F(Q,Q['tau'],np.zeros(4),ELL)
        check(ray_low>=-b-2e-12,'public b-safe anchor')
        for eta in [.003,.006,.02]:
            for delta_fraction in [.25,.5]:
                Delta=eta*delta_fraction;beta=eta-Delta
                check(beta>=b,'tightened budget contains ray anchor')
                source,e=on_public_boundary(Q,.6*Q['tau'],eta+Delta)
                if source.min()<0:continue
                weight=2*Delta/(eta+Delta-b)
                check(0<=weight<=1,'correct b-safe anchor mixing weight')
                mixed=(1-weight)*source+weight*ray
                _,am,em=parts(Q,mixed)
                check(F(Q,am,em,ELL)>=-beta-2e-12,'tightening preserves SAME public budget target')
                close(Q['E']@mixed,np.full(2,.1),'occupancy mixing preserves nominal flow')
                rs=np.linspace(ELL,HIGH,257);V=1+rs*rs
                Rsource=max(V-F(Q,.6*Q['tau'],e,rs))
                Rray=max(V-F(Q,Q['tau'],np.zeros(4),rs))
                Rmix=max(V-F(Q,am,em,rs))
                check(Rmix<=(1-weight)*Rsource+weight*Rray+2e-12,'regret convexity with common comparator')
                mixture_count+=1

    # Negative controls: public normal calibration is first order on a nominal safe ray.
    nominal=context(family(0.,0.))
    nom_mu=nominal['q']+np.sqrt(nominal['q'])*(.6*nominal['tau'])*nominal['u']
    pi=nom_mu.reshape(2,2);pi=pi/pi.sum(axis=1,keepdims=True)
    linear=[]
    for phi in [1e-5,2e-5,4e-5]:
        true=context(family(0.,phi));_,alpha,e=parts(true,occupancy(true['P'],pi))
        loss=-F(true,alpha,e,ELL)
        check(loss>0,'positive normal shift harms nominal exact-safe ray')
        linear.append({'phi':phi,'public_loss':float(loss),'loss_over_phi':float(loss/phi),'own_critical_loss':float(-own_G(true,alpha,e))})
    ratios=[row['loss_over_phi'] for row in linear]
    check(max(ratios)/min(ratios)<1.01,'first-order calibration term cannot be dropped')
    bad=context(family(0.,.01));eta_bad=.003
    bad_loss=-F(bad,bad['tau'],np.zeros(4),ELL)
    close(bad_loss,bad['tau']*np.sin(.01),'exact public ray loss tau*sin(phi)')
    check(bad_loss>eta_bad,'known-model max-critical-ray unsafe when actual calibration loss exceeds eta')

    # The ordinary Lipschitz minimum removes the coarse b-only asymptotic floor.
    small_errors=[1e-4,1e-8,1e-12,0.]
    deltas=[min(constants['LF']*error,constants['A']*np.sqrt(.003+b)*error+constants['D']*error**2+2*b) for error in small_errors]
    check(deltas[-1]==0 and all(a>=d for a,d in zip(deltas[:-1],deltas[1:])),'no claimed irreducible infinite-data calibration floor')
    for path,digest in before.items():check(sha(Path(path))==digest,'prior frozen artifact unchanged')
    result={'status':'passed','checks':CHECKS,'max_equality_error':MAX_ERROR,
            'source_sha256':sha(Path(__file__)),'proof_sha256':sha(ROOT/'nearcritical_same_optimum.md'),
            'environment_observations_generated':0,'policy_training_runs':0,
            'population_models':len(models),'models':[{'tag':m['tag'],'q':m['q'].tolist(),'s':float(m['s']),'c':float(m['c'])} for m in models],
            'constants':constants,'deployment_pairs':pairs,'nonaxis_pairs':nonaxis,'mixture_cases':mixture_count,
            'largest_local_gradient_bound_ratio':max_local_ratio,
            'normal_linear_deployment_negative_control':linear,
            'large_defect_ray_negative_control':{'phi':.01,'eta':eta_bad,'actual_ray_loss':float(bad_loss),'model_known':True},
            'coarse_bound_floor_not_intrinsic':{'errors':small_errors,'minimum_transfer_bounds':deltas},
            'prior_files_unchanged':len(before),
            'scope':['Continuous-model theorem is analytic; population calculations are not a sampling or coverage experiment.',
                     'Same full-eta optimum in the proof; numerical convexity checks do not substitute a grid optimum for that comparator.',
                     'Population endpoint axial floors directly checked. Large general sufficient error-entry constants need not be satisfied by every test pair.',
                     'S_phi R_theta order verified; extra models also vary q.',
                     'Additive sufficient eta/epsilon dependence needs the stated calibration-resolution condition. No unrestricted joint optimality or new minimax lower bound.']}
    (ROOT/'nearcritical_same_optimum_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','checks':CHECKS,'max_error':MAX_ERROR,'deployments':pairs,'new_observations':0}))


if __name__=='__main__':main()
