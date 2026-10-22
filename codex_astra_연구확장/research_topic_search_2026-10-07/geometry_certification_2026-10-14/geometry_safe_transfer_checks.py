"""Population geometry checks for the proof, including changing q(P).

No sampling, policy learning, or approximate optimizer is used as proof of the
global theorem. Population constants and models here are checker inputs only.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parent
CHECKS=0
ERROR=0.


def check(value,label):
    global CHECKS
    CHECKS+=1
    if not bool(value):raise AssertionError(label)


def close(a,b,label,tol=2e-10):
    global ERROR
    error=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    ERROR=max(ERROR,error)
    check(error<=tol,f'{label}: {error}')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def occupancy(P,pi,gamma=.8):
    T=np.einsum('sa,sat->st',pi,P)
    d=np.linalg.solve(np.eye(2)-gamma*T.T,np.full(2,(1-gamma)/2))
    return (d[:,None]*pi).ravel()


def geometry(P,raw,gamma=.8):
    ref=np.full((2,2),.5)
    q=occupancy(P,ref,gamma)
    centered=raw-q@raw
    sigma=np.sqrt(q@centered**2)
    v=np.sqrt(q)*centered/sigma
    state=np.array([[1.,1.,0.,0.],[0.,0.,1.,1.]])
    E=state-gamma*P.reshape(4,2).T
    K=null_space(E*np.sqrt(q)[None,:])
    a=K@(K.T@v);c=np.linalg.norm(a);u=a/c
    tau=min(np.sqrt(q[u<0])/(-u[u<0]))
    axis=K[:,0]-u*(u@K[:,0])
    if np.linalg.norm(axis)<1e-5:axis=K[:,1]-u*(u@K[:,1])
    axis/=np.linalg.norm(axis)
    return {'q':q,'sigma':sigma,'v':v,'u':u,'c':c,'s':np.sqrt(1-c*c),
            'tau':tau,'orthogonal':axis,'P':P,'E':E}


def components(g,mu):
    z=(mu-g['q'])/np.sqrt(g['q'])
    alpha=g['u']@z;e=z-alpha*g['u']
    return z,float(alpha),e


def critical(alpha,e,c,s):
    d=np.sqrt(s*s*alpha*alpha+e@e)
    if alpha>=0 and d+s*alpha>0:
        return -c*(e@e)/(d+s*alpha)
    return c*(s*alpha-d)


def value(alpha,e,c,s,r):
    return r*c*alpha-np.sqrt(1-r*r)*np.sqrt(s*s*alpha*alpha+e@e)


def constants(qfloor,sigmafloor,c,s,raw,gamma=.8,a0=.1):
    B=gamma/(1-gamma);Z=np.sqrt(1/qfloor-1);R=np.max(np.abs(raw))
    Cv=B*(2*R/sigmafloor/(2*np.sqrt(qfloor))+R/sigmafloor+3*R**3/sigmafloor**3)
    CA=gamma+(np.sqrt(2)+gamma*2)*B/(2*np.sqrt(qfloor))
    lam=(1-gamma)*np.sqrt(qfloor/2)
    Cu=(Cv+2*CA/lam)/c
    Lz=B*(2/np.sqrt(qfloor)+Z/(2*qfloor))
    La=Lz+Z*Cu;Le=Lz+2*Z*Cu
    Ke=np.sqrt(2*s*Z/c+1/c**2);Kd=2*c/a0*(La+Le/s)
    return {'Z':Z,'Cv':Cv,'Cu':Cu,'Lz':Lz,'La':La,'Le':Le,'Ke':Ke,
            'A':Kd*Ke,'D':Kd*Le,'LF':2*Lz+3*Z*Cv,'a0':a0,
            'entry_error':a0/(2*La)}


def build_models():
    g=np.array([1.,1.,-1.,-1.])/2
    b=np.array([1.,-1.,1.,-1.])/2
    normal=(-17*g+4*b)/np.sqrt(305)
    tangent=(4*g+17*b)/np.sqrt(305)
    raw=np.sqrt(2)*(normal+tangent)
    base=np.array([.2,.4,.6,.8])
    def make(vec):return np.column_stack((1-vec,vec)).reshape(2,2,2)
    initial=geometry(make(base),raw)
    target=initial['c']
    models=[]
    for shift in [-.025,-.01,0.,.01,.025]:
        vec=base.copy();vec[0]+=shift
        def residual(fourth):
            p=vec.copy();p[3]=fourth
            return geometry(make(p),raw)['c']-target
        if shift:
            grid=np.linspace(.65,.95,301)
            brackets=[(a,b) for a,b in zip(grid[:-1],grid[1:]) if residual(a)*residual(b)<=0]
            check(len(brackets)>0,'critical continuation root exists')
            bracket=min(brackets,key=lambda ab:abs(sum(ab)/2-.8))
            vec[3]=brentq(residual,*bracket,xtol=5e-15)
        context=geometry(make(vec),raw)
        close(context['c'],target,'fixed critical c with changing q',tol=5e-13)
        models.append(context)
    check(np.max(np.ptp(np.stack([m['q'] for m in models]),axis=0))>.001,'reference occupancy genuinely varies')
    return models,raw,target,np.sqrt(1-target*target)


def main():
    protected=[]
    for folder in ['orientation_validation_2026-10-14','adaptive_safety_validation_2026-10-14']:
        protected.extend(p for p in (ROOT.parent/folder).glob('*') if p.is_file())
    before={str(p):sha(p) for p in protected}
    models,raw,c,s=build_models()
    qfloor=.95*min(float(g['q'].min()) for g in models)
    sigmafloor=.95*min(float(g['sigma']) for g in models)
    const=constants(qfloor,sigmafloor,c,s,raw)
    h=.9;ah=h*c-np.sqrt(1-h*h)*s
    check(ah>0,'positive high-trust gain')
    Cgap=ah*const['Ke']/(np.sqrt(qfloor)/const['Z'])
    policies_checked=0;nonaxis_checked=0
    largest_local_ratio=0.
    for Q in models:
        for eta in [0.,1e-5,1e-4,.001,.005]:
            for length_fraction in [.35,.6,.8]:
                alpha=length_fraction*Q['tau']
                for sign in [-1,1]:
                    e=sign*np.sqrt(2*s*alpha*eta/c+(eta/c)**2)*Q['orthogonal']
                    nominal=Q['q']+np.sqrt(Q['q'])*(alpha*Q['u']+e)
                    if nominal.min()<-1e-12:continue
                    close(nominal.sum(),1.,'normalized nominal occupancy')
                    close(Q['E']@nominal,np.full(2,.1),'nominal true flow')
                    pi=nominal.reshape(2,2);pi=pi/pi.sum(axis=1,keepdims=True)
                    close(occupancy(Q['P'],pi),nominal,'occupancy-to-policy reproduction')
                    _,aq,eq=components(Q,nominal)
                    close(critical(aq,eq,c,s),-eta,'nominal eta safety equality')
                    for P in models:
                        policies_checked+=1
                        if eta:nonaxis_checked+=1
                        mu=occupancy(P['P'],pi);z,ap,ep=components(P,mu)
                        eps=np.abs(P['P']-Q['P']).sum(axis=2).max()
                        zq,_,_=components(Q,nominal)
                        check(np.linalg.norm(z-zq)<=const['Lz']*eps+2e-12,'actual deployment whitening bound')
                        check(np.linalg.norm(P['u']-Q['u'])<=const['Cu']*eps+2e-12,'axis perturbation bound')
                        check(abs(ap-aq)<=const['La']*eps+2e-12,'alpha perturbation bound')
                        check(np.linalg.norm(ep-eq)<=const['Le']*eps+2e-12,'perpendicular perturbation bound')
                        check(min(ap,aq)>=const['a0']/2,'directly checked segment axial floor')
                        actual=critical(ap,ep,c,s);base=critical(aq,eq,c,s)
                        delta=const['A']*np.sqrt(eta)*eps+const['D']*eps*eps
                        check(abs(actual-base)<=delta+2e-12,'public-constant transfer bound')
                        da=abs(ap-aq);de=np.linalg.norm(ep-eq)
                        # A tighter deterministic identity check uses actual endpoint coordinate distances.
                        tight=2*c/const['a0']*(da+de/s)*(np.linalg.norm(eq)+de)
                        check(abs(actual-base)<=tight+2e-12,'gradient integral transfer mechanism')
                        if tight>1e-12:largest_local_ratio=max(largest_local_ratio,abs(actual-base)/tight)
                        for r in np.linspace(s,h,11):
                            old=value(aq,eq,c,s,r);new=value(ap,ep,c,s,r)
                            check(abs(old-new)<=const['LF']*eps+2e-12,'uniform utility model transfer')
                        local_eta=-actual
                        if local_eta<=1:
                            gain=value(ap,ep,c,s,h)-ah*P['tau']
                            check(gain<=Cgap*np.sqrt(max(0.,local_eta))+2e-12,'within-model full-optimum gap ingredient')

    # Tightening proof steps: arbitrary non-axis occupancies, convex occupancy
    # interpolation, and regret convexity for arbitrary comparator constants.
    mixture_checks=0
    for Q in models:
        alpha=.6*Q['tau']
        ray=Q['q']+np.sqrt(Q['q'])*Q['tau']*Q['u']
        for eta in [.0001,.001,.005]:
            for ratio in [.1,.5,1.]:
                Delta=ratio*eta;total=eta+Delta;beta=eta-Delta
                e=np.sqrt(2*s*alpha*total/c+(total/c)**2)*Q['orthogonal']
                nominal=Q['q']+np.sqrt(Q['q'])*(alpha*Q['u']+e)
                if nominal.min()<0:continue
                weight=2*Delta/(eta+Delta)
                mix=(1-weight)*nominal+weight*ray
                _,am,em=components(Q,mix)
                check(critical(am,em,c,s)>=-beta-2e-12,'full interval safety after occupancy tightening')
                close(Q['E']@mix,np.full(2,.1),'mixture flow remains feasible')
                rs=np.linspace(s,h,401)
                # Arbitrary common V_r is enough to verify the convexity step;
                # this does not label a discretized comparator as a full optimum.
                V=1+rs**2
                oldR=max(V-value(alpha,e,c,s,rs))
                rayR=max(V-value(Q['tau'],np.zeros(4),c,s,rs))
                mixR=max(V-value(am,em,c,s,rs))
                check(mixR<=(1-weight)*oldR+weight*rayR+2e-12,'regret convexity in occupancy')
                mixture_checks+=1

    # The sharper order is not an O(error^2) bound for a fixed off-axis policy.
    alpha=.4;eta=.001;e=np.array([np.sqrt(2*s*alpha*eta/c+(eta/c)**2),0.])
    contrasts=[]
    for delta in [.0001,.0002,.0004]:
        moved=e+np.array([delta,0.])
        change=abs(critical(alpha,moved,c,s)-critical(alpha,e,c,s))
        contrasts.append({'coordinate_error':delta,'safety_change':change,'change_over_error':change/delta})
    check(max(x['change_over_error'] for x in contrasts)/min(x['change_over_error'] for x in contrasts)<1.05,'off-axis first order term cannot be dropped')
    for p,digest in before.items():check(sha(Path(p))==digest,'prior artifacts unchanged')
    result={'status':'passed','checks':CHECKS,'max_equalities_error':ERROR,
            'source_sha256':sha(Path(__file__)),'proof_sha256':sha(ROOT/'geometry_safe_transfer.md'),
            'environment_observations_generated':0,'policy_training_runs':0,
            'population_models':len(models),'q_vectors':[g['q'].tolist() for g in models],
            'critical_c':c,'critical_ell':s,'public_floor_inputs_for_check':{'qfloor':qfloor,'sigmafloor':sigmafloor},
            'constants':const,'deployed_policies_checked':policies_checked,
            'nonaxis_deployments_checked':nonaxis_checked,'mixture_cases':mixture_checks,
            'largest_local_transfer_bound_ratio':largest_local_ratio,
            'offaxis_linear_term_negative_control':contrasts,
            'prior_files_unchanged':len(before),
            'numerical_scope':['Deterministic valid 2-state 2-action models with fixed c and varying q.',
                'Off-axis nominal occupancies are deployed as stationary policies in distinct true models.',
                'Direct axial floor verified for these population pairs; conservative sufficient error-entry threshold need not hold for every check pair.',
                'No numerical global optimizer is treated as proof. Full-optimum theorem follows from the analytic argument, not a comparator grid.',
                'No claim that nominal and actual occupancy, q, or comparator remain fixed.']}
    (ROOT/'geometry_safe_transfer_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','checks':CHECKS,'max_error':ERROR,'deployments':policies_checked,'observations':0}))


if __name__=='__main__':main()
