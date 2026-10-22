"""Independent deterministic checks; no environment transitions are sampled.

The small-eta lower bound uses 90-decimal arithmetic and tolerance on
epsilon-normalized separations, not an absolute tolerance larger than epsilon.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import mpmath as mp
from scipy.linalg import null_space

ROOT=Path(__file__).resolve().parent
COUNT=0
MAX_FLOAT_ERROR=0.
MP_MAX_RELATIVE_RESIDUAL=mp.mpf(0)
mp.mp.dps=90
TOL_MP=mp.mpf('1e-35')
GAMMA=.8
ELL=1/np.sqrt(2)
HIGH=.9
G=np.array([1.,1.,-1.,-1.])/2
B=np.array([1.,-1.,1.,-1.])/2
K=np.array([1.,-1.,-1.,1.])/2
N=(-17*G+4*B)/np.sqrt(305)
M=(4*G+17*B)/np.sqrt(305)
V=(N+M)/np.sqrt(2)
RAW=2*V
PLANE=(M-N)/np.sqrt(2)
C=np.array([[1.,1.,0.,0.],[0.,0.,1.,1.]])
E0=C-GAMMA*np.array([[.8,.6,.4,.2],[.2,.4,.6,.8]])


def check(ok,label):
    global COUNT
    COUNT+=1
    if not bool(ok):
        raise AssertionError(label)


def close(a,b,label,tol=2e-11):
    global MAX_FLOAT_ERROR
    err=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    MAX_FLOAT_ERROR=max(MAX_FLOAT_ERROR,err)
    check(err<=tol,f'{label}: {err}')


def mpclose(a,b,scale,label):
    global MP_MAX_RELATIVE_RESIDUAL
    err=abs(a-b)/scale
    MP_MAX_RELATIVE_RESIDUAL=max(MP_MAX_RELATIVE_RESIDUAL,err)
    check(err<=TOL_MP,f'{label}: normalized residual {mp.nstr(err,12)}')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def model(theta,phi):
    rot=np.eye(4)+(np.cos(theta)-1)*(np.outer(PLANE,PLANE)+np.outer(K,K))+np.sin(theta)*(np.outer(K,PLANE)-np.outer(PLANE,K))
    normal=np.eye(4)+(np.cos(phi)-1)*(np.outer(N,N)+np.outer(M,M))+np.sin(phi)*(np.outer(N,M)-np.outer(M,N))
    return ((C-E0@normal@rot)/GAMMA).T.reshape(2,2,2)


def occupancy(P,pi):
    transition=np.einsum('sa,sat->st',pi,P)
    d=np.linalg.solve(np.eye(2)-GAMMA*transition.T,np.array([.1,.1]))
    return (d[:,None]*pi).ravel()


def context(P):
    close(P.sum(axis=2),1,'transition probability sums')
    check(P.min()>0,'positive transitions')
    q=occupancy(P,np.full((2,2),.5))
    w=RAW-q@RAW
    sigma=np.sqrt(q@(w*w))
    v=np.sqrt(q)*w/sigma
    E=C-GAMMA*P.reshape(4,2).T
    basis=null_space(E*np.sqrt(q)[None,:])
    projection=basis@(basis.T@v)
    c=np.linalg.norm(projection)
    s=np.sqrt(1-c*c)
    u=projection/c
    orth=basis[:,0]-(basis[:,0]@u)*u
    if np.linalg.norm(orth)<1e-5:
        orth=basis[:,1]-(basis[:,1]@u)*u
    orth/=np.linalg.norm(orth)
    tau=min(np.sqrt(q[u<0])/(-u[u<0]))
    return dict(P=P,q=q,sigma=sigma,v=v,E=E,c=c,s=s,u=u,orth=orth,tau=tau)


def coordinates(ctx,mu):
    z=(mu-ctx['q'])/np.sqrt(ctx['q'])
    alpha=ctx['u']@z
    return z,float(alpha),z-alpha*ctx['u']


def value(s,alpha,e,r=ELL):
    return r*np.sqrt(1-s*s)*alpha-np.sqrt(1-r*r)*np.sqrt(s*s*alpha*alpha+e@e)


def constants():
    q0=.22; sigma0=.85; kappa=.0002; a0=.1
    sm=ELL-kappa; sp=ELL+kappa
    cm=np.sqrt(1-sp*sp); cp=np.sqrt(1-sm*sm); Z=np.sqrt(1/q0-1)
    beta=np.sqrt(1-ELL*ELL)
    rr=np.max(np.abs(RAW)); discount=GAMMA/(1-GAMMA)
    Cv=discount*(rr/(sigma0*np.sqrt(q0))+rr/sigma0+3*rr**3/sigma0**3)
    CA=GAMMA+(np.sqrt(2)+GAMMA*2)*discount/(2*np.sqrt(q0))
    Lc=Cv+2*CA/((1-GAMMA)*np.sqrt(q0/2))
    Cu=2*Lc/cm
    Lz=discount*(2/np.sqrt(q0)+Z/(2*q0))
    La=Lz+Z*Cu; Le=Lz+2*Z*Cu
    Ke=np.sqrt(2*sp*Z/cm+1/cm**2)
    Kd=2*beta/a0*(La+Le/sm)
    return dict(q0=q0,sigma0=sigma0,kappa=kappa,a0=a0,smin=sm,smax=sp,cmin=cm,cmax=cp,Z=Z,
                b=Z*kappa/cm,La=La,Le=Le,Ke=Ke,A0=Kd*Ke,A=Kd*Ke+La/Z,D=Kd*Le,Cn=Z/cm,
                LF=2*Lz+3*Z*Cv,Ls=cp/sm*Lc)


def upper_checks():
    const=constants()
    models=[]
    for theta in [-.06,0.,.06]:
        for phi in [-1e-4,0.,1e-4]:
            ctx=context(model(theta,phi));ctx['tag']={'theta':theta,'phi':phi};models.append(ctx)
    for shift in [-1e-4,1e-4]:
        P=model(0.,0.);P[0,0,1]+=shift;P[0,0,0]-=shift
        ctx=context(P);ctx['tag']={'reference_varying_row_shift':shift};models.append(ctx)
    check(np.ptp(np.stack([m['q'] for m in models]),axis=0).max()>1e-6,'actual reference occupancy varies')
    pairs=0; maximum_local_ratio=0.; mixtures=0
    for ctx in models:
        check(ctx['q'].min()>=const['q0'] and ctx['sigma']>=const['sigma0'],'public floors')
        check(abs(ctx['s']-ELL)<=const['kappa'],'public class membership')
    for Q in models:
        for t in [.003,.006,.02]:
            for fraction in [.4,.65,.8]:
                aq=fraction*Q['tau']
                e2=((ELL*Q['c']*aq+t)/np.sqrt(1-ELL*ELL))**2-Q['s']**2*aq**2
                check(e2>=0,'nominal boundary exists')
                for sign in [-1,1]:
                    eq=sign*np.sqrt(e2)*Q['orth']
                    nominal=Q['q']+np.sqrt(Q['q'])*(aq*Q['u']+eq)
                    if nominal.min()<0:
                        continue
                    pi=nominal.reshape(2,2);pi=pi/pi.sum(axis=1,keepdims=True)
                    close(occupancy(Q['P'],pi),nominal,'nominal occupancy reproduced')
                    close(value(Q['s'],aq,eq),-t,'nominal public safety')
                    for P in models:
                        pairs+=1
                        actual=occupancy(P['P'],pi);_,ap,ep=coordinates(P,actual)
                        close(P['E']@actual,[.1,.1],'actual deployment flow')
                        eg=np.max(np.abs(P['P']-Q['P']).sum(axis=2))
                        en=abs(P['s']-Q['s']); da=abs(ap-aq);de=np.linalg.norm(ep-eq)
                        check(min(aq,ap)>=const['a0']/2,'actual positive axial floor')
                        check(da<=const['La']*eg+2e-12,'varying-q alpha drift')
                        check(de<=const['Le']*eg+2e-12,'varying-q perpendicular drift')
                        check(en<=min(2*const['kappa'],const['Ls']*eg)+2e-12,'normal mismatch control')
                        local=(const['kappa']/const['cmin']+2*np.sqrt(.5)*(np.linalg.norm(eq)+de)/const['a0'])*da
                        local+=2*np.sqrt(.5)*(np.linalg.norm(eq)+de)*de/(const['smin']*const['a0'])+const['Cn']*en
                        difference=abs(value(P['s'],ap,ep)-value(Q['s'],aq,eq))
                        check(difference<=local+2e-12,'direct anisotropic gradient-integral bound')
                        if local>1e-12:maximum_local_ratio=max(maximum_local_ratio,difference/local)
                        exact_bound=const['A0']*np.sqrt(t+const['b'])*eg+const['D']*eg**2+const['kappa']*const['La']/const['cmin']*eg+const['Cn']*en
                        simple_bound=const['A']*np.sqrt(t+const['b'])*eg+const['D']*eg**2+const['Cn']*en
                        check(exact_bound<=simple_bound+2e-12,'absorb kappa-times-geometric error')
                        check(difference<=min(const['LF']*eg,simple_bound)+2e-12,'new transfer including normal mismatch')
                        if eg==0:check(simple_bound==0,'identical-model transfer is zero')
                        for lam in [0.,.3,.7,1.]:
                            ss=(1-lam)*Q['s']+lam*P['s'];aa=(1-lam)*aq+lam*ap;ee=(1-lam)*eq+lam*ep
                            radius=np.sqrt(ss*ss*aa*aa+ee@ee);cc=np.sqrt(1-ss*ss)
                            derivative_s=-ELL*ss/cc*aa-np.sqrt(.5)*ss*aa*aa/radius
                            derivative_a=ELL*cc-np.sqrt(.5)*ss*ss*aa/radius
                            derivative_e=np.sqrt(.5)*np.linalg.norm(ee)/radius
                            check(abs(derivative_s)<=const['Cn']+2e-12,'normal partial derivative bound')
                            check(abs(derivative_a)<=const['kappa']/const['cmin']+2*np.sqrt(.5)*np.linalg.norm(ee)/const['a0']+2e-12,'alpha derivative bound')
                            check(derivative_e<=2*np.sqrt(.5)*np.linalg.norm(ee)/(const['smin']*const['a0'])+2e-12,'perpendicular derivative bound')
                    # Validate occupancy tightening directly; the regret comparator stays symbolic in the proof.
                    eta=t;Delta=.25*t;beta=eta-Delta
                    root2=((ELL*Q['c']*aq+eta+Delta)/np.sqrt(.5))**2-Q['s']**2*aq**2
                    start=Q['q']+np.sqrt(Q['q'])*(aq*Q['u']+sign*np.sqrt(root2)*Q['orth'])
                    if start.min()<0:continue
                    ray=Q['q']+np.sqrt(Q['q'])*Q['tau']*Q['u']
                    weight=2*Delta/(eta+Delta-const['b'])
                    mix=(1-weight)*start+weight*ray
                    _,am,em=coordinates(Q,mix)
                    check(0<=weight<=1,'same-eta occupancy mixing weight')
                    close(Q['E']@mix,[.1,.1],'tightened occupancy flow')
                    check(value(Q['s'],am,em)>=-beta-2e-12,'same-eta nominal tightening')
                    mixtures+=1
    return dict(constants=const,models=[dict(tag=m['tag'],q=m['q'].tolist(),s=float(m['s'])) for m in models],
                actual_deployments=pairs,mixtures=mixtures,max_local_bound_ratio=maximum_local_ratio)


# Independent high-precision lower-family implementation; no imports from frozen producers.
ONE=mp.mpf(1); HALF=ONE/2; SQ2=mp.sqrt(2); MGAMMA=mp.mpf(4)/5
ME=ONE/SQ2; MH=mp.mpf(9)/10; HB=mp.sqrt(1-MH*MH)
mg=mp.matrix([1,1,-1,-1])/2
mb=mp.matrix([1,-1,1,-1])/2
mk=mp.matrix([1,-1,-1,1])/2
mn=(-17*mg+4*mb)/mp.sqrt(305)
mm=(4*mg+17*mb)/mp.sqrt(305)
mC=mp.matrix([[1,1,0,0],[0,0,1,1]])
mE0=mC-MGAMMA*mp.matrix([[mp.mpf(4)/5,mp.mpf(3)/5,mp.mpf(2)/5,mp.mpf(1)/5],
                                      [mp.mpf(1)/5,mp.mpf(2)/5,mp.mpf(3)/5,mp.mpf(4)/5]])


def mpgeometry(phi,eta):
    c=(mp.cos(phi)-mp.sin(phi))/SQ2;s=(mp.cos(phi)+mp.sin(phi))/SQ2
    aa=(21*mp.cos(phi)+13*mp.sin(phi))/(2*mp.sqrt(305))
    dd=(13*mp.cos(phi)-21*mp.sin(phi))/(2*mp.sqrt(305))
    tau=1/(2*aa)
    ap=(-21*mp.sin(phi)+13*mp.cos(phi))/(2*mp.sqrt(305));tp=-ap/(2*aa*aa)
    A=1+mp.sin(2*phi)*tau*tau
    BB=2*mp.sin(2*phi)*tau*tau-2*SQ2*c*eta*tau
    CC=mp.sin(2*phi)*tau*tau-2*SQ2*c*eta*tau-2*eta*eta
    # Stable positive quadratic root; CC<0 in the declared range.
    e=(-BB+mp.sqrt(BB*BB-4*A*CC))/(2*A)
    u=mp.cos(phi)*mm-mp.sin(phi)*mn
    S=mp.eye(4)+(mp.cos(phi)-1)*(mn*mn.T+mm*mm.T)+mp.sin(phi)*(mn*mm.T-mm*mn.T)
    P=(mC-mE0*S)/MGAMMA
    return dict(phi=phi,eta=eta,c=c,s=s,tau=tau,tp=tp,e=e,u=u,P=P,aa=aa,dd=dd,
                ah=MH*c-HB*s)


def mpvalue(ctx,alpha,e,r):
    return r*ctx['c']*alpha-mp.sqrt(1-r*r)*mp.sqrt(ctx['s']**2*alpha**2+e*e)


def mpfacet(ctx,e):
    alpha=ctx['tau']*(1+e)
    mu=mp.matrix([mp.mpf(1)/4]*4)+(alpha*ctx['u']+e*mk)/2
    return mu,alpha


def mppolicy(mu):
    return [[mu[0]/(mu[0]+mu[1]),mu[1]/(mu[0]+mu[1])],
            [mu[2]/(mu[2]+mu[3]),mu[3]/(mu[2]+mu[3])]]


def mpdeploy(ctx,pi):
    t0=sum(pi[0][a]*ctx['P'][1,a] for a in range(2))
    t1=sum(pi[1][a]*ctx['P'][1,2+a] for a in range(2))
    d1=((1-MGAMMA)/2+MGAMMA*t0)/(1-MGAMMA*(t1-t0))
    mu=mp.matrix([(1-d1)*pi[0][0],(1-d1)*pi[0][1],d1*pi[1][0],d1*pi[1][1]])
    z=2*(mu-mp.matrix([mp.mpf(1)/4]*4))
    return mu,(ctx['u'].T*z)[0],(mk.T*z)[0]


def mpkl(p,q):
    return p*mp.log(p/q)+(1-p)*mp.log((1-p)/(1-q))


def lower_checks():
    rows=[];minimum_gap=mp.inf;maximum_transport=mp.mpf(0);maximum_kl_ratio=mp.mpf(0)
    policy_checks=0
    for eta_str in ['1e-6','1e-8','1e-10','1e-12']:
        eta=mp.mpf(eta_str);sqeta=mp.sqrt(eta)
        for fraction_str in ['1','.1','.001','.000001']:
            epsilon=mp.mpf(fraction_str)*mp.mpf(3)/40000*sqeta
            phi2=eta/400;phi1=phi2+100*epsilon*sqeta
            check(phi1<=eta/100,'hard pair inside narrow prior')
            contexts=[mpgeometry(phi1,eta),mpgeometry(phi2,eta)]
            for ctx in contexts:
                e=ctx['e'];tau=ctx['tau'];phi=ctx['phi'];c=ctx['c'];s=ctx['s'];tp=ctx['tp']
                check(mp.mpf('.8')<tau<mp.mpf('.85'),'ray-length bounds')
                check(-1<tp<0,'ray derivative bounds')
                check(mp.mpf('.70')<c<mp.mpf('.72') and mp.mpf('.70')<s<mp.mpf('.72'),'critical-coordinate bounds')
                check(ctx['ah']>mp.mpf('.3'),'high endpoint slope floor')
                check(sqeta<e<2*sqeta,'positive-root sqrt-eta bounds')
                H=e*e+mp.sin(2*phi)*tau*tau*(1+e)**2-2*SQ2*c*eta*tau*(1+e)-2*eta*eta
                mpclose(H,0,eta,'facet safety equation')
                He=2*e+2*mp.sin(2*phi)*tau*tau*(1+e)-2*SQ2*c*eta*tau
                Hphi=2*mp.cos(2*phi)*tau*tau*(1+e)**2+2*mp.sin(2*phi)*tau*tp*(1+e)**2-2*SQ2*eta*(-s*tau+c*tp)*(1+e)
                check(Hphi>=1 and 0<He<=5*sqeta,'implicit sensitivity proof bounds')
                check(Hphi/He>=1/(5*sqeta),'negative e-star derivative lower bound')
                for ee in [0,e/2,e,mp.mpf('.1')]:
                    mu,alpha=mpfacet(ctx,ee)
                    check(min(mu)>=-TOL_MP,'facet/witness full occupancy feasibility')
                    check(abs(mu[3])<=TOL_MP,'fourth facet active')
                    derivative=MH*c*tau-HB*(s*s*alpha*tau+ee)/mp.sqrt(s*s*alpha*alpha+ee*ee)
                    check(derivative>(mp.mpf('.2') if ee<=e else mp.mpf('.15')),'high-value facet derivative floor')
                mu_star,alpha_star=mpfacet(ctx,e)
                low=mpvalue(ctx,alpha_star,e,ME)
                mpclose(low,-eta,eta,'full safety boundary')
                _,alpha_witness=mpfacet(ctx,mp.mpf('.1'))
                fstar=mpvalue(ctx,alpha_star,e,MH)
                witness=mpvalue(ctx,alpha_witness,mp.mpf('.1'),MH)
                check(witness-fstar>mp.mpf('.0147'),'full-regret high deficit dominates low endpoint')
                check(ctx['s']-ME<=eta/(100*SQ2),'normal tube inclusion')
                cm=mp.sqrt(1-(ME+eta/(100*SQ2))**2)
                check(mp.sqrt(3)*eta/(100*SQ2)/cm<eta/50,'public b below eta/50')
                check(-mpvalue(ctx,tau,0,ME)<eta,'positive ray already safe')
                nominal=mppolicy(mu_star);actual,alpha,e_actual=mpdeploy(ctx,nominal)
                for i in range(4):mpclose(actual[i],mu_star[i],1,'MP stationary-policy nominal flow')
                mpclose(e_actual,e,1,'MP perpendicular coordinate reconstruction')
            one,two=contexts
            root_gap=(two['e']-one['e'])/epsilon
            check(root_gap>=20,'epsilon-normalized root separation')
            minimum_gap=min(minimum_gap,root_gap)
            check((two['e']-5*epsilon-one['e'])/epsilon>=15,'all-output theoretical interval separation')
            delta_phi=phi1-phi2
            check(16*delta_phi/epsilon<=mp.mpf('1.6')+TOL_MP,'all-policy transport below event margin')
            # Exact optimized policies, off-facet policies and deterministic extremes.
            policies=[]
            for ctx in contexts:
                for factor in [0,mp.mpf('.25'),mp.mpf('.5'),mp.mpf('.9'),1]:
                    mu,_=mpfacet(ctx,factor*ctx['e']);policies.append(mppolicy(mu))
            for i in range(11):
                for j in range(11):
                    policies.append([[mp.mpf(i)/10,1-mp.mpf(i)/10],[mp.mpf(j)/10,1-mp.mpf(j)/10]])
            actual_sets=[0,0]
            for pi in policies:
                out=[mpdeploy(ctx,pi) for ctx in contexts]
                ratio=abs(out[0][2]-out[1][2])/delta_phi
                maximum_transport=max(maximum_transport,ratio)
                check(ratio<=16,'actual same-policy scalar transport')
                for idx,ctx in enumerate(contexts):
                    mu,alpha,ee=out[idx]
                    low=mpvalue(ctx,alpha,ee,ME);high=mpvalue(ctx,alpha,ee,MH)
                    _,astar=mpfacet(ctx,ctx['e']);opt_high=mpvalue(ctx,astar,ctx['e'],MH)
                    safe=low/eta>=-1-TOL_MP
                    if safe:
                        check((high-opt_high)/max(eta,epsilon)<=TOL_MP,'global eta-safe h-value dominance on independent policies')
                    # Necessary success only: no numerical endpoint shortcut for arbitrary policies.
                    necessary_success=safe and (opt_high-high)/epsilon<=1+TOL_MP
                    if necessary_success:
                        actual_sets[idx]+=1
                        check((ctx['e']-ee)/epsilon<=5+TOL_MP and (ee-ctx['e'])/epsilon<=TOL_MP,'all-output necessary interval')
                        event_coordinate=(out[1][2]-one['e'])/epsilon
                        check(event_coordinate<(10-TOL_MP) if idx==0 else event_coordinate>(10+TOL_MP),'common event separates actual deployed policies')
                    policy_checks+=1
            for row in range(4):
                p=one['P'][1,row];q=two['P'][1,row]
                check(mp.mpf('.1')<p<mp.mpf('.9') and mp.mpf('.1')<q<mp.mpf('.9'),'transition probability lower support')
                check(abs(p-q)<=delta_phi,'row Lipschitz bound')
                for left,right in [(p,q),(q,p)]:
                    kl=mpkl(left,right)
                    ratio=kl/(120000*eta*epsilon*epsilon)
                    maximum_kl_ratio=max(maximum_kl_ratio,ratio)
                    check(0<=ratio<1,'ordered Bernoulli KL upper bound')
            rows.append(dict(eta=str(eta),epsilon=mp.nstr(epsilon,30),phi1=mp.nstr(phi1,30),phi2=mp.nstr(phi2,30),
                             e1=mp.nstr(one['e'],30),e2=mp.nstr(two['e'],30),root_gap_over_epsilon=mp.nstr(root_gap,30),
                             necessary_success_policy_counts=actual_sets))
    return dict(arithmetic_digits=mp.mp.dps,normalized_tolerance=str(TOL_MP),hard_pairs=len(rows),
                smallest_epsilon=min(float(row['epsilon']) for row in rows),policy_model_checks=policy_checks,
                min_root_gap_over_epsilon=mp.nstr(minimum_gap,40),max_actual_transport_over_delta_phi=mp.nstr(maximum_transport,40),
                max_KL_over_stated_bound=mp.nstr(maximum_kl_ratio,40),
                maximum_normalized_equality_residual=mp.nstr(MP_MAX_RELATIVE_RESIDUAL,20),cases=rows)


def main():
    protected=[]
    for directory in ['calibration_robustness_2026-10-14','geometry_certification_2026-10-14','orientation_validation_2026-10-14']:
        protected.extend(p for p in (ROOT.parent/directory).rglob('*') if p.is_file())
    initial={str(p):sha(p) for p in protected}
    upper=upper_checks()
    lower=lower_checks()
    for path,digest in initial.items():
        check(sha(Path(path))==digest,'prior frozen artifact unchanged')
    result=dict(status='passed',checks=COUNT,date='2026-10-15',source_sha256=sha(Path(__file__)),
                proof_sha256=sha(ROOT/'anisotropic_transfer.md'),max_float_equality_error=MAX_FLOAT_ERROR,
                environment_observations_generated=0,policy_training_runs=0,upper=upper,lower=lower,
                prior_immutable_files_checked=len(initial),prior_files=initial,
                engineering_note='The first checker execution encountered roundoff at the analytic equality 16 Delta_phi/epsilon=1.6. Its comparison now uses the already declared 1e-35 normalized arithmetic tolerance; no theorem bound, dataset, experimental result or proof parameter changed.',
                scope=['The upper theorem permits unknown varying reference occupancy; some deterministic check models vary q.',
                       'The lower proof covers all stationary stochastic outputs; deterministic policy checks only corroborate the analytic proof.',
                       'No empirical coverage, model fitting, trajectory sampling or policy learning is performed.',
                       'Small-epsilon separation uses 90-digit arithmetic and epsilon-normalized margins, never a loose absolute tolerance.',
                       'No novelty claim for change-of-measure, no computationally efficient general projection/optimizer guarantee.'])
    (ROOT/'anisotropic_transfer_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='passed',checks=COUNT,float_error=MAX_FLOAT_ERROR,MP_relative_error=lower['maximum_normalized_equality_residual'],
                          hard_pairs=lower['hard_pairs'],minimum_separation=lower['min_root_gap_over_epsilon'],new_observations=0)))


if __name__=='__main__':
    main()
