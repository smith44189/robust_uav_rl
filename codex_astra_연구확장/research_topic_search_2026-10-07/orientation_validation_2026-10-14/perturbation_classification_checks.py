"""Finite arithmetic checks of actual-policy local perturbation classification."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
checks=0;max_error=0.
def close(a,b,tol=3e-11):
    global checks,max_error
    checks+=1
    gap=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    max_error=max(max_error,gap)
    assert gap<=tol,(gap,a,b)
def sha(name):return hashlib.sha256((HERE/name).read_bytes()).hexdigest()
def occupancy(P,pi,rho,gamma):
    T=np.einsum('sa,san->sn',pi,P)
    d=np.linalg.solve(np.eye(len(rho))-gamma*T.T,(1-gamma)*rho)
    return (d[:,None]*pi).ravel()
def geo(P,raw,ref,rho,gamma):
    S,A,_=P.shape;q=occupancy(P,ref,rho,gamma)
    sigma=np.sqrt(q@(raw-q@raw)**2);w=(raw-q@raw)/sigma
    E=np.repeat(np.eye(S),A,axis=1)-gamma*P.reshape(S*A,S).T
    D=np.diag(np.sqrt(q));M=E@D
    row,_=np.linalg.qr(M.T);Pi=np.eye(S*A)-row@row.T
    v=np.sqrt(q)*w;a=Pi@v;c=np.linalg.norm(a);s=np.sqrt(max(0,1-c*c))
    return {'q':q,'sigma':sigma,'w':w,'v':v,'E':E,'D':D,'A':M,'Pi':Pi,'c':c,'s':s,'u':a/c}
def constants(S,A,gamma,q0,sigma0,c0,s0,tau0,tau1,Rmax):
    B=gamma/(1-gamma);W=2*Rmax/sigma0;Cw=Rmax/sigma0+3*Rmax**3/sigma0**3
    Cv=B*(W/(2*np.sqrt(q0))+Cw)
    LE=np.sqrt(A)+gamma*np.sqrt(S*A)
    CA=gamma+LE*B/(2*np.sqrt(q0));lam=(1-gamma)*np.sqrt(q0/S)
    CPi=2*CA/lam;Cu=2*(Cv+CPi)/c0
    Cdeploy=B*(2/np.sqrt(q0)+tau1/(2*q0));C=Cdeploy+tau1*Cu
    return {'B':B,'Cv':Cv,'CA':CA,'lambda0':lam,'CPi':CPi,'Cu':Cu,'Cdeploy':Cdeploy,'C':C,'loss':C*C/(s0*tau0),'local_error_limit':tau0/(2*C)}
def main():
    rng=np.random.default_rng(27424001);gamma=.6;tau=.05
    examples=[];pairs=0;largest_actual_loss=0.;largest_deployed_error=0.
    for S in [3,5,8]:
        A=2;ref=np.full((S,A),.5);rho=np.full(S,1/S);raw=np.tile([-1.,1.],S)
        q0=(1-gamma)/(2*S);sigma0=1.;c0=.1;s0=.02
        C=constants(S,A,gamma,q0,sigma0,c0,s0,tau,tau,1.)
        accepted=0
        while accepted<12:
            P=rng.dirichlet(np.ones(S),size=(S,A));true=geo(P,raw,ref,rho,gamma)
            if true['c']<c0 or true['s']<s0:continue
            accepted+=1
            other=rng.dirichlet(np.ones(S),size=(S,A))
            for fraction in [.0001,.001,.01,.1,.4]:
                mixing=fraction*C['local_error_limit']/2
                estimated=(1-mixing)*P+mixing*other;hat=geo(estimated,raw,ref,rho,gamma)
                eps=np.max(np.sum(abs(P-estimated),axis=2))
                assert eps<=C['local_error_limit']
                assert min(true['q'].min(),hat['q'].min())>=q0-1e-13
                close(true['sigma'],1);close(hat['sigma'],1)
                assert min(true['c'],hat['c'])>=c0
                muhat=hat['q']+np.sqrt(hat['q'])*tau*hat['u']
                assert muhat.min()>0
                close(hat['E']@muhat,(1-gamma)*rho)
                pi=muhat.reshape(S,A)/muhat.reshape(S,A).sum(1)[:,None]
                close(occupancy(estimated,pi,rho,gamma),muhat)
                mu=occupancy(P,pi,rho,gamma)
                z=(mu-true['q'])/np.sqrt(true['q'])
                alpha=true['u']@z;e=z-alpha*true['u'];e_norm=np.linalg.norm(e)
                actual_error=np.linalg.norm(z-tau*true['u'])
                largest_deployed_error=max(largest_deployed_error,actual_error)
                assert actual_error<=C['C']*eps+2e-12
                assert alpha>=tau/2-1e-12
                assert np.linalg.norm(true['v']-hat['v'])<=C['Cv']*eps+2e-12
                assert np.linalg.norm(true['A']-hat['A'],2)<=C['CA']*eps+2e-12
                assert np.linalg.svd(true['A'],compute_uv=False)[-1]>=C['lambda0']-1e-12
                assert np.linalg.norm(true['Pi']-hat['Pi'],2)<=C['CPi']*eps+2e-12
                assert np.linalg.norm(true['u']-hat['u'])<=C['Cu']*eps+2e-12
                c=true['c'];s=true['s']
                loss=c*e_norm**2/(np.sqrt(s*s*alpha*alpha+e_norm**2)+s*alpha)
                largest_actual_loss=max(largest_actual_loss,loss)
                assert loss<=C['loss']*eps**2+2e-12
                x=true['v']@z;y=np.sqrt(max(0,z@z-x*x))
                close(s*x-c*y,-loss)
                close(true['E']@mu,(1-gamma)*rho)
                pairs+=1
        examples.append({'states':S,'actions_per_state':A,'population_models':accepted,'model_pairs':accepted*5,'constants':C})
    # Normal/calibration variation: the earlier genuine 3-state, 1/2/1 family.
    ell=np.sqrt(3/8);normal_examples=[]
    def coeff(p):
        c=np.sqrt(p/(1-.8*(1-p)**2));s=np.sqrt(1-c*c)
        return .2*(ell*c-np.sqrt(1-ell*ell)*s),c,s
    expected=.2*(5/(16*np.sqrt(3/8)))/np.sqrt(5/8)
    for eps in [1e-2,1e-3,1e-4,1e-5]:
        value,c,s=coeff(.5-eps)
        assert value<0
        normal_examples.append({'parameter_error':eps,'perfect_axis_fixed_ell_improvement':value,'loss_over_error':-value/eps,'critical':s})
    close(normal_examples[-1]['loss_over_error'],expected,2e-6)
    # At vanishing axial length, absolute transverse O(eps) is insufficient.
    shrinking=[]
    for eps in [.01,.001,.0001]:
        alpha=eps;e=eps;c=s=1/np.sqrt(2)
        loss=c*e*e/(np.sqrt(s*s*alpha*alpha+e*e)+s*alpha)
        close(loss,(np.sqrt(3)-1)*eps/2)
        shrinking.append({'axial_length':eps,'transverse_error':eps,'critical_loss':loss,'loss_over_error':loss/eps})
    report={'status':'passed','checks':checks,'maximum_error_including_finite_difference_limit':max_error,
        'full_support_population_MDPs':36,'actual_policy_model_pairs':pairs,
        'learner_source_imported':False,'environment_trajectories_or_new_transition_samples':0,
        'parameter_draws_are_population_arithmetic':True,'largest_actual_deployed_axis_error':largest_deployed_error,
        'largest_actual_critical_loss':largest_actual_loss,'general_constant_examples':examples,
        'fixed_calibration_normal_variation':normal_examples,'normal_linear_coefficient_limit':expected,
        'vanishing_axis_absolute_error_example':shrinking,
        'scope':['Pointwise critical-loss criterion includes q and proxy-normalization variation and true policy deployment.','A fixed known ell across a statistical model class needs fixed c or separately controlled calibration error.','General finite constants are deliberately conservative; no optimal dimension or coverage dependence is claimed.','The criterion gives quadratic safety and fixed positive gain under local floors, not automatic eta-safe-optimal regret.','Model-error convergence and a restricted calibration class are required before inferring an eta^-1 sufficient sampling rate.','Shrinking axis example refutes an inference from absolute transverse error alone; it does not refute all shrinking-ray constructions.'],
        'sources':{'perturbation_classification.md':sha('perturbation_classification.md'),'perturbation_classification_checks.py':sha('perturbation_classification_checks.py')}}
    target=HERE/'perturbation_classification.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
