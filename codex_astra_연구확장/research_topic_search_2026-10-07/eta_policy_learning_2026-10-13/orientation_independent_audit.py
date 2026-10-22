"""Independent population audit of actual orientation-policy deployment."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
gamma=.8;tau=.2;low=1/np.sqrt(2);high=.9
e0=np.ones(4)/2;g=np.array([1,1,-1,-1])/2;b=np.array([1,-1,1,-1])/2;k=np.array([1,-1,-1,1])/2
n=(-17*g+4*b)/np.sqrt(305);m=(4*g+17*b)/np.sqrt(305)
v=(n+m)/np.sqrt(2);e=(m-n)/np.sqrt(2)
q=np.ones(4)/4;raw=2*v;initial=np.ones(2)/2
indicator=np.repeat(np.eye(2),2,axis=1)
prob=np.array([.2,.4,.6,.8]);P0=np.stack([1-prob,prob],axis=1)
E0=indicator-gamma*P0.T
checks=0;maximum_error=0.

def check(a,b,tol=2e-11):
    global checks,maximum_error
    checks+=1
    gap=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    maximum_error=max(maximum_error,gap)
    assert gap<=tol,(gap,a,b)
def rotation(theta):return np.eye(4)+(np.cos(theta)-1)*(np.outer(e,e)+np.outer(k,k))+np.sin(theta)*(np.outer(k,e)-np.outer(e,k))
def transition(theta):return ((indicator-E0@rotation(theta))/gamma).T
def occupancy(P,policy):
    T=np.einsum('sa,san->sn',policy,P.reshape(2,2,2))
    d=np.linalg.solve(np.eye(2)-gamma*T.T,(1-gamma)*initial)
    return (d[:,None]*policy).ravel()
def deploy(theta,hat):
    P=transition(theta);E=indicator-gamma*P.T
    mhat=rotation(hat).T@m;nom=q+(tau/2)*mhat
    policy=nom.reshape(2,2)/nom.reshape(2,2).sum(1)[:,None]
    actual=occupancy(P,policy);z=2*(actual-q)
    mtrue=rotation(theta).T@m;ktrue=rotation(theta).T@k
    alpha=mtrue@z;beta=ktrue@z
    loss=beta**2/(np.sqrt(alpha**2+2*beta**2)+alpha)
    x=raw@(actual-q)
    orth=2*(actual-q)-x*v;y=np.linalg.norm(orth)
    highgain=high*x-np.sqrt(1-high*high)*y
    return P,E,nom,policy,actual,z,alpha,beta,loss,highgain
def sha(name):return hashlib.sha256((HERE/name).read_bytes()).hexdigest()

def main():
    check(np.array([e0,g,b,k])@np.array([e0,g,b,k]).T,np.eye(4))
    check(E0,[[.36,.52,-.32,-.16],[-.16,-.32,.52,.36]])
    check(q@raw,0);check(q@raw**2,1)
    check(raw,np.array([8,-34,34,-8])/np.sqrt(610))
    check(E0@m,[0,0]);check(E0@k,[0,0]);check(np.linalg.norm(E0@n,1),2*np.sqrt(305)/25)
    minimum_p=1.;minimum_mu=1.;minimum_gain=1.;ratios=[];quadratic_gap=0.
    for theta in np.linspace(-.1,.1,81):
        P=transition(theta);E=indicator-gamma*P.T
        assert P.min()>=.1 and P.max()<=.9;minimum_p=min(minimum_p,P.min())
        check(P.sum(1),1);check(E@q,(1-gamma)*initial)
        check(occupancy(P,np.ones((2,2))/2),q)
        A=E/2;Q,_=np.linalg.qr(A.T);normal=Q@(Q.T@v)
        check(np.linalg.norm(normal),low);check(np.linalg.norm(v-normal),low)
        contrast=k@P[:,1];check(contrast,-np.sqrt(305)*np.sin(theta)/(20*np.sqrt(2)))
        for hat in np.linspace(-.1,.1,81):
            P,E,nom,policy,actual,z,alpha,beta,loss,gain=deploy(theta,hat)
            delta=hat-theta
            assert nom.min()>=.15-1e-12
            minimum_mu=min(minimum_mu,actual.min());minimum_gain=min(minimum_gain,gain)
            check(E@actual,(1-gamma)*initial)
            residual=(tau/4)*(1-np.cos(delta))*(E0@n)
            check(E@nom-(1-gamma)*initial,residual)
            correction=np.linalg.norm(actual-nom,1)
            bound=tau*np.sqrt(305)/10*(1-np.cos(delta))
            assert correction<=bound+2e-12
            check(z,alpha*(rotation(theta).T@m)+beta*(rotation(theta).T@k))
            assert alpha>=.184-1e-12 and alpha<=.212+1e-12
            assert abs(beta)>=.07*abs(delta)-1e-12
            assert abs(beta)<=.212*abs(delta)+1e-12
            assert loss>=.07**2/.433*delta**2-1e-12
            assert loss<=.123*delta**2+1e-12
            assert loss<=tau*delta**2+1e-12
            assert gain>=.05-1e-12
            if abs(delta)>1e-12:ratios.append(loss/delta**2)
            # Independently evaluate the raw reward geometry, including the full q mean.
            x=raw@(actual-q);orth=2*(actual-q)-x*v
            direct=low*x-np.sqrt(1-low**2)*np.linalg.norm(orth)
            check(direct,-loss)
            check(gain,(high-np.sqrt(1-high**2))*alpha/np.sqrt(2)-np.sqrt(.38)*loss)
    derivatives=[]
    for theta in [-.09,-.05,0,.05,.09]:
        for step in [1e-3,1e-4,1e-5]:
            minus=deploy(theta,theta-step);plus=deploy(theta,theta+step)
            beta_prime=(plus[7]-minus[7])/(2*step)
            coefficient=(plus[8]+minus[8])/(2*step**2)
            check(beta_prime,-tau/np.sqrt(2),2e-6)
            check(coefficient,tau/4,2e-6)
            derivatives.append({'theta':theta,'step':step,'actual_beta_derivative':beta_prime,'actual_loss_quadratic_coefficient':coefficient})
    report={'status':'passed','population_model_angles':81,'actual_deployments':81*81,
        'checks':checks,'maximum_numeric_error':maximum_error,'learner_source_imported':False,
        'environment_observations':0,'minimum_transition_probability':minimum_p,
        'minimum_actual_occupancy':minimum_mu,'minimum_actual_normalized_high_gain':minimum_gain,
        'actual_nonzero_error_loss_over_delta_squared_range':[min(ratios),max(ratios)],
        'certified_loss_bounds_normalized':[.07**2/.433,.123],
        'leading_loss_coefficient_normalized':tau/4,'leading_loss_coefficient_bounded':.2*tau/4,
        'derivative_checks':derivatives,'scope':['Full actual transition stochasticity and uniform-reference q checked.','Actual occupancy is recomputed from the deployed policy and true transition, not replaced with nominal occupancy.','Deployment correction is O(angle_error^2) by the exact flow-residual identity.','Fixed ray-length policy direction error remains nonzero first-order, giving nondegenerate quadratic loss.','Bounds concern the constructed policy, not a lower bound for all possible learners.','Fixed positive high-trust gain is a different target from near-optimal eta-safe full regret.','Matching minimax lower bound and general unknown-MDP rate remain unproved.','Known fixed q does not reveal angle in this family.'],
        'sources':{'orientation_geometry_exploration.md':sha('orientation_geometry_exploration.md'),
                   'orientation_independent_audit.md':sha('orientation_independent_audit.md'),
                   'orientation_independent_audit.py':sha('orientation_independent_audit.py')}}
    target=HERE/'orientation_independent_audit.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='derivative_checks'},indent=2))

if __name__=='__main__':main()
