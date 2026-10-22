"""Population demo with identical origin, q, proxy, and nominal policy."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
gamma=.8;tau=.2;ell=1/np.sqrt(2)
g=np.array([1.,1.,-1.,-1.])/2;b=np.array([1.,-1.,1.,-1.])/2;k=np.array([1.,-1.,-1.,1.])/2
n=(-17*g+4*b)/np.sqrt(305);m=(4*g+17*b)/np.sqrt(305);v=(n+m)/np.sqrt(2);e=(m-n)/np.sqrt(2)
q=np.ones(4)/4;raw=2*v;rho=np.ones(2)/2
C=np.repeat(np.eye(2),2,axis=1);p0=np.array([.2,.4,.6,.8]);P0=np.stack([1-p0,p0],axis=1)
E0=C-gamma*P0.T;nom=q+(tau/2)*m
pi0=nom.reshape(2,2)/nom.reshape(2,2).sum(1)[:,None]
checks=0;maximum_error=0.
def check(a,b,tol=2e-11):
    global checks,maximum_error
    checks+=1;gap=float(np.max(abs(np.asarray(a)-np.asarray(b))))
    maximum_error=max(maximum_error,gap);assert gap<=tol,(a,b,gap)
def rotation(parameter,family):
    a,b=(e,k) if family=='orientation' else (n,m)
    return np.eye(4)+(np.cos(parameter)-1)*(np.outer(a,a)+np.outer(b,b))+np.sin(parameter)*(np.outer(b,a)-np.outer(a,b))
def evaluate(parameter,family):
    E=E0@rotation(parameter,family);P=((C-E)/gamma).T
    assert P.min()>=.1 and P.max()<=.9
    check(P.sum(1),1);check(E@q,(1-gamma)*rho)
    T=np.einsum('sa,san->sn',pi0,P.reshape(2,2,2))
    d=np.linalg.solve(np.eye(2)-gamma*T.T,(1-gamma)*rho)
    mu=(d[:,None]*pi0).ravel();check(E@mu,(1-gamma)*rho)
    A=E/2;Q,_=np.linalg.qr(A.T);normal=Q@(Q.T@v);c=np.linalg.norm(v-normal);s=np.linalg.norm(normal)
    if family=='orientation':check([c,s],[ell,ell])
    else:check([c,s],[(np.cos(parameter)+np.sin(parameter))/np.sqrt(2),(np.cos(parameter)-np.sin(parameter))/np.sqrt(2)])
    z=2*(mu-q);x=v@z;y=np.linalg.norm(z-x*v)
    value=ell*x-np.sqrt(1-ell*ell)*y
    return {'family':family,'parameter':parameter,'max_row_transition_L1_error':float(np.max(abs(P-P0).sum(1))),
        'c':float(c),'critical_r':float(s),'known_reference_q':q.tolist(),
        'actual_occupancy':mu.tolist(),'actual_occupancy_L1_change':float(np.linalg.norm(mu-nom,1)),
        'actual_fixed_ell_improvement_normalized':float(value),'actual_fixed_ell_improvement_bounded':float(.2*value)}
def main():
    rows=[evaluate(sign*size,family) for family in ['orientation','normal'] for size in [.1,.05,.02,.01,.005,.001,.0001] for sign in [-1,1]]
    derivatives=[]
    for step in [1e-3,1e-4,1e-5]:
        minus=evaluate(-step,'normal');plus=evaluate(step,'normal')
        slope=(plus['actual_fixed_ell_improvement_normalized']-minus['actual_fixed_ell_improvement_normalized'])/(2*step)
        check(slope,tau,2e-6)
        orientation_plus=evaluate(step,'orientation');orientation_minus=evaluate(-step,'orientation')
        coefficient=-(orientation_plus['actual_fixed_ell_improvement_normalized']+orientation_minus['actual_fixed_ell_improvement_normalized'])/(2*step**2)
        check(coefficient,tau/4,2e-6)
        derivatives.append({'step':step,'normal_actual_utility_derivative':slope,'orientation_actual_quadratic_loss_coefficient':coefficient})
    report={'status':'passed','checks':checks,'maximum_error_including_derivative_approximation':maximum_error,
        'environment_samples':0,'same_nominal_policy_for_both_families':pi0.tolist(),
        'identical_reference_q_and_raw_proxy':True,'identical_calibration_ell_at_origin':ell,
        'normalized_leading_coefficients':{'normal_negative_parameter_loss':tau,'orientation_loss':tau/4},
        'bounded_leading_coefficients':{'normal_negative_parameter_loss':.2*tau,'orientation_loss':.2*tau/4},
        'rows':rows,'derivative_checks':derivatives,
        'scope':'Population actual-policy counterexample; no information lower bound or learned-rate estimate.',
        'sources':{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ['same_origin_perturbation_demo.md','same_origin_perturbation_demo.py']}}
    out=HERE/'same_origin_perturbation_demo.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(json.dumps({name:value for name,value in report.items() if name!='rows'},indent=2))
if __name__=='__main__':main()
