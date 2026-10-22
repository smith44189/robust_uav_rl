"""Dense deterministic verification of the E_BASE S_phi R_theta family."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from calibration_interval_helpers import transition_intervals,occupancy_interval

HERE=Path(__file__).resolve().parent


def fixture():
    g=np.asarray([1.,1.,-1.,-1.])/2;b=np.asarray([1.,-1.,1.,-1.])/2
    k=np.asarray([1.,-1.,-1.,1.])/2
    n=(-17*g+4*b)/np.sqrt(305);m=(4*g+17*b)/np.sqrt(305)
    v=(n+m)/np.sqrt(2);e=(m-n)/np.sqrt(2)
    state=np.asarray([[1.,1.,0.,0.],[0.,0.,1.,1.]])
    E=state-.8*np.asarray([[.8,.6,.4,.2],[.2,.4,.6,.8]])
    Ap=np.outer(n,n)+np.outer(m,m);Bp=np.outer(n,m)-np.outer(m,n)
    At=np.outer(e,e)+np.outer(k,k);Bt=np.outer(k,e)-np.outer(e,k)
    Rs=[np.eye(4)-At,At,Bt];Ss=[np.eye(4)-Ap,Ap,Bp]
    C=np.empty((3,3,2,2,2))
    for i in range(3):
        for j in range(3):
            P=-E@Ss[j]@Rs[i]/.8
            if i==j==0:P+=state/.8
            C[i,j]=P.T.reshape(2,2,2)
    return C,v,E,state,At,Bt,Ap,Bp


def dense_actual(C,pi,theta,phi):
    tb=np.c_[np.ones(len(theta)),np.cos(theta),np.sin(theta)]
    pb=np.c_[np.ones(len(phi)),np.cos(phi),np.sin(phi)]
    P=np.einsum('ti,tj,ijsan->tsan',tb,pb,C)
    T=np.sum(P*pi[None,:,:,None],axis=2)
    d=np.linalg.solve(np.eye(2)[None]- .8*np.swapaxes(T,1,2),np.full((len(theta),2,1),.1))[:,:,0]
    return P,(d[:,:,None]*pi).reshape(len(theta),4)


def full_minimum(mu,v):
    z=2*(mu-.25);x=z@v;y=np.linalg.norm(z-x[:,None]*v,axis=1);r=np.full(len(mu),1/np.sqrt(2))
    length=np.hypot(x,y);mask=(x<0)&(length>1e-14)
    r[mask]=np.clip(-x[mask]/length[mask],1/np.sqrt(2),.9)
    return r*x-np.sqrt(1-r*r)*y


def main():
    started=time.perf_counter();C,v,E,state,At,Bt,Ap,Bp=fixture()
    rectangles=[((-.1,.1),(-.01,.01)),((-.001,.001),(-.001,.001)),
                ((.1,.1),(-.01,.01)),((-.1,.1),(0.,0.)),
                ((-.06,.02),(.008,.008)),((.05,.05),(-.005,.005)),
                ((0.,0.),(0.,0.)),((-.01,.02),(.009,.01))]
    policies=[np.asarray([[a,1-a],[b,1-b]]) for a in np.linspace(0,1,9) for b in np.linspace(0,1,9)]
    checks=pairs=dense_evaluations=0;max_violation=max_utility_violation=max_critical_error=0.
    max_direct_coefficient_error=max_q_error=0.
    for theta in np.linspace(-.1,.1,9):
        for phi in np.linspace(-.01,.01,9):
            R=np.eye(4)+(np.cos(theta)-1)*At+np.sin(theta)*Bt
            S=np.eye(4)+(np.cos(phi)-1)*Ap+np.sin(phi)*Bp
            direct=(state-E@S@R)/.8
            tc=np.asarray([1.,np.cos(theta),np.sin(theta)]);pc=np.asarray([1.,np.cos(phi),np.sin(phi)])
            P=np.einsum('i,j,ijsan->san',tc,pc,C)
            error=float(np.max(abs(P-direct.T.reshape(2,2,2))));max_direct_coefficient_error=max(max_direct_coefficient_error,error)
            assert error<2e-12 and P.min()>0 and np.max(abs(P.sum(-1)-1))<2e-12
            T=P.mean(1)
            d=np.linalg.solve(np.eye(2)-.8*T.T,np.full(2,.1));q=(d[:,None]*np.full((2,2),.5)).ravel()
            qerror=float(np.max(abs(q-.25)));max_q_error=max(max_q_error,qerror);assert qerror<2e-12
            flow=state-.8*P.reshape(4,2).T
            row=np.linalg.qr((flow*.5).T)[0];proj=v-row@(row.T@v)
            crit=float(np.sqrt(max(0.,1-np.linalg.norm(proj)**2)))
            expected=float((np.cos(phi)+np.sin(phi))/np.sqrt(2))
            error=abs(crit-expected);max_critical_error=max(max_critical_error,error);assert error<2e-12
            checks+=4
    for theta_interval,phi_interval in rectangles:
        ts,ps=np.meshgrid(np.linspace(*theta_interval,41),np.linspace(*phi_interval,31),indexing='ij')
        theta,phi=ts.ravel(),ps.ravel()
        trans=transition_intervals(C,theta_interval,phi_interval)
        lower,upper=np.asarray(trans['lower']),np.asarray(trans['upper'])
        for pi in policies:
            answer=occupancy_interval(C,pi,theta_interval,phi_interval)
            P,mu=dense_actual(C,pi,theta,phi)
            assert np.all(P>=lower-2e-12) and np.all(P<=upper+2e-12)
            state1=mu[:,2:].sum(1)
            violation=max(0.,answer['d1_lower']-float(state1.min()),float(state1.max())-answer['d1_upper'])
            max_violation=max(max_violation,violation);assert violation<2e-12
            endpoints=np.asarray(answer['occupancy_endpoints'])
            assert endpoints.min()>=0 and np.max(abs(endpoints.sum(1)-1))<2e-12
            value=full_minimum(mu,v);bound=float(full_minimum(endpoints,v).min())
            violation=max(0.,bound-float(value.min()));max_utility_violation=max(max_utility_violation,violation);assert violation<2e-12
            if phi_interval[0]==phi_interval[1]:
                width=answer['d1_upper']-answer['d1_lower']
                densewidth=float(state1.max()-state1.min())
                # A dense mesh may miss an interior true extremum; inspect its
                # analytic roots before calling the singleton enclosure sharp.
                roots=answer['conditional_critical_points']['phi'][0]
                if roots:
                    _,at_roots=dense_actual(C,pi,np.asarray(roots),np.full(len(roots),phi_interval[0]))
                    rootmass=at_roots[:,2:].sum(1);truewidth=float(rootmass.max()-rootmass.min())
                    assert width-truewidth<=2*answer['numeric_guard']+2e-12
                    checks+=1
            checks+=4;pairs+=1;dense_evaluations+=len(theta)
    bad=[lambda:transition_intervals(np.zeros((3,3)),(-.1,.1),(-.01,.01)),
         lambda:occupancy_interval(C,np.zeros((2,2)),(-.1,.1),(-.01,.01)),
         lambda:transition_intervals(C,(-.2,.1),(-.01,.01)),
         lambda:transition_intervals(C,(-.1,.1),(-.02,.01))]
    for call in bad:
        try:call()
        except ValueError:checks+=1
        else:raise AssertionError('invalid input accepted')
    paths=[HERE/'calibration_interval_helpers.py',Path(__file__)]
    data=dict(status='passed',composition='E_BASE @ S_phi @ R_theta',
        coefficient_axes=['theta constant/cos/sin','phi constant/cos/sin','state','action','successor'],
        deterministic_checks=checks,model_policy_rectangles=pairs,dense_actual_policy_deployments=dense_evaluations,
        public_family_model_checks=81,maximum_occupancy_enclosure_violation=max_violation,
        maximum_full_interval_utility_lower_violation=max_utility_violation,
        maximum_direct_vs_coefficients_error=max_direct_coefficient_error,
        maximum_reference_q_error=max_q_error,maximum_theta_independent_critical_formula_error=max_critical_error,
        critical_formula='s(phi)=(cos(phi)+sin(phi))/sqrt(2)',singleton_phi_sharpness_checked=True,
        additional_environment_queries=0,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        analytic_inequalities_not_dense_sampling_are_the_bound_basis=True,float64_guards_not_formal_directed_rounding=True,
        elapsed_seconds=time.perf_counter()-started)
    (HERE/'calibration_interval_helpers_selftest.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(data,indent=2),flush=True)


if __name__=='__main__':main()
