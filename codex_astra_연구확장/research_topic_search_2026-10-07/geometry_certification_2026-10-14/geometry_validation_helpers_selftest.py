"""Deterministic dense and analytic checks; no transition queries."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from geometry_validation_helpers import occupancy_interval,transition_intervals

HERE=Path(__file__).resolve().parent


def orientation_coefficients():
    g=np.asarray([1.,1.,-1.,-1.])/2
    b=np.asarray([1.,-1.,1.,-1.])/2
    k=np.asarray([1.,-1.,-1.,1.])/2
    n=(-17*g+4*b)/np.sqrt(305)
    m=(4*g+17*b)/np.sqrt(305)
    e=(m-n)/np.sqrt(2)
    v=(m+n)/np.sqrt(2)
    state=np.asarray([[1.,1.,0.,0.],[0.,0.,1.,1.]])
    base=np.asarray([[.8,.6,.4,.2],[.2,.4,.6,.8]])
    E=state-.8*base
    plane=np.outer(e,e)+np.outer(k,k)
    generator=np.outer(k,e)-np.outer(e,k)
    coeffs=np.asarray([(state-E@(np.eye(4)-plane))/.8,-E@plane/.8,-E@generator/.8])
    return coeffs.transpose(0,2,1).reshape(3,2,2,2),v


def actual_dense(C,pi,theta,gamma=.8,rho=(.5,.5)):
    basis=np.c_[np.ones(len(theta)),np.cos(theta),np.sin(theta)]
    P=np.einsum('tk,ksan->tsan',basis,C)
    T=np.sum(P*pi[None,:,:,None],axis=2)
    rhs=np.broadcast_to((1-gamma)*np.asarray(rho),(len(theta),2))
    d=np.linalg.solve(np.eye(2)[None,:,:]-gamma*np.swapaxes(T,1,2),rhs[:,:,None])[:,:,0]
    return P,(d[:,:,None]*pi).reshape(len(theta),4)


def full_minimum(mu,v):
    z=2*(mu-.25)
    x=z@v
    y=np.linalg.norm(z-x[:,None]*v,axis=1)
    norm=np.hypot(x,y)
    r=np.full(len(mu),1/np.sqrt(2))
    mask=(x<0)&(norm>1e-14)
    r[mask]=np.clip(-x[mask]/norm[mask],1/np.sqrt(2),.9)
    return r*x-np.sqrt(1-r*r)*y


def main():
    started=time.perf_counter()
    checks=pairs=dense_points=interior_roots=0
    max_formula_error=max_enclosure_violation=max_concavity_violation=0.
    C,v=orientation_coefficients()
    intervals=[(-.1,.1),(-.09,-.02),(-.001,.001),(.03,.08),(.05,.05),(.099999,.1)]
    families=[('orientation',C)]
    rng=np.random.default_rng(2901401)
    for j in range(8):
        const=rng.uniform(.35,.65,(2,2))
        cos=rng.uniform(-.12,.12,(2,2))
        sine=rng.uniform(-.2,.2,(2,2))
        coeff=np.zeros((3,2,2,2))
        coeff[0,:,:,1]=const;coeff[0,:,:,0]=1-const
        coeff[1,:,:,1]=cos;coeff[1,:,:,0]=-cos
        coeff[2,:,:,1]=sine;coeff[2,:,:,0]=-sine
        families.append((f'valid_random_family_{j}',coeff))
    policies=[np.asarray([[a,1-a],[b,1-b]]) for a in np.linspace(0,1,13) for b in np.linspace(0,1,13)]
    for name,C in families:
        for lo,hi in intervals:
            theta=np.linspace(lo,hi,801)
            trans=transition_intervals(C,lo,hi)
            lower,upper=np.asarray(trans['lower']),np.asarray(trans['upper'])
            for pi in (policies if name=='orientation' else policies[::13]):
                enclosed=occupancy_interval(C,pi,lo,hi)
                P,mu=actual_dense(C,pi,theta)
                points=np.asarray(enclosed['critical_points'])
                _,exact_critical=actual_dense(C,pi,points)
                n,d=np.asarray(enclosed['numerator_coefficients']),np.asarray(enclosed['denominator_coefficients'])
                basis=np.c_[np.ones(len(points)),np.cos(points),np.sin(points)]
                formula=basis@n/(basis@d)
                err=float(np.max(abs(formula-exact_critical[:,2:].sum(1))))
                max_formula_error=max(max_formula_error,err)
                assert err<=2e-12
                state1=mu[:,2:].sum(1)
                violation=max(0.,float(enclosed['d1_lower']-state1.min()),float(state1.max()-enclosed['d1_upper']))
                max_enclosure_violation=max(max_enclosure_violation,violation)
                assert violation<=2e-12
                assert np.all(P>=lower-2e-12) and np.all(P<=upper+2e-12)
                endpoints=np.asarray(enclosed['occupancy_endpoints'])
                assert np.all(endpoints>=0) and np.max(abs(endpoints.sum(1)-1))<=2e-12
                if name=='orientation':
                    value=full_minimum(mu,v)
                    bound=float(full_minimum(endpoints,v).min())
                    violation=max(0.,float(bound-value.min()))
                    max_concavity_violation=max(max_concavity_violation,violation)
                    assert violation<=2e-12
                    checks+=1
                interior_roots+=int(sum(lo+1e-12<t<hi-1e-12 for t in points))
                checks+=5;pairs+=1;dense_points+=len(theta)
    # Degenerate and nearly constant derivative branches.
    for magnitude in [0.,1e-16,1e-13]:
        C=np.zeros((3,2,2,2));C[0]=.5
        C[1,:,:,1]=magnitude;C[1,:,:,0]=-magnitude
        pi=np.asarray([[.2,.8],[.6,.4]])
        answer=occupancy_interval(C,pi,-.1,.1)
        _,mu=actual_dense(C,pi,np.linspace(-.1,.1,801))
        assert answer['d1_lower']<=mu[:,2:].sum(1).min()+1e-12
        assert answer['d1_upper']>=mu[:,2:].sum(1).max()-1e-12
        checks+=2
    # Invalid input rejection is verification, not statistical certification.
    valid,_=orientation_coefficients()
    bad=[lambda:occupancy_interval(np.zeros((2,2)),np.full((2,2),.5),-.1,.1),
         lambda:occupancy_interval(valid,np.zeros((2,2)),-.1,.1),
         lambda:occupancy_interval(valid,np.full((2,2),.5),-.2,.1),
         lambda:occupancy_interval(valid,np.full((2,2),.5),-.1,.1,gamma=1.)]
    for call in bad:
        try:
            call()
        except ValueError:
            checks+=1
        else:
            raise AssertionError('invalid input accepted')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'geometry_validation_helpers.py',Path(__file__),HERE/'audit_design_geometry.md']}
    data=dict(status='passed',deterministic_checks=checks,model_policy_interval_pairs=pairs,
              dense_model_policy_deployments=dense_points,interior_extrema_roots_checked=interior_roots,
              maximum_formula_vs_actual_flow_error=max_formula_error,
              maximum_dense_occupancy_enclosure_violation=max_enclosure_violation,
              maximum_full_correlation_concavity_bound_violation=max_concavity_violation,
              additional_environment_queries=0,source_sha256=hashes,
              formulas_analytic_dense_checks_not_a_proof=True,float64_guards_not_formal_directed_rounding=True,
              elapsed_seconds=time.perf_counter()-started)
    (HERE/'geometry_validation_helpers_selftest.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(data,indent=2),flush=True)


if __name__=='__main__':main()
