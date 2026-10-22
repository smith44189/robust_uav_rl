"""Known-model robust improvement geometry and a conservative learned diagnostic.

The diagnostic tests EXISTENCE of a strictly improving robust-safe policy; it
does not certify a policy learned in an estimated model for deployment.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def occupancy(transition,policy,initial,gamma):
    matrix=np.einsum('sa,san->sn',policy,transition)
    d=np.linalg.solve(np.eye(len(initial))-gamma*matrix.T,(1-gamma)*initial)
    return (d[:,None]*policy).ravel()


def geometry(transition,initial,raw,gamma,reference_policy):
    ns,na,_=transition.shape
    q=occupancy(transition,reference_policy,initial,gamma)
    assert q.min()>0
    raw=np.asarray(raw).ravel();mean=float(q@raw)
    variance=float(q@((raw-mean)**2));assert variance>0
    reward=(raw-mean)/np.sqrt(variance)
    E=-gamma*transition.reshape(ns*na,ns).T
    E+=np.repeat(np.eye(ns),na,axis=1)
    A=E*np.sqrt(q)[None,:]
    v=np.sqrt(q)*reward
    normal=A.T@np.linalg.solve(A@A.T,A@v)
    tangent=v-normal
    c=float(np.linalg.norm(tangent));critical=float(np.linalg.norm(normal))
    Q=np.eye(ns*na)-np.outer(np.sqrt(q),np.sqrt(q))-np.outer(v,v)
    B=Q/np.sqrt(q)[None,:]
    result={'q':q,'d':q.reshape(ns,na).sum(1),'raw':raw,'reward':reward,'variance':variance,
            'E':E,'A':A,'v':v,'normal':normal,'tangent':tangent,'c':c,'critical':critical,
            'B':B,'gamma':gamma,'initial':initial,'reference_policy':reference_policy,
            'minimum_singular_value':float(np.linalg.svd(A,compute_uv=False)[-1])}
    assert abs(c*c+critical*critical-1)<1e-10
    return result


def utility(mu,model,r):
    x=float(model['reward']@mu)
    y=float(np.linalg.norm(model['B']@mu))
    return r*x-np.sqrt(1-r*r)*y


def projected_ray(model):
    if model['c']<1e-12:return None,None
    z=model['tangent']/model['c']
    negative=z < -1e-14
    tmax=float(np.min(-np.sqrt(model['q'][negative])/z[negative]))
    return z,tmax


def naive_sampled_td_residual(transition,model):
    """Population min E[(w-phi_s+gamma phi_next)^2], not mean-TD squared."""
    ns,na,_=transition.shape;gamma=model['gamma'];q=model['q'].reshape(ns,na)
    gram=np.zeros((ns,ns));rhs=np.zeros(ns)
    for s in range(ns):
        for a in range(na):
            for nxt in range(ns):
                feature=np.eye(ns)[s]-gamma*np.eye(ns)[nxt]
                mass=q[s,a]*transition[s,a,nxt]
                gram+=mass*np.outer(feature,feature)
                rhs+=mass*model['reward'][s*na+a]*feature
    potential=np.linalg.solve(gram,rhs)
    residual=float(max(0.,1-rhs@potential))
    return {'minimum_sampled_td_loss':residual,
            'wrong_c_squared_if_loss_used_as_controllability':residual,
            'wrong_critical':float(np.sqrt(max(0.,1-residual))),
            'fitted_potential':potential.tolist()}


def confidence_diagnostic(estimated,counts,raw,gamma,initial,reference_policy,level,alpha=.05,pseudocount=.5):
    """Fixed-count simultaneous Hoeffding + spectral perturbation confidence.

    The row generator is independent IID conditional on a requested row. The
    output abstains if observable state/variance floors are not certified.
    No action-occupancy floor is substituted into this certificate.
    """
    model=geometry(estimated,initial,raw,gamma,reference_policy)
    ns,na,_=estimated.shape;nrows=ns*na
    radius=np.sqrt(np.log(2*nrows*ns/alpha)/(2*np.asarray(counts)))
    bias=2*ns*pseudocount/(np.asarray(counts)+ns*pseudocount)
    transition_l1=float(min(2.,max(ns*radius+bias)))
    state_l1=float(min(2.,gamma*transition_l1/(1-gamma)))
    state_floor=float(model['d'].min()-state_l1)
    R=float(max(abs(np.asarray(raw).ravel())))
    variance_floor=float(model['variance']-3*R*R*state_l1)
    result={'estimated_critical':model['critical'],'transition_l1_radius':transition_l1,
            'state_l1_radius':state_l1,'certified_state_floor':state_floor,
            'certified_variance_floor':variance_floor,'minimum_singular_value':model['minimum_singular_value'],
            'alpha':alpha,'interval':[0.,1.],'decision':'abstain','utility_or_policy_certificate':False}
    if state_floor<=0 or variance_floor<=0:return result
    s0=np.sqrt(variance_floor)
    W=2*R/s0;Cw=R/s0+3*R**3/s0**3
    v_error=(W/(2*np.sqrt(state_floor))+Cw)*state_l1
    A_error=gamma*transition_l1+(1+gamma)*state_l1/(2*np.sqrt(state_floor))
    projection_error=min(1.,A_error/model['minimum_singular_value'])
    total=min(1.,v_error+projection_error)
    lower=max(0.,model['critical']-total);upper=min(1.,model['critical']+total)
    decision='strict_improvement_exists' if level>upper else 'only_reference_is_safe' if 0<level<lower else 'abstain'
    result.update({'interval':[lower,upper],'decision':decision,'critical_error_radius':total,
                   'v_error_bound':v_error,'flow_error_bound':A_error,'projection_error_bound':projection_error,
                   'no_minimum_action_probability_factor':True})
    return result
