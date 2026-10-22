"""Sound two-state interval enclosure for robust-improvement feasibility.

Uses a simultaneous Bernoulli-row event and the exact two-state flow identity.
No true transitions or true reference occupancies are inputs to inference.
"""
from __future__ import annotations
import numpy as np


def raw_variance_range(raw,reference,dlo,dhi):
    mean=np.sum(reference*raw,axis=1)
    second=np.sum(reference*raw*raw,axis=1)
    def variance(d):
        return (1-d)*second[0]+d*second[1]-((1-d)*mean[0]+d*mean[1])**2
    points=[dlo,dhi]
    slope=mean[1]-mean[0]
    if abs(slope)>1e-15:
        vertex=((second[1]-second[0])-2*mean[0]*slope)/(2*slope*slope)
        if dlo<=vertex<=dhi:points.append(float(vertex))
    values=[float(variance(d)) for d in points]
    return max(0.,min(values[:2])),max(values)


def mixed_interval(lower,upper,dlo,dhi):
    low=min((1-d)*lower[0]+d*lower[1] for d in [dlo,dhi])
    high=max((1-d)*upper[0]+d*upper[1] for d in [dlo,dhi])
    return float(low),float(high)


def enclose_box(p_lower,p_upper,raw,reference,initial,gamma,padding=1e-10):
    raw=np.asarray(raw).reshape(2,-1);reference=np.asarray(reference)
    p_lower=np.asarray(p_lower).reshape(raw.shape);p_upper=np.asarray(p_upper).reshape(raw.shape)
    assert np.all(p_lower>=0) and np.all(p_upper<=1) and np.all(p_upper>=p_lower)
    assert np.max(abs(reference.sum(1)-1))<1e-12
    b1=(1-gamma)*initial[1]
    Tlo=np.sum(reference*p_lower,axis=1);Thi=np.sum(reference*p_upper,axis=1)
    def state_mass(T):return float((b1+gamma*T[0])/(1-gamma*(T[1]-T[0])))
    dlo,dhi=state_mass(Tlo),state_mass(Thi)
    assert 0<=dlo<=dhi<=1
    hlo=np.arange(2)[:,None]-gamma*p_upper-b1
    hhi=np.arange(2)[:,None]-gamma*p_lower-b1
    Clo=np.sum(reference*np.minimum(raw*hlo,raw*hhi),axis=1)
    Chi=np.sum(reference*np.maximum(raw*hlo,raw*hhi),axis=1)
    square_low=np.where((hlo<=0)&(hhi>=0),0.,np.minimum(hlo*hlo,hhi*hhi))
    square_high=np.maximum(hlo*hlo,hhi*hhi)
    Hlo=np.sum(reference*square_low,axis=1);Hhi=np.sum(reference*square_high,axis=1)
    numerator=mixed_interval(Clo,Chi,dlo,dhi)
    h_second=mixed_interval(Hlo,Hhi,dlo,dhi)
    raw_variance=raw_variance_range(raw,reference,dlo,dhi)
    abs_low=0. if numerator[0]<=0<=numerator[1] else min(abs(numerator[0]),abs(numerator[1]))
    abs_high=max(abs(numerator[0]),abs(numerator[1]))
    low=abs_low/np.sqrt(raw_variance[1]*h_second[1]) if raw_variance[1]*h_second[1]>0 else 0.
    high=abs_high/np.sqrt(raw_variance[0]*h_second[0]) if raw_variance[0]*h_second[0]>0 else 1.
    return {'interval':[float(max(0.,min(1.,low-padding))),float(min(1.,max(0.,high+padding)))],
            'reference_state1_interval':[dlo,dhi],
            'covariance_numerator_interval':list(numerator),
            'flow_potential_second_moment_interval':list(h_second),
            'raw_proxy_variance_interval':list(raw_variance),
            'scope':'Sound mathematical interval superset, implemented in float64 with outward padding; not a general multi-state interval solver.'}


def diagnose(counts,raw,reference,initial,gamma,level,alpha=.01):
    counts=np.asarray(counts)
    assert counts.ndim==2 and counts.shape[1]==2
    n=counts.sum(1);assert np.all(n>0)
    points=counts[:,1]/n
    radius=np.sqrt(np.log(2*len(n)/alpha)/(2*n))
    lower=np.maximum(0.,points-radius);upper=np.minimum(1.,points+radius)
    result=enclose_box(lower,upper,raw,reference,initial,gamma)
    a,b=result['interval']
    decision='strict_improvement_exists' if level>b else 'only_reference_is_safe' if 0<level<a else 'abstain'
    result.update({'decision':decision,'alpha':alpha,'row_successor1_lower':lower.tolist(),
                   'row_successor1_upper':upper.tolist(),'same_data_as_model_plugin':True,
                   'does_not_certify_a_selected_policy':True})
    return result
