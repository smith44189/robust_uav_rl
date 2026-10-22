"""Maximum exact-safe-ray deployment from observed transition counts.

Known orientation family is imported read-only from the frozen prior stage.
No true theta, true policy occupancy, or population optimum enters inference.
"""
from pathlib import Path
import sys
import numpy as np

PRIOR=Path(__file__).resolve().parent.parent/'eta_policy_learning_2026-10-13'
sys.path.insert(0,str(PRIOR))
from orientation_policy_core import (rotation,M_AXIS,K_AXIS,CONTRAST_INVERSE,
                                     Q,SCALE,HIGH,LOW,evaluate,model)


def axis(theta):return rotation(theta).T@M_AXIS


def ray_limit(theta):
    u=axis(theta)
    return float(np.min(.5/(-u[u<0.])))


def max_ray_policy(theta):
    u=axis(theta);t=ray_limit(theta)*(1-1e-12)
    nominal=Q+.5*t*u
    assert np.min(nominal)>-1e-14
    nominal=np.maximum(nominal,0.)
    pi=nominal.reshape(2,2);pi=pi/pi.sum(axis=1,keepdims=True)
    return pi,t


def estimate(counts):
    counts=np.asarray(counts)
    phat=counts[:,1]/counts.sum(axis=1)
    sine=float(np.clip(-CONTRAST_INVERSE*(K_AXIS@phat),-np.sin(.1),np.sin(.1)))
    return float(np.arcsin(sine))


def select(method,counts):
    if method=='reference':return np.full((2,2),.5),0.,0.
    theta=0. if method=='fixed_max_ray_zero' else estimate(counts)
    if method not in ['fixed_max_ray_zero','estimated_max_ray']:raise ValueError(method)
    pi,t=max_ray_policy(theta)
    return pi,theta,t


def angle_radius(m,alpha):
    return float(CONTRAST_INVERSE/np.cos(.1)*np.sqrt(np.log(2/alpha)/(2*m)))


def sufficient_regret_excess(eta,error):
    """Bounded [0,1] reward units. A valid bound, not an exact regret gap."""
    return float(2*np.sqrt(SCALE*eta)+3*SCALE*abs(error)+2e-12)


def evaluate_output(true_theta,method,pi,estimated_theta,eta,epsilon):
    values=evaluate(true_theta,pi)
    error=float(abs(true_theta-estimated_theta))
    safe=bool(values['worst_low_improvement']>=-eta-1e-10)
    if method=='reference':
        high_coefficient=(HIGH-np.sqrt(1-HIGH*HIGH))/np.sqrt(2)
        excess_lower=SCALE*high_coefficient*ray_limit(true_theta)
        upper=None;performance=False
    else:
        upper=sufficient_regret_excess(eta,error)
        excess_lower=None;performance=bool(upper<=epsilon+1e-10)
    return {**values,'angle_error_evaluation_only':error,
            'actual_safety_evaluation_only':safe,
            'sufficient_full_regret_excess_upper_evaluation_only':upper,
            'reference_full_regret_excess_lower_evaluation_only':excess_lower,
            'sufficient_epsilon_optimality_evaluation_only':performance,
            'joint_sufficient_success_evaluation_only':bool(safe and performance),
            'exact_eta_safe_optimal_regret_is_not_computed':True}
