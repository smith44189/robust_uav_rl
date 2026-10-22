"""Standard uniform model confidence and Bellman upper/lower certificates."""
import numpy as np


def radii(n, total_rows_and_levels=240, states=3, delta=.05):
    reward = np.sqrt(2*np.log(4*total_rows_and_levels/delta)/n)
    transition = np.sqrt(np.log(4*total_rows_and_levels*states/delta)/(2*n))
    return float(reward), float(transition)


def box_extreme(p, radius, v, maximize):
    """Optimize p' @ v over coordinate intervals intersected with the simplex."""
    lower = np.maximum(p-radius, 0)
    upper = np.minimum(p+radius, 1)
    distribution = lower.copy()
    remaining = 1-np.sum(distribution, axis=-1)
    order = np.argsort(v)
    if maximize:
        order = order[::-1]
    for index in order:
        increment = np.minimum(remaining, upper[...,index]-lower[...,index])
        distribution[...,index] += increment
        remaining -= increment
    assert np.max(np.abs(remaining)) < 1e-10
    return np.einsum('...s,s->...', distribution, v)


def policy_value(reward, transition, gamma, x, y):
    p = np.einsum('sa,sb,sabk->sk',x,y,transition)
    r = (1-gamma)*np.einsum('sa,sb,sab->s',x,y,reward)
    return np.linalg.solve(np.eye(len(x))-gamma*p,r)


def certify(reward, transition, gamma, x, y, n, delta=.05):
    v = policy_value(reward,transition,gamma,x,y)
    rrad, prad = radii(n,states=len(x),delta=delta)
    q_low = ((1-gamma)*np.maximum(reward-rrad,-1)
             +gamma*box_extreme(transition,prad,v,False))
    q_high = ((1-gamma)*np.minimum(reward+rrad,1)
              +gamma*box_extreme(transition,prad,v,True))
    low = np.einsum('sa,sab->sb',x,q_low)
    high = np.einsum('sa,sab->sb',x,q_high)
    alpha = np.max(high-v[:,None])
    beta = np.min(np.sum(y*low,axis=1)-v)
    raw_upper = (alpha-beta)/(1-gamma)
    empirical_q = ((1-gamma)*reward+gamma*np.einsum('sabk,k->sab',transition,v))
    empirical_backup = np.einsum('sa,sab->sb',x,empirical_q)
    policy_residual = np.max(np.abs(np.sum(y*empirical_backup,axis=1)-v))
    optimality_residual = np.max(empirical_backup-v[:,None])
    return {'upper':float(np.clip(raw_upper,0,2)), 'unclipped_upper':float(raw_upper),
            'alpha':float(alpha),'beta':float(beta),'critic':v.tolist(),
            'reward_radius':rrad,'transition_coordinate_radius':prad,
            'empirical_policy_residual':float(policy_residual),
            'uncorrected_empirical_optimality_bound':float(np.clip(optimality_residual/(1-gamma),0,2))}
