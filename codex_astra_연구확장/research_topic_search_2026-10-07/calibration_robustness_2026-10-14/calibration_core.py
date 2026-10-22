"""Joint orientation/calibration inference and full-optimum certification.

The public model is E=E_BASE S(phi) R(theta). Reference occupancy is fixed;
normal calibration is unknown. No exact-critical optimality cut is used.
"""
from pathlib import Path
import sys
import numpy as np
from calibration_interval_helpers import transition_intervals, occupancy_interval

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'geometry_certification_2026-10-14'))
import structured_certificate as old
orient = old.orient
geometry, occupancy, policy = old.geometry, old.occupancy, old.policy
value_grid, regret_policy, max_ray = old.value_grid, old.regret_policy, old.max_ray
centered_support_plane = old.centered_support_plane
max_linear, min_epigraph, max_outer_norm = old.max_linear, old.min_epigraph, old.max_outer_norm
functions, full_safety = old.functions, old.full_safety
Q, D, V, RAW, GAMMA, ELL, HIGH, GUARD = old.Q, old.D, old.V, old.RAW, old.GAMMA, old.ELL, old.HIGH, old.GUARD


def coefficients():
    n, m, e, k = orient.N_AXIS, orient.M_AXIS, orient.E_AXIS, orient.K_AXIS
    sp = np.outer(n,n)+np.outer(m,m)
    sg = np.outer(n,m)-np.outer(m,n)
    rp = np.outer(e,e)+np.outer(k,k)
    rg = np.outer(k,e)-np.outer(e,k)
    S = [np.eye(4)-sp, sp, sg]
    R = [np.eye(4)-rp, rp, rg]
    result = np.empty((3,3,2,2,2))
    for i in range(3):
        for j in range(3):
            P = -orient.E_BASE@S[j]@R[i]/GAMMA
            if i == j == 0:
                P += orient.STATE/GAMMA
            result[i,j] = P.T.reshape(2,2,2)
    return result


COEFF = coefficients()
NORMAL_AMPLITUDE = float(orient.E_BASE[1]@orient.N_AXIS)


def model(theta, phi):
    return np.einsum('i,j,ijsan->san', [1.,np.cos(theta),np.sin(theta)],
                     [1.,np.cos(phi),np.sin(phi)], COEFF)


def context(theta, phi):
    return geometry(model(theta,phi), RAW, np.full((2,2),.5), np.full(2,.5), GAMMA)


def confidence(counts, cfg):
    counts = np.asarray(counts)
    m = int(counts[0].sum())
    assert counts.shape == (4,2) and np.all(counts.sum(1) == m)
    width = float(cfg['phi_prior_halfwidth'])
    # Allocate alpha/2 across unit v and k contrasts. The v interval locates
    # phi; dividing the k interval by its positive c(phi) interval locates theta.
    radius = GAMMA/abs(NORMAL_AMPLITUDE)*np.sqrt(np.log(4/cfg['alpha_per_checkpoint'])/(2*m))
    normal = (np.array([0.,0.,1.,1.])-GAMMA*counts[:,1]/m-.1)/NORMAL_AMPLITUDE
    sval, yval = float(V@normal), float(orient.K_AXIS@normal)
    cmin = (np.cos(width)-np.sin(width))/np.sqrt(2)
    phi = float(np.arcsin(np.clip(sval,np.sin(np.pi/4-width),np.sin(np.pi/4+width)))-np.pi/4)
    phi_radius = float(radius/cmin)
    fi = [max(-width,phi-phi_radius),min(width,phi+phi_radius)]
    cs = [(np.cos(f)-np.sin(f))/np.sqrt(2) for f in fi]
    ratios = [(yval+error)/c for error in [-radius,radius] for c in cs]
    ti = [float(np.arcsin(np.clip(min(ratios),-np.sin(.1),np.sin(.1)))),
          float(np.arcsin(np.clip(max(ratios),-np.sin(.1),np.sin(.1))))]
    chat = (np.cos(phi)-np.sin(phi))/np.sqrt(2)
    theta = float(np.arcsin(np.clip(yval/chat,-np.sin(.1),np.sin(.1))))
    theta_radius = max(theta-ti[0],ti[1]-theta)
    return {'point_theta':theta,'point_phi':phi,
            'theta_interval':ti,'phi_interval':fi,
            'theta_radius':theta_radius,'phi_radius':phi_radius,'unit_contrast_radius':float(radius),
            'observed_contrasts':[sval,yval], 'alpha':cfg['alpha_per_checkpoint'],
            'row_samples':m,'finite_sample_joint_model_event':True,
            'phi_is_model_calibration_not_true_reward_correlation':True}


def candidate_bounds(pi, ti, fi, grid):
    bound = occupancy_interval(COEFF,pi,ti,fi)
    endpoints = np.array(bound['occupancy_endpoints'])
    f = functions(endpoints,grid)
    norm = float(max(np.linalg.norm(2*(endpoints-Q),axis=1)))+GUARD
    return np.min(f,axis=0)-GUARD,norm,bound


def safety_lower(pi, ti, fi):
    if np.max(abs(np.asarray(pi)-.5)) < 1e-15:
        return 0., occupancy_interval(COEFF,pi,ti,fi)
    _,_,bound = candidate_bounds(pi,ti,fi,[ELL])
    return min(full_safety(mu) for mu in bound['occupancy_endpoints'])-GUARD,bound


def build_cell(ti, fi, grid, witnesses, bank, anchors, eta, angle_step):
    trans = transition_intervals(COEFF,ti,fi)
    pmin,pmax = np.array(trans['lower'])[:,:,1].ravel(),np.array(trans['upper'])[:,:,1].ravel()
    C1 = np.array([0.,0.,1.,1.])
    A,b = np.vstack([C1-GAMMA*pmax,-(C1-GAMMA*pmin)]),np.array([.1,-.1])
    Z = max_outer_norm(A,b)
    cmax = (np.cos(fi[0])-np.sin(fi[0]))/np.sqrt(2)
    smin = (np.cos(fi[0])+np.sin(fi[0]))/np.sqrt(2)
    lower,upper,duals,witness_bounds = [],[],[],[]
    for i,r in enumerate(grid):
        witness = witnesses[i]
        f,_,bound = candidate_bounds(witness['policy'],ti,fi,[r])
        vl = max(0.,float(f[0]))
        g,offset,plane = centered_support_plane(V,D,Q,np.array(witness['occupancy']),r)
        vu,dual = max_linear(A,b,g)
        vu += offset+GUARD
        cone = max(0.,r*cmax-np.sqrt(1-r*r)*smin)*Z+GUARD
        vu = min(vu,cone)
        lower.append(vl);upper.append(max(vu,vl));witness_bounds.append(bound)
        dual.update(plane=plane,plane_offset=offset,cone_bound=cone)
        duals.append(dual)
    lower,upper = np.array(lower),np.array(upper)
    scores = []
    for candidate in bank:
        f,Zcand,bound = candidate_bounds(candidate['policy'],ti,fi,grid)
        safe,sbound = safety_lower(candidate['policy'],ti,fi)
        allowance = .5*angle_step*(Z+Zcand)
        regret_upper = float(max(upper-f))+allowance
        scores.append({'safety_lower':safe,'regret_upper':regret_upper,'angle_allowance':allowance,
                       'occupancy_interval':bound,'safety_occupancy_interval':sbound})
    # A known eta-safe witness gives an UPPER on the full optimum. This implies
    # F_h(optimum)>=V_h_lower-U. These cuts remain valid off criticality.
    best_witness = min((i for i,x in enumerate(scores) if x['safety_lower']>=-eta),
                       key=lambda i:(scores[i]['regret_upper'],i))
    feasible_upper = scores[best_witness]['regret_upper']
    high_floor = float(lower[-1]-feasible_upper)
    rows,rhs = [np.r_[a,0.] for a in A],list(b)
    rows.append(np.array([0.,0.,0.,0.,1.]));rhs.append(feasible_upper)
    if high_floor>0:
        rows.append(np.r_[-RAW,0.]);rhs.append(-high_floor/HIGH)
    for anchor in anchors:
        for i,r in enumerate(grid):
            g,offset,_ = centered_support_plane(V,D,Q,anchor,r)
            rows.append(np.r_[-g,-1.]);rhs.append(offset-lower[i])
        g,offset,_ = centered_support_plane(V,D,Q,anchor,ELL)
        rows.append(np.r_[-g,0.]);rhs.append(offset+eta)
        if high_floor>0:
            g,offset,_ = centered_support_plane(V,D,Q,anchor,HIGH)
            rows.append(np.r_[-g,0.]);rhs.append(offset-high_floor)
    optimum_lower,cert = min_epigraph(np.array(rows),np.array(rhs))
    for score in scores:
        score['excess_upper'] = score['regret_upper']-optimum_lower
    return {'theta_interval':list(ti),'phi_interval':list(fi),'transitions':trans,
            'outer_A':A.tolist(),'outer_b':b.tolist(),'outer_norm':Z,
            'V_lower':lower.tolist(),'V_upper':upper.tolist(),'V_upper_duals':duals,
            'V_lower_witness_intervals':witness_bounds,'candidate_cell_scores':scores,
            'certified_safe_witness_index':best_witness,'full_optimum_upper':feasible_upper,
            'high_utility_optimum_floor':high_floor,'optimum_lower':optimum_lower,
            'epigraph_A':np.array(rows).tolist(),'epigraph_b':rhs,'optimum_lower_certificate':cert,
            'exact_critical_optimum_conditions_used':False}


def infer(counts,cfg):
    ci = confidence(counts,cfg)
    nom = context(ci['point_theta'],ci['point_phi'])
    angles = np.linspace(np.arcsin(ELL),np.arcsin(HIGH),cfg['correlation_grid_points'])
    grid,angle_step = np.sin(angles),float(max(np.diff(angles)))
    values,_,mus,_ = value_grid(nom,grid)
    witnesses = [{'policy':policy(mu,2,2),'occupancy':mu} for mu in mus]
    bank = [{'name':'reference','fraction':None,'policy':np.full((2,2),.5),'nominal_occupancy':Q.copy()}]
    ray = max_ray(nom,ELL)
    bank.append({'name':'max_ray','fraction':0.,'policy':ray,
                 'nominal_occupancy':occupancy(nom['P'],ray,nom['rho'],GAMMA)})
    for fraction in cfg['candidate_budget_fractions']:
        mu,diag = regret_policy(nom,grid,values,ELL,cfg['eta']*fraction)
        bank.append({'name':f'budget_{fraction:g}','fraction':fraction,'policy':policy(mu,2,2),
                     'nominal_occupancy':mu,'solver':diag})
    anchors = [bank[3]['nominal_occupancy'],bank[5]['nominal_occupancy'],bank[7]['nominal_occupancy']]
    ts = np.linspace(*ci['theta_interval'],cfg['theta_cells']+1)
    fs = np.linspace(*ci['phi_interval'],cfg['phi_cells']+1)
    cells = [build_cell((float(t0),float(t1)),(float(f0),float(f1)),grid,witnesses,bank,anchors,cfg['eta'],angle_step)
             for t0,t1 in zip(ts[:-1],ts[1:]) for f0,f1 in zip(fs[:-1],fs[1:])]
    for i,candidate in enumerate(bank):
        safe,whole = safety_lower(candidate['policy'],ci['theta_interval'],ci['phi_interval'])
        excess = max(cell['candidate_cell_scores'][i]['excess_upper'] for cell in cells)
        candidate['certificate'] = {'safety_lower':safe,'regret_excess_upper':excess,
                                    'safety_certified':bool(safe>=-cfg['eta']),
                                    'joint_certified':bool(safe>=-cfg['eta'] and excess<=cfg['performance_epsilon']),
                                    'whole_occupancy_interval':whole,'same_full_eta_safe_optimum':True}
    chosen = min((i for i,x in enumerate(bank) if x['certificate']['safety_certified']),
                 key=lambda i:(bank[i]['certificate']['regret_excess_upper'],i))
    methods = {'reference':bank[0]['policy'],'joint_model_max_ray':bank[1]['policy'],
               'joint_model_half':next(x['policy'] for x in bank if x['name']=='budget_0.5'),
               'joint_model_full':next(x['policy'] for x in bank if x['name']=='budget_1'),
               'joint_model_certified':bank[chosen]['policy']}
    def serial(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
        if isinstance(x,list):return [serial(v) for v in x]
        return x
    return methods,serial({'confidence':ci,'grid':grid,'bank':bank,'selected_index':chosen,'cells':cells,
                          'V_lower_witnesses':witnesses,'epigraph_anchors':anchors,
                          'no_exact_critical_optimum_cuts':True,'global_nominal_optimizer_claimed':False,
                          'float64_not_formal_directed_rounding':True})
