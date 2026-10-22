"""Finite model-set safety and SAME full eta-optimum performance certificate.

Scope: the known fixed-q, one-angle two-state orientation family. All model
and policy optimization envelopes use outward float64 guards, not exact LP
values or formal interval arithmetic. Statistical coverage is non-asymptotic.
"""
from pathlib import Path
import itertools
import sys
import numpy as np
from scipy.optimize import linprog
from geometry_validation_helpers import occupancy_interval,transition_intervals

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'nearcritical_validation_2026-10-14'
OLD=HERE.parent/'eta_policy_learning_2026-10-13'
sys.path.insert(0,str(PRIOR));sys.path.insert(0,str(OLD))
import orientation_policy_core as orient
from finite_learning_core import geometry,occupancy,policy,value_grid,regret_policy,max_ray
from numerical_certificate import centered_support_plane

Q=np.full(4,.25);D=np.full(4,.5);V=orient.V.copy();RAW=2*V
GAMMA=.8;ELL=float(1/np.sqrt(2));HIGH=.9;GUARD=2e-8


def coefficients():
    plane=np.outer(orient.E_AXIS,orient.E_AXIS)+np.outer(orient.K_AXIS,orient.K_AXIS)
    generator=np.outer(orient.K_AXIS,orient.E_AXIS)-np.outer(orient.E_AXIS,orient.K_AXIS)
    mats=[(orient.STATE-orient.E_BASE@(np.eye(4)-plane))/GAMMA,
          -orient.E_BASE@plane/GAMMA,-orient.E_BASE@generator/GAMMA]
    return np.asarray([m.T.reshape(2,2,2) for m in mats])


COEFF=coefficients()


def model(theta):
    return np.einsum('k,ksan->san',np.array([1.,np.cos(theta),np.sin(theta)]),COEFF)


def context(theta):
    return geometry(model(theta),RAW,np.full((2,2),.5),np.full(2,.5),GAMMA)


def functions(mu,grid):
    mu=np.atleast_2d(mu);grid=np.atleast_1d(grid)
    z=2*(mu-Q);x=z@V;y=np.linalg.norm(z-x[:,None]*V,axis=1)
    return x[:,None]*grid[None,:]-y[:,None]*np.sqrt(1-grid*grid)[None,:]


def full_safety(mu,ell=ELL,high=HIGH):
    z=2*(np.asarray(mu)-Q);x=float(V@z);length=float(np.linalg.norm(z))
    r=ell if x>=0 or length<1e-14 else float(np.clip(-x/length,ell,high))
    return float(functions(mu,[r])[0,0])


def confidence(counts,alpha):
    counts=np.asarray(counts);m=int(counts[0].sum())
    assert counts.shape==(4,2) and np.all(counts.sum(1)==m)
    sine=float(-orient.CONTRAST_INVERSE*(orient.K_AXIS@(counts[:,1]/m)))
    clipped=float(np.clip(sine,-np.sin(.1),np.sin(.1)))
    point=float(np.arcsin(clipped))
    radius=float(orient.CONTRAST_INVERSE/np.cos(.1)*np.sqrt(np.log(2/alpha)/(2*m)))
    return {'point':point,'radius':radius,'lower':max(-.1,point-radius),'upper':min(.1,point+radius),
            'alpha':alpha,'finite_sample_Hoeffding_model_event':True,
            'candidate_union_penalty_required':False,'row_samples':m}


def flow_polytope(lo,hi):
    interval=transition_intervals(COEFF,lo,hi)
    pmin=np.array(interval['lower'])[:,:,1].ravel();pmax=np.array(interval['upper'])[:,:,1].ravel()
    state1=np.array([0.,0.,1.,1.])
    A=np.vstack([state1-GAMMA*pmax,-(state1-GAMMA*pmin)])
    b=np.array([.1,-.1])
    return A,b,interval


def max_linear(A,b,c):
    solve=linprog(-c,A_ub=A,b_ub=b,A_eq=np.ones((1,4)),b_eq=[1.],bounds=(0,None),method='highs')
    if not solve.success:raise RuntimeError(solve.message)
    weight=np.maximum(-solve.ineqlin.marginals,0.);potential=float(-solve.eqlin.marginals[0])
    deficit=max(0.,float(np.max(c-A.T@weight-potential)))
    potential+=deficit+GUARD
    upper=float(potential+b@weight)+GUARD
    return upper,{'weights':weight.tolist(),'potential':potential,'bound':upper,
                  'dual_residual':float(np.max(c-A.T@weight-potential))}


def min_epigraph(A,b):
    c=np.array([0.,0.,0.,0.,1.]);E=np.array([[1.,1.,1.,1.,0.]])
    solve=linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=[1.],bounds=(0,None),method='highs')
    if not solve.success:raise RuntimeError(solve.message)
    weight=np.minimum(solve.ineqlin.marginals,0.);potential=float(solve.eqlin.marginals[0])
    tweight=float(A[:,4]@weight)
    if tweight>1:weight*=1/tweight
    weight*=1-1e-10
    deficit=max(0.,float(np.max(potential+A[:,:4].T@weight)))
    potential-=deficit+GUARD
    lower=max(0.,float(potential+b@weight)-GUARD)
    return lower,{'weights':weight.tolist(),'potential':potential,'bound':lower,
                  'flow_dual_residual':float(np.max(potential+A[:,:4].T@weight)),
                  'epigraph_dual_residual':float(A[:,4]@weight-1)}


def max_outer_norm(A,b):
    candidates=[]
    constraints=np.vstack([-np.eye(4),A]);rhs=np.r_[np.zeros(4),b]
    for active in itertools.combinations(range(len(rhs)),3):
        matrix=np.vstack([np.ones(4),constraints[list(active)]])
        if abs(np.linalg.det(matrix))<1e-12:continue
        mu=np.linalg.solve(matrix,np.r_[1.,rhs[list(active)]])
        if np.max(constraints@mu-rhs)<2e-10:
            candidates.append(float(np.linalg.norm(2*(mu-Q))))
    if not candidates:raise RuntimeError('No outer vertices found')
    return min(np.sqrt(3)+GUARD,max(candidates)+GUARD)


def candidate_bounds(pi,lo,hi,grid):
    bounds=occupancy_interval(COEFF,pi,lo,hi)
    endpoints=np.array(bounds['occupancy_endpoints']);f=functions(endpoints,grid)
    return np.min(f,axis=0)-GUARD,max(np.linalg.norm(2*(endpoints-Q),axis=1))+GUARD,bounds


def build_cell(lo,hi,grid,witnesses,anchors,eta):
    A,b,transitions=flow_polytope(lo,hi);Z=max_outer_norm(A,b)
    lower=[];upper=[];value_duals=[];witness_bounds=[]
    c=float(np.sqrt(1-ELL*ELL));ah=HIGH*c-np.sqrt(1-HIGH*HIGH)*ELL
    for i,r in enumerate(grid):
        witness=witnesses[i]
        f,_,bounds=candidate_bounds(witness['policy'],lo,hi,[r])
        vl=max(0.,float(f[0]))
        if i==0:
            vl=0.;vu=GUARD;dual={'critical_value_exact_zero':True}
        else:
            g,offset,plane=centered_support_plane(V,D,Q,np.array(witness['occupancy']),r)
            vu,dual=max_linear(A,b,g);vu+=offset+GUARD
            # For every true model: x=c alpha, y>=ell|alpha|.
            # Its positive value is <=(r*c-beta*ell)*||z||.
            cone_bound=max(0.,r*c-np.sqrt(1-r*r)*ELL)*Z+GUARD
            vu=min(vu,cone_bound);dual.update(plane=plane,plane_offset=offset,cone_bound=cone_bound)
        lower.append(vl);upper.append(max(vu,vl))
        value_duals.append(dual);witness_bounds.append(bounds)
    lower=np.array(lower);upper=np.array(upper)
    rows=[np.r_[a,0.] for a in A];rhs=list(b)
    # Every full eta-regret optimizer has alpha>=tau>=5/7. This is
    # a proved necessary optimality condition, not a smaller benchmark class.
    rows.append(np.r_[-RAW,0.]);rhs.append(-c*5/7)
    for anchor in anchors:
        for i,r in enumerate(grid):
            g,offset,_=centered_support_plane(V,D,Q,anchor,r)
            rows.append(np.r_[-g,-1.]);rhs.append(offset-lower[i])
        g,offset,_=centered_support_plane(V,D,Q,anchor,ELL)
        rows.append(np.r_[-g,0.]);rhs.append(offset+eta)
        g,offset,_=centered_support_plane(V,D,Q,anchor,HIGH)
        rows.append(np.r_[-g,0.]);rhs.append(offset-ah*5/7)
    lower_opt,certificate=min_epigraph(np.array(rows),np.array(rhs))
    return {'interval':[lo,hi],'outer_A':A.tolist(),'outer_b':b.tolist(),'outer_norm':Z,
            'V_lower':lower.tolist(),'V_upper':upper.tolist(),'V_upper_duals':value_duals,
            'V_lower_witness_intervals':witness_bounds,
            'optimum_lower':lower_opt,'optimum_lower_certificate':certificate,
            'epigraph_A':np.array(rows).tolist(),'epigraph_b':rhs,
            'transitions':transitions}


def infer(counts,cfg):
    ci=confidence(counts,cfg['alpha_per_checkpoint']);nom=context(ci['point'])
    angle=np.linspace(np.arcsin(ELL),np.arcsin(HIGH),cfg['correlation_grid_points']);grid=np.sin(angle)
    values,_,mus,_=value_grid(nom,grid)
    witnesses=[{'policy':policy(mu,2,2),'occupancy':mu} for mu in mus]
    bank=[{'name':'reference','fraction':None,'policy':np.full((2,2),.5),'nominal_occupancy':Q.copy()},
          {'name':'max_ray','fraction':0.,'policy':max_ray(nom,ELL),'nominal_occupancy':None}]
    bank[1]['nominal_occupancy']=occupancy(nom['P'],bank[1]['policy'],nom['rho'],GAMMA)
    for fraction in cfg['candidate_budget_fractions']:
        mu,diag=regret_policy(nom,grid,values,ELL,cfg['eta']*fraction)
        bank.append({'name':f'budget_{fraction:g}','fraction':fraction,'policy':policy(mu,2,2),
                     'nominal_occupancy':mu,'solver':diag})
    endpoints=np.linspace(ci['lower'],ci['upper'],cfg['confidence_cells']+1)
    anchors=[bank[2]['nominal_occupancy'],bank[4]['nominal_occupancy'],bank[6]['nominal_occupancy']]
    cells=[build_cell(float(lo),float(hi),grid,witnesses,anchors,cfg['eta']) for lo,hi in zip(endpoints[:-1],endpoints[1:])]
    angle_step=float(max(np.diff(angle)))
    for item in bank:
        _,_,whole=candidate_bounds(item['policy'],ci['lower'],ci['upper'],grid)
        safety_lower=min(full_safety(mu) for mu in whole['occupancy_endpoints'])-GUARD
        if item['name']=='reference':safety_lower=0.
        cell_scores=[]
        for cell in cells:
            f,Zcand,bounds=candidate_bounds(item['policy'],*cell['interval'],grid)
            allowance=.5*angle_step*(cell['outer_norm']+Zcand)
            regret_upper=float(max(np.array(cell['V_upper'])-f))+allowance
            excess=regret_upper-cell['optimum_lower']
            cell_scores.append({'regret_upper':regret_upper,'excess_upper':excess,'angle_allowance':allowance,
                                'occupancy_interval':bounds})
        gap=max(x['excess_upper'] for x in cell_scores)
        item['certificate']={'safety_lower':safety_lower,'regret_excess_upper':gap,
                             'safety_certified':bool(safety_lower>=-cfg['eta']),
                             'joint_certified':bool(safety_lower>=-cfg['eta'] and gap<=cfg['performance_epsilon']),
                             'cell_scores':cell_scores,'whole_occupancy_interval':whole,
                             'full_policy_eta_safe_optimum_benchmark':True}
    feasible=[(i,p) for i,p in enumerate(bank) if p['certificate']['safety_certified']]
    chosen,item=min(feasible,key=lambda x:(x[1]['certificate']['regret_excess_upper'],x[0]))
    methods={'reference':bank[0]['policy'],'nominal_max_ray':bank[1]['policy'],
             'nominal_half':next(b['policy'] for b in bank if b['name']=='budget_0.5'),
             'nominal_full':next(b['policy'] for b in bank if b['name']=='budget_1'),
             'geometry_certified':item['policy']}
    def serial(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
        if isinstance(value,list):return [serial(v) for v in value]
        return value
    return methods,serial({'confidence':ci,'grid':grid,'bank':bank,'selected_index':chosen,'cells':cells,
                           'V_lower_witnesses':witnesses,'epigraph_anchors':anchors,
                           'finite_sample_model_confidence':True,'gaussian_interval_used':False,
                           'finite_bank_does_not_replace_full_optimum_benchmark':True,
                           'global_nominal_optimizer_claimed':False,'float64_not_directed_rounding':True})
