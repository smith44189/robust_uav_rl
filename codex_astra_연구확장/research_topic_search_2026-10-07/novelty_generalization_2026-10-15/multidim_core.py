"""Unknown-q certification in a public two-parameter transition family.

No fixed-q proxy normalization, critical calibration identity or ray-optimum
cut is used. Every candidate is compared with the same full eta-safe optimum.
"""
from pathlib import Path
import itertools
import sys,time
import numpy as np
from scipy.stats import beta
from scipy.optimize import minimize
from multidim_interval import utility_bounds,normalization_remainder,critical_bounds

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'geometry_certification_2026-10-14'))
import structured_certificate as previous
from finite_learning_core import utilities,minimum_utility
geometry,occupancy,policy=previous.geometry,previous.occupancy,previous.policy
value_grid,regret_policy,max_ray=previous.value_grid,previous.regret_policy,previous.max_ray
max_linear,min_epigraph=previous.max_linear,previous.min_epigraph
centered_support_plane=previous.centered_support_plane
RAW=previous.RAW.copy();REF=np.full((2,2),.5);RHO=np.full(2,.5)
GAMMA=.8;ELL=float(1/np.sqrt(2));HIGH=.9;GUARD=2e-8
BASE=np.column_stack((1-np.array([.2,.4,.6,.8]),[.2,.4,.6,.8])).reshape(2,2,2)
SLOPE=np.zeros_like(BASE);SLOPE[0,0]=[-1.,1.]
SLOPE1=np.zeros_like(BASE);SLOPE1[1,1]=[-1.,1.]
COEFF=np.stack((BASE,SLOPE,SLOPE1))


def model(t):return BASE+float(t[0])*SLOPE+float(t[1])*SLOPE1
def context(t):return geometry(model(t),RAW,REF,RHO,GAMMA)


def confidence(counts,cfg):
    counts=np.asarray(counts,dtype=int)
    assert counts.shape==(2,2) and np.all(counts.sum(1)>0)
    alpha=cfg['alpha_per_checkpoint']/2
    box=[];points=[];unintersected=[];fallback=False
    for row,base in zip(counts,[.2,.8]):
        n0,n1=map(int,row);m=n0+n1
        pl=0. if n1==0 else float(beta.ppf(alpha/2,n1,n0+1))
        pu=1. if n0==0 else float(beta.ppf(1-alpha/2,n1+1,n0))
        pl=max(0.,float(np.nextafter(pl-1e-12,-np.inf)))
        pu=min(1.,float(np.nextafter(pu+1e-12,np.inf)))
        unintersected.append([pl,pu])
        lo=max(cfg['parameter_lower'],pl-base);hi=min(cfg['parameter_upper'],pu-base)
        if lo>hi: fallback=True
        box.append([lo,hi]);points.append(n1/m-base)
    if fallback:box=[[cfg['parameter_lower'],cfg['parameter_upper']] for _ in range(2)]
    points=[float(np.clip(p,*interval)) for p,interval in zip(points,box)]
    return {'point':points,'box':box,'unintersected_probability_interval':unintersected,
            'alpha_per_row':alpha,'alpha_per_checkpoint':cfg['alpha_per_checkpoint'],
            'row_samples':counts.sum(1).tolist(),'empty_intersection_fallback_to_prior':fallback,
            'probability_interval_float64_guard':1e-12,
            'method':'Two Clopper-Pearson row intervals, row/checkpoint union event',
            'true_reference_occupancy_input':False}


def bounds(pi,interval,grid):
    return utility_bounds(COEFF,RAW,REF,RHO,GAMMA,pi,interval,grid)


def scenario_robust_policy(interval,cfg,half_policy):
    """Standard finite-scenario robust optimization; later continuum certification.

    Nonconvex policy coordinates and numerical grid solvers are explicit.
    This is a baseline implementation, not an exact robust-global oracle.
    """
    started=time.perf_counter()
    angles=np.linspace(np.arcsin(ELL),np.arcsin(HIGH),cfg['scenario_correlation_points'])
    grid=np.sin(angles);ts=list(itertools.product(*[np.linspace(*axis,cfg['scenario_points_per_axis']) for axis in interval]))
    contexts=[context(t) for t in ts]
    values=[value_grid(ctx,grid)[0] for ctx in contexts]
    def pi(x):return np.array([[x[0],1-x[0]],[x[1],1-x[1]]])
    def evaluations(x):
        result=[]
        for ctx,v in zip(contexts,values):
            mu=occupancy(ctx['P'],pi(x),RHO,GAMMA)
            f=utilities(ctx,mu,grid)[0]
            safe=minimum_utility(ctx,mu,ELL,HIGH)[0]
            result.extend(x[2]-v+f);result.append(cfg['eta']*cfg['scenario_safety_fraction']+safe)
        return np.array(result)
    def objective(x):return float(x[2])
    seeds=[REF,half_policy];records=[];feasible=[]
    for start in seeds:
        initial=np.r_[start[:,0],max(float(max(v)) for v in values)+1e-7]
        solve=minimize(objective,initial,method='SLSQP',bounds=[(0,1),(0,1),(0,None)],
                       constraints={'type':'ineq','fun':evaluations},
                       options={'ftol':3e-10,'maxiter':250})
        violation=float(min(evaluations(solve.x)))
        records.append({'solver_success':bool(solve.success),'iterations':int(solve.nit),
                        'minimum_scenario_constraint':violation,'objective':float(solve.fun)})
        if violation>=-2e-8:feasible.append((float(solve.fun),pi(solve.x)))
    result=min(feasible,key=lambda x:x[0])[1] if feasible else REF.copy()
    return result,{'seconds':time.perf_counter()-started,'scenarios':[list(t) for t in ts],'grid':grid.tolist(),
                   'scenario_safety_fraction':cfg['scenario_safety_fraction'],
                   'solver_records':records,'exact_global_robust_optimization_claimed':False,
                   'scenario_grid_not_a_continuum_guarantee':True}


def build_cell(interval,grid,witnesses,bank,anchor_policies,cfg,angle_step):
    center=np.mean(np.asarray(interval),axis=1);ctx=context(center)
    endpoints=np.stack([model(t) for t in itertools.product(*interval)]);pmin=endpoints.min(0)[:,:,1].ravel();pmax=endpoints.max(0)[:,:,1].ravel()
    state=np.array([0.,0.,1.,1.]);A=np.vstack([state-GAMMA*pmax,-(state-GAMMA*pmin)]);b=np.array([.1,-.1])
    rem=normalization_remainder(COEFF,RAW,REF,RHO,GAMMA,interval,grid,nominal_parameters=center)
    critical=critical_bounds(COEFF,RAW,REF,RHO,GAMMA,interval)
    remainders=np.array(rem['remainder'])
    Z=float(np.sqrt(1/min(rem['q_lower'])-1))+GUARD
    lower,upper,duals,witness_bounds=[],[],[],[]
    for i,r in enumerate(grid):
        witness=witnesses[i]
        wb=bounds(witness['policy'],interval,[r])
        vl=max(0.,float(wb['utility_lower'][0]))
        mu=occupancy(ctx['P'],witness['policy'],RHO,GAMMA)
        g,offset,plane=centered_support_plane(ctx['v'],ctx['D'],ctx['q'],mu,r)
        vu,dual=max_linear(A,b,g);vu+=offset+remainders[i]+GUARD
        cone=max(0.,r*critical['c_upper']-np.sqrt(1-r*r)*critical['s_lower'])*Z+GUARD
        vu=min(vu,cone)
        lower.append(vl);upper.append(max(vu,vl));witness_bounds.append(wb)
        dual.update(plane=plane,plane_offset=offset,normalization_remainder=float(remainders[i]),cone_bound=cone)
        duals.append(dual)
    lower,upper=np.array(lower),np.array(upper)
    scores=[]
    for candidate in bank:
        cb=bounds(candidate['policy'],interval,grid)
        Zcand=np.sqrt(max(0.,cb['chi_upper']))+GUARD
        allowance=.5*angle_step*(Z+Zcand)
        regret_upper=float(max(upper-np.array(cb['utility_lower'])))+allowance
        scores.append({'safety_lower':cb['full_safety_lower'],'regret_upper':regret_upper,
                       'angle_allowance':allowance,'candidate_bounds':cb})
    best=min((i for i,x in enumerate(scores) if x['safety_lower']>=-cfg['eta']),
             key=lambda i:(scores[i]['regret_upper'],i))
    optimum_upper=scores[best]['regret_upper'];high_floor=float(lower[-1]-optimum_upper)
    rows=[np.r_[a,0.] for a in A];rhs=list(b)
    rows.append(np.r_[np.zeros(4),1.]);rhs.append(optimum_upper)
    anchors=[occupancy(ctx['P'],pi,RHO,GAMMA) for pi in anchor_policies]
    for anchor in anchors:
        for i,r in enumerate(grid):
            g,offset,_=centered_support_plane(ctx['v'],ctx['D'],ctx['q'],anchor,r)
            rows.append(np.r_[-g,-1.]);rhs.append(offset+remainders[i]-lower[i])
        g,offset,_=centered_support_plane(ctx['v'],ctx['D'],ctx['q'],anchor,ELL)
        rows.append(np.r_[-g,0.]);rhs.append(cfg['eta']+offset+remainders[0])
        if high_floor>0:
            g,offset,_=centered_support_plane(ctx['v'],ctx['D'],ctx['q'],anchor,HIGH)
            rows.append(np.r_[-g,0.]);rhs.append(offset+remainders[-1]-high_floor)
    optlower,dual=min_epigraph(np.array(rows),np.array(rhs))
    for score in scores:score['excess_upper']=score['regret_upper']-optlower
    return {'interval':list(interval),'nominal_t':center,'nominal_q':ctx['q'].tolist(),
            'outer_A':A.tolist(),'outer_b':b.tolist(),'outer_norm_upper':Z,
            'normalization_remainder':rem,'critical_bounds':critical,
            'V_lower':lower.tolist(),'V_upper':upper.tolist(),
            'V_upper_duals':duals,'V_lower_witness_bounds':witness_bounds,'candidate_cell_scores':scores,
            'safe_witness_index':best,'optimum_upper':optimum_upper,'high_utility_optimum_floor':high_floor,
            'epigraph_A':np.array(rows).tolist(),'epigraph_b':rhs,
            'optimum_lower':optlower,'optimum_lower_certificate':dual,
            'support_anchors':np.array(anchors).tolist(),'exact_critical_cuts_used':False}


def infer(counts,cfg):
    started=time.perf_counter();ci=confidence(counts,cfg);ctx=context(ci['point'])
    angles=np.linspace(np.arcsin(ELL),np.arcsin(HIGH),cfg['correlation_grid_points']);grid=np.sin(angles)
    values,_,mus,_=value_grid(ctx,grid)
    witnesses=[{'policy':policy(mu,2,2),'nominal_occupancy':mu} for mu in mus]
    bank=[{'name':'reference','fraction':None,'policy':REF.copy()}]
    bank.append({'name':'max_ray','fraction':0.,'policy':max_ray(ctx,ELL)})
    for fraction in cfg['candidate_budget_fractions']:
        mu,diag=regret_policy(ctx,grid,values,ELL,cfg['eta']*fraction)
        bank.append({'name':f'budget_{fraction:g}','fraction':fraction,'policy':policy(mu,2,2),'solver':diag})
    half=next(x['policy'] for x in bank if x['name']=='budget_0.5')
    robust,diag=scenario_robust_policy(ci['box'],cfg,half)
    bank.append({'name':'scenario_robust','fraction':None,'policy':robust,'solver':diag})
    anchor_policies=[bank[3]['policy'],bank[5]['policy'],bank[7]['policy'],robust]
    axes=[np.linspace(*axis,cfg['cells_per_axis']+1) for axis in ci['box']]
    partitions=[list(zip(axis[:-1],axis[1:])) for axis in axes]
    cells=[build_cell(tuple((float(lo),float(hi)) for lo,hi in cell),grid,witnesses,bank,anchor_policies,cfg,float(max(np.diff(angles))))
           for cell in itertools.product(*partitions)]
    for i,candidate in enumerate(bank):
        whole=bounds(candidate['policy'],ci['box'],grid)
        partition_safe=min(cell['candidate_cell_scores'][i]['safety_lower'] for cell in cells)
        safe=max(whole['full_safety_lower'],partition_safe)
        gap=max(cell['candidate_cell_scores'][i]['excess_upper'] for cell in cells)
        candidate['certificate']={'safety_lower':safe,'regret_excess_upper':gap,
                                  'safety_certified':bool(safe>=-cfg['eta']),
                                  'joint_certified':bool(safe>=-cfg['eta'] and gap<=cfg['performance_epsilon']),
                                  'whole_confidence_bounds':whole,'partition_safety_lower':partition_safe,
                                  'same_full_eta_safe_optimum':True}
    chosen=min((i for i,x in enumerate(bank) if x['certificate']['safety_certified']),
               key=lambda i:(bank[i]['certificate']['regret_excess_upper'],i))
    methods={'reference':REF.copy(),'nominal_max_ray':bank[1]['policy'],
             'nominal_half':half,'nominal_full':next(x['policy'] for x in bank if x['name']=='budget_1'),
             'scenario_robust':robust,'certified_selection':bank[chosen]['policy']}
    def serial(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
        if isinstance(x,list):return [serial(v) for v in x]
        return x
    return methods,serial({'confidence':ci,'bank':bank,'selected_index':chosen,'cells':cells,'grid':grid,
                          'V_lower_witnesses':witnesses,'estimated_q':ctx['q'],
                          'estimated_sigma':ctx['sigma'],'estimated_critical':ctx['s'],
                          'seconds':time.perf_counter()-started,'q_is_not_fixed':True,
                          'actual_reference_q_not_given_to_learner':True,
                          'nominal_or_scenario_global_optimizer_claimed':False,
                          'float64_not_formal_directed_rounding':True})
