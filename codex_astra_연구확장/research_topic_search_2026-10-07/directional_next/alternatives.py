"""Small-N paired-Gaussian alternative projection reference.

For each independent task, an observation has a known SPD 2x2 covariance for
(return, directional score). Correlation is retained throughout the QP. This
module neither supplies a stopping rule nor asserts statistical validity for
non-Gaussian observations. It is a numerical reference, not a novel algorithm
or an exact mathematical optimization certificate.

project_subset(means, covariance, weights, subset, target_sign=+1) projects onto
the closed alternative where ``subset`` is a weak bottom-k mean set and its
directional-score sum has opposite/nonpositive target sign. The supplied
weights must be strictly positive but need not sum to one. Per-task KL values
are unweighted; ``distance`` is their weighted sum.

closest_alternative(..., k) enumerates all subsets. Its proof status remains
numerical, and all subset checks must pass before ``numerically_verified`` is
true. A large-N allocation algorithm and a GLR threshold are out of scope.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import json
import math
import time

import numpy as np
from scipy.optimize import LinearConstraint, minimize, nnls


VERIFY_ATOL = 1e-8
VERIFY_RTOL = 1e-8
ACTIVE_ATOL = 1e-8


def _inputs(means, covariance, weights):
    means=np.asarray(means,dtype=float)
    covariance=np.asarray(covariance,dtype=float)
    weights=np.asarray(weights,dtype=float)
    if means.ndim!=2 or means.shape[1]!=2 or len(means)<2:
        raise ValueError('means must be a finite N x 2 array, N >= 2')
    n=len(means)
    if covariance.shape!=(n,2,2) or weights.shape!=(n,):
        raise ValueError('covariance must be N x 2 x 2 and weights length N')
    if not all(np.isfinite(x).all() for x in (means,covariance,weights)):
        raise ValueError('all inputs must be finite')
    if np.any(weights<=0):
        raise ValueError('strictly positive task weights are required')
    if not np.allclose(covariance,np.swapaxes(covariance,1,2),rtol=1e-12,atol=1e-12):
        raise ValueError('each covariance must be symmetric')
    # Remove only tolerated floating-point asymmetry; no PSD jitter is added.
    covariance=(covariance+np.swapaxes(covariance,1,2))/2
    try:
        chol=np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError('each known covariance must be strictly positive definite') from exc
    return means,covariance,weights,chol


def _constraints(n,subset,target_sign):
    if target_sign not in (-1,+1):
        raise ValueError('target_sign must be +1 or -1')
    values=tuple(subset)
    if not 1<=len(values)<n:
        raise ValueError('subset cardinality must lie in [1,N-1]')
    if any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) for i in values):
        raise ValueError('subset must contain integer task indices')
    if len(set(values))!=len(values) or any(i<0 or i>=n for i in values):
        raise ValueError('subset indices must be distinct and within range')
    selected=tuple(sorted(int(i) for i in values))
    excluded=tuple(i for i in range(n) if i not in selected)
    rows=[];labels=[]
    for i in selected:
        for j in excluded:
            row=np.zeros(2*n);row[2*i]=1.;row[2*j]=-1.
            rows.append(row);labels.append(dict(kind='mean_order',selected=i,excluded=j))
    row=np.zeros(2*n)
    for i in selected:row[2*i+1]=float(target_sign)
    rows.append(row);labels.append(dict(kind='opposite_gradient_sum',target_sign=int(target_sign)))
    return np.asarray(rows),selected,labels


def project_subset(means, covariance, weights, subset, target_sign=+1):
    """Convex projection, with primal/dual/KKT diagnostics.

    Constraints use closed inequalities to include rank ties and zero score
    sums. ``optimizer_status`` reports SLSQP's own result separately from our
    residual checks. The objective is whitened exactly for conditioning:
    x_i = means_i + chol(Sigma_i)/sqrt(w_i) * u_i, objective = ||u||^2/2.
    """
    started=time.perf_counter()
    means,covariance,weights,chol=_inputs(means,covariance,weights)
    n=len(means);center=means.ravel()
    C,selected,labels=_constraints(n,subset,target_sign)
    B=np.zeros((2*n,2*n))
    for i in range(n):B[2*i:2*i+2,2*i:2*i+2]=chol[i]/math.sqrt(weights[i])
    D=C@B
    rhs=-C@center
    result=minimize(lambda u: .5*float(u@u),np.zeros(2*n),
                    jac=lambda u:u,method='SLSQP',
                    constraints=[LinearConstraint(D,np.full(len(C),-np.inf),rhs)],
                    options={'ftol':1e-12,'maxiter':2000,'disp':False})
    u=np.asarray(result.x,dtype=float)
    alternative=(center+B@u).reshape(n,2)
    slack=C@alternative.ravel()
    magnitude=1.+float(np.max(np.abs(C@center)))+float(np.max(np.abs(D@u)))
    active=np.abs(slack)<=ACTIVE_ATOL*magnitude
    multipliers=np.zeros(len(C))
    nnls_status='no_active_constraints'
    if active.any():
        try:
            multipliers[active],_=nnls(D[active].T,-u,maxiter=max(1000,30*len(C)))
            nnls_status='completed'
        except RuntimeError as exc:
            nnls_status='failed: '+str(exc)
    displacement=alternative-means
    whitened=np.asarray([np.linalg.solve(chol[i],displacement[i]) for i in range(n)])
    per_task_kl=.5*np.sum(whitened**2,axis=1)
    distance=float(weights@per_task_kl)
    # Any nonnegative lambda gives a dual lower bound (up to floating arithmetic).
    dual_direction=D.T@multipliers
    dual_value=float(multipliers@(C@center)-.5*(dual_direction@dual_direction))
    primal_dual_gap=distance-dual_value
    stationarity_white=float(np.max(np.abs(u+dual_direction)))
    original_gradient=np.asarray([weights[i]*np.linalg.solve(covariance[i],displacement[i]) for i in range(n)]).ravel()
    stationarity_original=float(np.max(np.abs(original_gradient+C.T@multipliers)))
    complementarity=float(np.max(np.abs(multipliers*slack)))
    feasibility=float(max(0.,np.max(slack)))
    dual_feasibility=float(max(0.,-np.min(multipliers)))
    # Fixed, declared absolute/relative tolerances; they are not fitted to outputs.
    limits=dict(feasibility=VERIFY_ATOL+VERIFY_RTOL*magnitude,
                stationarity=VERIFY_ATOL+VERIFY_RTOL*(1.+float(np.max(np.abs(u)))),
                complementarity=VERIFY_ATOL+VERIFY_RTOL*(1.+abs(distance)),
                primal_dual_gap=VERIFY_ATOL+VERIFY_RTOL*(1.+abs(distance)))
    verified=bool(np.isfinite(alternative).all() and np.isfinite(distance) and
                  feasibility<=limits['feasibility'] and
                  stationarity_white<=limits['stationarity'] and
                  complementarity<=limits['complementarity'] and
                  abs(primal_dual_gap)<=limits['primal_dual_gap'] and
                  dual_feasibility<=VERIFY_ATOL and not nnls_status.startswith('failed'))
    return dict(distance=distance,alternative=alternative,per_task_kl=per_task_kl,
                subset=selected,target_sign=int(target_sign),
                feasibility_residual=feasibility,
                kkt_residual=max(feasibility,stationarity_white,complementarity,dual_feasibility),
                stationarity_residual_whitened=stationarity_white,
                stationarity_residual_original=stationarity_original,
                complementarity_residual=complementarity,
                dual_feasibility_residual=dual_feasibility,
                dual_lower_bound=dual_value,primal_dual_gap=primal_dual_gap,
                dual_multipliers=multipliers,constraint_slacks=slack,
                constraint_labels=labels,residual_tolerances=limits,
                numerically_verified=verified,
                proof_status='numerically_verified' if verified else 'numerical_verification_failed',
                optimizer_status=dict(method='SLSQP',success=bool(result.success),
                                      status=int(result.status),message=str(result.message),
                                      iterations=int(result.nit),nnls=nnls_status),
                elapsed_seconds=time.perf_counter()-started,
                scope='Known SPD paired Gaussian covariances; independent tasks; closed alternative. Numerical checks, not an exact mathematical certificate or a stopping rule.')


def closest_alternative(means,covariance,weights,k,target_sign=+1):
    """Enumerate every k-subset; return the best upper bound and all diagnostics.

    The minimum of the individual dual bounds lower-bounds the union minimum.
    No local subset is silently omitted when its numerical verification fails.
    """
    started=time.perf_counter()
    means,covariance,weights,_=_inputs(means,covariance,weights)
    if isinstance(k,(bool,np.bool_)) or not isinstance(k,(int,np.integer)) or not 1<=k<len(means):
        raise ValueError('k must be an integer in [1,N-1]')
    projections=[project_subset(means,covariance,weights,s,target_sign)
                 for s in combinations(range(len(means)),int(k))]
    best=min(projections,key=lambda item:(item['distance'],item['subset']))
    lower=min(item['dual_lower_bound'] for item in projections)
    answer=dict(best)
    all_verified=all(item['numerically_verified'] for item in projections)
    answer.update(n_subsets=len(projections),all_subsets_verified=all_verified,
                  numerically_verified=all_verified,
                  proof_status='all_subsets_numerically_verified' if all_verified else 'one_or_more_subsets_unverified',
                  union_dual_lower_bound=lower,union_primal_dual_gap=best['distance']-lower,
                  subset_results=projections,elapsed_seconds=time.perf_counter()-started)
    return answer


def _jsonable(x):
    if isinstance(x,dict):return {k:_jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [_jsonable(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x


def self_check(output_path=None):
    """Deterministic engineering checks; no sequential inference experiment."""
    started=time.perf_counter();checks=0;max_error=0.;max_kkt=0.;examples=[]
    def check(condition,message):
        nonlocal checks
        checks+=1
        if not condition:raise AssertionError(message)
    def close(a,b,tol=2e-7):
        nonlocal max_error
        error=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        max_error=max(max_error,error);check(error<=tol,f'Expected {b}, got {a}, error {error}')
    def accept(result):
        nonlocal max_kkt
        check(result['numerically_verified'],'Projection failed its declared verification tolerances')
        check(result['optimizer_status']['success'],'Engineering SLSQP failure')
        max_kkt=max(max_kkt,result['kkt_residual'])
    eye=np.repeat(np.eye(2)[None,:,:],2,axis=0)
    cases=[(np.array([[1.,1.],[0.,-2.]]),eye,np.ones(2),(0,),1,.75,np.array([[.5,0.],[.5,-2.]])),
           (np.array([[0.,2.],[1.,-.3]]),eye,np.ones(2),(0,),1,2.,np.array([[0.,0.],[1.,-.3]])),
           (np.array([[0.,-1.],[1.,.3]]),eye,np.ones(2),(0,),1,0.,np.array([[0.,-1.],[1.,.3]])),
           (np.array([[0.,-1.],[1.,.3]]),eye,np.ones(2),(0,),-1,.5,np.array([[0.,0.],[1.,.3]])),
           (np.array([[1.,1.],[0.,-2.]]),np.array([[[1.,0.],[0.,9.]],[[4.,0.],[0.,1.]]]),
            np.array([.25,.75]),(0,),1,17/252,np.array([[4/7,0.],[4/7,-2.]]))]
    for mu,cov,w,ss,sign,value,alternative in cases:
        r=project_subset(mu,cov,w,ss,sign);accept(r);close(r['distance'],value);close(r['alternative'],alternative)
        close(r['distance'],w@r['per_task_kl'],1e-12)
        examples.append(dict(kind='analytic_uncorrelated',distance=r['distance'],expected=value))
    for rho in [-.9,-.3,.3,.9]:
        cov=eye.copy();cov[0]=[[1.,rho],[rho,1.]]
        r=project_subset([[0.,1.],[10.,-.3]],cov,[.5,.5],(0,))
        accept(r);close(r['distance'],.25);close(r['alternative'],[[-rho,0.],[10.,-.3]])
        examples.append(dict(kind='correlated_gradient_only',rho=rho,alternative=r['alternative'],distance=r['distance']))
    rng=np.random.default_rng(202610120173)
    for _ in range(24):
        n=4;k=2;mu=rng.normal(size=(n,2));w=rng.uniform(.1,1.,n);w/=w.sum()
        M=rng.normal(size=(n,2,2));cov=M@np.swapaxes(M,1,2)+.35*np.eye(2)[None,:,:]
        result=closest_alternative(mu,cov,w,k);accept(result)
        check(result['all_subsets_verified'] and result['n_subsets']==math.comb(n,k),'All six subsets checked')
        check(result['union_primal_dual_gap']<2e-7,'Union lower and upper bounds disagree')
        for r in result['subset_results']:
            accept(r)
            check(abs(r['distance']-float(w@r['per_task_kl']))<1e-12,'Weighted per-task KL identity')
        permutation=np.array([2,0,3,1]);permuted=closest_alternative(mu[permutation],cov[permutation],w[permutation],k)
        accept(permuted);close(result['distance'],permuted['distance'])
        # Positive coordinate scales preserve ordering/sign and Gaussian KL.
        scale=np.array([2.3,.4]);scaled_cov=cov*scale[None,:,None]*scale[None,None,:]
        scaled=project_subset(mu*scale,scaled_cov,w,result['subset'])
        accept(scaled);close(scaled['distance'],result['distance']);close(scaled['alternative']/scale,result['alternative'])
        weighted=project_subset(mu,cov,7*w,result['subset'])
        accept(weighted);close(weighted['distance'],7*result['distance']);close(weighted['alternative'],result['alternative'])
        reflected=project_subset(mu*np.array([1.,-1.]),cov*np.array([1.,-1.])[None,:,None]*np.array([1.,-1.])[None,None,:],w,result['subset'],-1)
        accept(reflected);close(reflected['distance'],result['distance'])
    invalid=[(np.zeros((2,2)),np.zeros((2,2,2)),np.ones(2),(0,)),
             (np.zeros((2,2)),eye,np.array([0.,1.]),(0,)),
             (np.zeros((2,2)),eye,np.ones(2),(0,0))]
    for args in invalid:
        try:project_subset(*args)
        except ValueError:check(True,'Invalid input rejected')
        else:check(False,'Invalid input was accepted')
    report=dict(status='passed',checks=checks,max_analytic_or_invariance_error=max_error,
                max_kkt_residual=max_kkt,random_correlated_full_covariance_cases=24,
                examples=examples,elapsed_seconds=time.perf_counter()-started,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                covariance_contract='Strictly positive definite 2x2 per task, independent tasks. No pseudoinverse or added jitter.',
                scope='Engineering projection/invariance checks only. No new allocation, stopping rule, MDP inference guarantee, or novelty claim.')
    if output_path is not None:Path(output_path).write_text(json.dumps(_jsonable(report),indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('alternatives_self_check.json'))
    args=parser.parse_args()
    report=self_check(args.output)
    print(json.dumps({key:report[key] for key in ['status','checks','max_analytic_or_invariance_error','max_kkt_residual','elapsed_seconds']},indent=2))
