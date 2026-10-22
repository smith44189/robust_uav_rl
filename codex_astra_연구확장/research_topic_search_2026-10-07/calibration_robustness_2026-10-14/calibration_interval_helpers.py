"""Bivariate trig transition and actual stationary-policy enclosures.

coeffs[i,j,s,a,next] multiply theta basis_i and phi basis_j, both bases
(1,cos,sin). Declared scope theta in [-.1,.1], phi in [-.01,.01].
Analytic inequalities are real-arithmetic statements. Explicit float64 guards
are numerical safeguards, not a formal directed-rounding proof.
"""
from __future__ import annotations
import math
import numpy as np

BASE_GUARD=3e-12


def _interval(pair,maximum):
    pair=np.asarray(pair,dtype=float)
    if pair.shape!=(2,) or not np.isfinite(pair).all() or not -maximum-1e-14<=pair[0]<=pair[1]<=maximum+1e-14:
        raise ValueError(f'ordered interval inside [-{maximum},{maximum}] required')
    return tuple(map(float,pair))


def _inputs(coeffs,theta_interval,phi_interval):
    C=np.asarray(coeffs,dtype=float)
    if C.shape!=(3,3,2,2,2) or not np.isfinite(C).all():
        raise ValueError('finite coeffs shape (3,3,2,2,2) required')
    return C,_interval(theta_interval,.1),_interval(phi_interval,.01)


def _basis(t):return np.asarray([1.,math.cos(t),math.sin(t)])


def _trig_range(coeff,interval):
    a,b,c=map(float,coeff);lo,hi=interval;points=[lo,hi]
    if abs(b)+abs(c)>0:
        root=math.atan2(c,b)
        start=math.ceil((lo-root-2e-13)/math.pi);end=math.floor((hi-root+2e-13)/math.pi)
        points += [float(np.clip(root+k*math.pi,lo,hi)) for k in range(start,end+1)]
    values=[a+b*math.cos(t)+c*math.sin(t) for t in points]
    return min(values),max(values)


def _basis_ranges(interval):
    return np.asarray([_trig_range(unit,interval) for unit in np.eye(3)])


def _raw_bivariate_ranges(C,theta,phi):
    """Intersection of product arithmetic and two interpolation bounds."""
    trailing=C.shape[2:]
    lo=np.zeros(trailing);hi=np.zeros(trailing)
    tr,pr=_basis_ranges(theta),_basis_ranges(phi)
    for i in range(3):
        for j in range(3):
            products=[a*b for a in tr[i] for b in pr[j]]
            pl,pu=min(products),max(products)
            lo+=np.minimum(C[i,j]*pl,C[i,j]*pu)
            hi+=np.maximum(C[i,j]*pl,C[i,j]*pu)
    # Linear interpolation in phi with an exact theta range at both endpoints.
    # Its scalar error is at most sup|d_phi_phi f| * width(phi)^2/8.
    max_theta=np.max(abs(tr),axis=1);max_phi=np.max(abs(pr),axis=1)
    phi_curvature=np.sum(max_theta.reshape((3,)+(1,)*len(trailing))*
                         (abs(C[:,1])*max_phi[1]+abs(C[:,2])*max_phi[2]),axis=0)
    phi_error=phi_curvature*(phi[1]-phi[0])**2/8
    phi_l=np.full(trailing,np.inf);phi_u=np.full(trailing,-np.inf)
    for p in phi:
        collapsed=np.tensordot(C,_basis(p),axes=(1,0))
        for index in np.ndindex(trailing):
            lower,upper=_trig_range(collapsed[(slice(None),)+index],theta)
            phi_l[index]=min(phi_l[index],lower);phi_u[index]=max(phi_u[index],upper)
    lo=np.maximum(lo,phi_l-phi_error);hi=np.minimum(hi,phi_u+phi_error)
    # The symmetric bound helps a narrow theta cell and preserves exact phi
    # extrema when theta is fixed.
    theta_curvature=np.sum(max_phi.reshape((3,)+(1,)*len(trailing))*
                           (abs(C[1])*max_theta[1]+abs(C[2])*max_theta[2]),axis=0)
    theta_error=theta_curvature*(theta[1]-theta[0])**2/8
    theta_l=np.full(trailing,np.inf);theta_u=np.full(trailing,-np.inf)
    for t in theta:
        collapsed=np.tensordot(_basis(t),C,axes=(0,0))
        for index in np.ndindex(trailing):
            lower,upper=_trig_range(collapsed[(slice(None),)+index],phi)
            theta_l[index]=min(theta_l[index],lower);theta_u[index]=max(theta_u[index],upper)
    lo=np.maximum(lo,theta_l-theta_error);hi=np.minimum(hi,theta_u+theta_error)
    return lo,hi,phi_error,theta_error


def transition_intervals(coeffs,theta_interval,phi_interval):
    C,theta,phi=_inputs(coeffs,theta_interval,phi_interval)
    lo,hi,pe,te=_raw_bivariate_ranges(C,theta,phi)
    guard=BASE_GUARD+128*np.finfo(float).eps*max(1.,float(abs(C).sum(axis=(0,1)).max()))
    lo=np.nextafter(lo-guard,-np.inf);hi=np.nextafter(hi+guard,np.inf)
    return dict(lower=lo.tolist(),upper=hi.tolist(),rectangle=[list(theta),list(phi)],
                numeric_guard=float(guard),phi_interpolation_remainder=pe.tolist(),
                theta_interpolation_remainder=te.tolist(),
                method='intersection of product intervals and two analytic endpoint/interpolation bounds',
                singleton_phi_preserves_analytic_theta=True,formal_directed_rounding_proof=False)


def _quotient_extrema(C,pi,interval,gamma,rho):
    T=np.einsum('sa,ksa->ks',pi,C[:,:,:,1])
    N=gamma*T[:,0];N[0]+=(1-gamma)*rho[1]
    D=-gamma*(T[:,1]-T[:,0]);D[0]+=1.
    A=N[0]*D[1]-N[1]*D[0];B=N[2]*D[0]-N[0]*D[2];K=N[2]*D[1]-N[1]*D[2]
    points=list(interval)
    polynomial=np.asarray([B+K,2*A,K-B])
    scale=max(1.,float(abs(polynomial).max()))
    while len(polynomial)>1 and abs(polynomial[-1])<1e-15*scale:polynomial=polynomial[:-1]
    if len(polynomial)>1:
        for root in np.polynomial.polynomial.polyroots(polynomial):
            if abs(root.imag)<=1e-10:
                angle=2*math.atan(float(root.real))
                if interval[0]-2e-12<=angle<=interval[1]+2e-12:points.append(float(np.clip(angle,*interval)))
    values=[float((N@_basis(t))/(D@_basis(t))) for t in points]
    return min(values),max(values),points


def _derivative_coefficients(C,axis,order):
    answer=np.zeros_like(C)
    if axis==1:
        answer[:,1]=C[:,2] if order==1 else -C[:,1]
        answer[:,2]=-C[:,1] if order==1 else -C[:,2]
    else:
        answer[1]=C[2] if order==1 else -C[1]
        answer[2]=-C[1] if order==1 else -C[2]
    return answer


def occupancy_interval(coeffs,pi,theta_interval,phi_interval,gamma=.8,rho=(.5,.5)):
    C,theta,phi=_inputs(coeffs,theta_interval,phi_interval)
    pi,rho=np.asarray(pi,dtype=float),np.asarray(rho,dtype=float);gamma=float(gamma)
    if pi.shape!=(2,2) or not np.isfinite(pi).all() or pi.min()<0 or max(abs(pi.sum(1)-1))>2e-12:
        raise ValueError('stochastic pi shape (2,2) required')
    if rho.shape!=(2,) or not np.isfinite(rho).all() or rho.min()<0 or abs(rho.sum()-1)>2e-12 or not 0<gamma<1:
        raise ValueError('stochastic rho and 0<gamma<1 required')
    target=np.zeros((3,3,2,2));target[0,0]=1.
    if np.max(abs(C.sum(-1)-target))>2e-12:raise ValueError('coefficient rows must sum to one identically')
    # T01 and T11 are scalar bivariate trigonometric functions.
    Tcoeff=np.einsum('sa,ijsa->ijs',pi,C[:,:,:,:,1])
    tl,tu,_,_=_raw_bivariate_ranges(Tcoeff,theta,phi)
    rounding=BASE_GUARD+128*np.finfo(float).eps*max(1.,float(abs(Tcoeff).sum(axis=(0,1)).max()))
    tl=np.maximum(0.,tl-rounding);tu=np.minimum(1.,tu+rounding)
    if np.any(tl>tu):raise ValueError('stochastic model promise violated')
    a=(1-gamma)*rho[1]
    quotient=lambda x,y:float((a+gamma*x)/(1-gamma*y+gamma*x))
    # d1 is increasing in BOTH T01 and T11 for stochastic rows.
    low,high=quotient(tl[0],tl[1]),quotient(tu[0],tu[1])
    dmin=max(1-gamma,float(1-gamma*tu[1]+gamma*tl[0]))
    nmax=a+gamma*tu[0]
    curvature={};critical={}
    # Interpolation in each variable further sharpens the rectangular ratio.
    for axis,interval in [(1,phi),(0,theta)]:
        first=_derivative_coefficients(Tcoeff,axis,1)
        second=_derivative_coefficients(Tcoeff,axis,2)
        first_l,first_u,_,_=_raw_bivariate_ranges(first,theta,phi)
        second_l,second_u,_,_=_raw_bivariate_ranges(second,theta,phi)
        fmax=np.maximum(abs(first_l),abs(first_u))+rounding
        smax=np.maximum(abs(second_l),abs(second_u))+rounding
        N1=gamma*fmax[0];D1=gamma*sum(fmax)
        N2=gamma*smax[0];D2=gamma*sum(smax)
        M=N2/dmin+nmax*D2/dmin**2+2*N1*D1/dmin**2+2*nmax*D1**2/dmin**3
        error=float(M*(interval[1]-interval[0])**2/8)
        lows=[];highs=[];points=[]
        for fixed in interval:
            collapsed=np.tensordot(C,_basis(fixed),axes=(1,0)) if axis==1 else np.tensordot(_basis(fixed),C,axes=(0,0))
            active=theta if axis==1 else phi
            ll,uu,roots=_quotient_extrema(collapsed,pi,active,gamma,rho)
            lows.append(ll);highs.append(uu);points.append(roots)
        low=max(low,min(lows)-error);high=min(high,max(highs)+error)
        name='phi' if axis==1 else 'theta';curvature[name]=dict(second_derivative_upper=float(M),interpolation_remainder=error)
        critical[name]=points
    scale=max(1.,float(abs(C).sum(axis=(0,1)).max()))
    guard=BASE_GUARD+256*np.finfo(float).eps*scale/dmin**3
    low=max(0.,float(np.nextafter(low-guard,-np.inf)));high=min(1.,float(np.nextafter(high+guard,np.inf)))
    if low>high:raise ArithmeticError('inconsistent outward occupancy bounds')
    endpoints=[np.r_[(1-d)*pi[0],d*pi[1]].tolist() for d in [low,high]]
    return dict(d1_lower=low,d1_upper=high,occupancy_endpoints=endpoints,numeric_guard=float(guard),
                denominator_lower=dmin,policy_next1_lower=tl.tolist(),policy_next1_upper=tu.tolist(),
                curvature_bounds=curvature,conditional_critical_points=critical,
                rectangle=[list(theta),list(phi)],actual_stationary_policy_occupancy=True,
                singleton_phi_preserves_analytic_theta=True,
                stochastic_transition_family_required=True,formal_directed_rounding_proof=False)
