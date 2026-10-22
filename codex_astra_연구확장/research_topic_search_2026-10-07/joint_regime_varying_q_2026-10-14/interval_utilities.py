"""Continuous affine-MDP intervals with varying reference normalization.

Public Pcoeffs[k,s,a,next] multiply (1,t), shape (2,2,2,2). All returned
arrays are JSON-safe. Analytic inequalities are real-arithmetic statements;
declared float64 guards do not constitute formal directed-rounding proofs.
"""
from __future__ import annotations
import numpy as np
from numpy.polynomial import polynomial as poly

BASE_GUARD=4e-12


def _inputs(Pcoeffs,raw,ref,rho,gamma,t_interval):
    C=np.asarray(Pcoeffs,dtype=float);raw=np.asarray(raw,dtype=float).reshape(-1)
    ref=np.asarray(ref,dtype=float);rho=np.asarray(rho,dtype=float);gamma=float(gamma)
    interval=np.asarray(t_interval,dtype=float)
    if C.shape!=(2,2,2,2) or raw.shape!=(4,) or ref.shape!=(2,2) or rho.shape!=(2,):
        raise ValueError('require Pcoeffs(2,2,2,2), raw(4), ref(2,2), rho(2)')
    if not all(np.isfinite(x).all() for x in [C,raw,ref,rho,interval]) or interval.shape!=(2,) or interval[0]>interval[1]:
        raise ValueError('finite inputs and ordered parameter interval required')
    if not 0<gamma<1 or ref.min()<=0 or rho.min()<=0 or max(abs(ref.sum(1)-1))>2e-12 or abs(rho.sum()-1)>2e-12:
        raise ValueError('full-support reference/rho and 0<gamma<1 required')
    target=np.zeros((2,2,2));target[0]=1.
    if np.max(abs(C.sum(-1)-target))>2e-12:raise ValueError('affine coefficient rows must sum to (1,0)')
    values=np.asarray([C[0]+t*C[1] for t in interval])
    if values.min()<-2e-12 or values.max()>1+2e-12:raise ValueError('stochastic transition family required')
    return C,raw,ref,rho,gamma,tuple(map(float,interval))


def _policy(pi):
    pi=np.asarray(pi,dtype=float)
    if pi.shape!=(2,2) or not np.isfinite(pi).all() or pi.min()<0 or max(abs(pi.sum(1)-1))>2e-12:
        raise ValueError('stationary stochastic pi(2,2) required')
    return pi


def _mass_coefficients(C,pi,rho,gamma):
    T=np.einsum('sa,ksa->ks',pi,C[:,:,:,1])
    N=gamma*T[:,0];N[0]+=(1-gamma)*rho[1]
    D=-gamma*(T[:,1]-T[:,0]);D[0]+=1.
    return N,D


def _poly_points(coeff,interval):
    coeff=np.asarray(coeff,dtype=float)
    scale=max(1.,float(abs(coeff).max()))
    while len(coeff)>1 and abs(coeff[-1])<=1e-15*scale:coeff=coeff[:-1]
    points=list(interval)
    if len(coeff)>1:
        for root in poly.polyroots(coeff):
            if abs(root.imag)<=1e-9 and interval[0]-2e-12<=root.real<=interval[1]+2e-12:
                points.append(float(np.clip(root.real,*interval)))
    return points


def _poly_range(coeff,interval):
    points=_poly_points(poly.polyder(coeff),interval)
    values=poly.polyval(points,coeff)
    return float(min(values)),float(max(values))


def _rational_range(N,D,interval):
    dl,_=_poly_range(D,interval)
    if dl<=0:raise ValueError('nonpositive denominator')
    derivative=poly.polysub(poly.polymul(poly.polyder(N),D),poly.polymul(N,poly.polyder(D)))
    points=_poly_points(derivative,interval)
    values=poly.polyval(points,N)/poly.polyval(points,D)
    scale=max(1.,float(abs(N).sum()+abs(D).sum()))
    guard=BASE_GUARD+256*np.finfo(float).eps*scale/dl**2
    return float(np.nextafter(min(values)-guard,-np.inf)),float(np.nextafter(max(values)+guard,np.inf)),points,guard


def _mass_range(N,D,interval):
    # Linear-fractional derivative has a constant numerator, hence endpoint
    # extrema suffice. The general rational routine records any degenerate root.
    lo,hi,points,guard=_rational_range(N,D,interval)
    return max(0.,lo),min(1.,hi),points,guard


def _mul(al,au,bl,bu):
    candidates=np.asarray([al*bl,al*bu,au*bl,au*bu])
    return candidates.min(0),candidates.max(0)


def _divide(al,au,bl,bu):
    if np.min(bl)<=0:raise ValueError('positive divisor interval required')
    return _mul(np.asarray(al),np.asarray(au),1/np.asarray(bu),1/np.asarray(bl))


def _reference_data(C,raw,ref,rho,gamma,interval):
    N,D=_mass_coefficients(C,ref,rho,gamma)
    dl,du,points,guard=_mass_range(N,D,interval)
    endpoints=np.asarray([np.r_[(1-d)*ref[0],d*ref[1]] for d in [dl,du]])
    ql,qu=endpoints.min(0),endpoints.max(0)
    if ql.min()<=0:raise ValueError('positive reference occupancy required')
    means=np.sum(ref*raw.reshape(2,2),axis=1)
    seconds=np.sum(ref*(raw.reshape(2,2)**2),axis=1)
    a,b=means[0],means[1]-means[0]
    mean_values=np.asarray([a+b*dl,a+b*du]);ml,mu=float(mean_values.min()),float(mean_values.max())
    variance=np.asarray([seconds[0]-a*a,seconds[1]-seconds[0]-2*a*b,-b*b])
    vl,vu=_poly_range(variance,(dl,du))
    variance_guard=BASE_GUARD*(1+float(max(abs(raw))**2))
    vl-=variance_guard;vu+=variance_guard
    if vl<=0:raise ValueError('positive proxy variance interval required')
    sl,su=float(np.sqrt(vl)),float(np.sqrt(vu))
    wl,wu=_divide(raw-mu,raw-ml,sl,su)
    Dl,Du=np.sqrt(ql),np.sqrt(qu)
    vlow,vup=_mul(Dl,Du,wl,wu)
    B_l=np.zeros((4,4));B_u=np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            product_l,product_u=_mul(vlow[i],vup[i],wl[j],wu[j])
            diag_l,diag_u=(1/Du[i],1/Dl[i]) if i==j else (0.,0.)
            B_l[i,j]=diag_l-product_u-Du[i]
            B_u[i,j]=diag_u-product_l-Dl[i]
    return dict(N=N,D=D,d_lower=dl,d_upper=du,q_lower=ql,q_upper=qu,
                mean_lower=ml,mean_upper=mu,sigma_lower=sl,sigma_upper=su,
                w_lower=wl,w_upper=wu,B_lower=B_l,B_upper=B_u,
                mean_coefficients=means,variance_coefficients=variance,
                parameter_critical_points=points,numeric_guard=max(guard,variance_guard))


def _candidate_chi_polynomials(Np,Dp,Nr,Dr,pi,ref):
    cp=np.sum(pi*pi/ref,axis=1)
    P0=poly.polysub(Dp,Np);R0=poly.polysub(Dr,Nr)
    denominator=poly.polymul(poly.polymul(Dp,Dp),poly.polymul(Nr,R0))
    first=cp[0]*poly.polymul(poly.polymul(P0,P0),poly.polymul(Dr,Nr))
    second=cp[1]*poly.polymul(poly.polymul(Np,Np),poly.polymul(Dr,R0))
    numerator=poly.polysub(poly.polyadd(first,second),denominator)
    return numerator,denominator


def _r_min(x,y,lo,hi):
    r=lo if x>=0 or np.hypot(x,y)<1e-15 else float(np.clip(-x/np.hypot(x,y),lo,hi))
    return float(r*x-np.sqrt(max(0.,1-r*r))*y),r


def utility_bounds(Pcoeffs,raw,ref,rho,gamma,pi,t_interval,rs):
    C,raw,ref,rho,gamma,interval=_inputs(Pcoeffs,raw,ref,rho,gamma,t_interval)
    pi=_policy(pi);rs=np.atleast_1d(np.asarray(rs,dtype=float))
    if not np.isfinite(rs).all() or rs.min()<0 or rs.max()>=1:raise ValueError('correlations in [0,1) required')
    data=_reference_data(C,raw,ref,rho,gamma,interval)
    Np,Dp=_mass_coefficients(C,pi,rho,gamma)
    pl,pu,points,mass_guard=_mass_range(Np,Dp,interval)
    mus=np.asarray([np.r_[(1-d)*pi[0],d*pi[1]] for d in [pl,pu]])
    is_reference=bool(np.array_equal(pi,ref))
    if is_reference:
        xl=xu=yl=yu=chil=chiu=0.;roots=points;guard=data['numeric_guard'];lower=upper=np.zeros(len(rs))
    else:
        meanp=np.sum(pi*raw.reshape(2,2),axis=1)
        meanr=data['mean_coefficients']
        denominator=poly.polymul(Dp,data['D'])
        numerator=(meanp[0]-meanr[0])*denominator
        numerator=poly.polyadd(numerator,(meanp[1]-meanp[0])*poly.polymul(Np,data['D']))
        numerator=poly.polysub(numerator,(meanr[1]-meanr[0])*poly.polymul(data['N'],Dp))
        nl,nu,nroots,nguard=_rational_range(numerator,denominator,interval)
        xl,xu=_divide(nl,nu,data['sigma_lower'],data['sigma_upper']);xl,xu=float(xl),float(xu)
        CN,CD=_candidate_chi_polynomials(Np,Dp,data['N'],data['D'],pi,ref)
        chil,chiu,croots,cguard=_rational_range(CN,CD,interval);chil=max(0.,chil);chiu=max(0.,chiu)
        square_min=0. if xl<=0<=xu else min(xl*xl,xu*xu)
        square_max=max(xl*xl,xu*xu)
        guard=max(data['numeric_guard'],mass_guard,nguard,cguard)
        yl=float(np.sqrt(max(0.,chil-square_max-guard)))
        yu=float(np.sqrt(max(0.,chiu-square_min+guard)))
        lower=rs*xl-np.sqrt(1-rs*rs)*yu-guard
        upper=rs*xu-np.sqrt(1-rs*rs)*yl+guard
        roots=sorted(set(points+nroots+croots))
    safety_lower,r_low=_r_min(xl,yu,float(rs.min()),float(rs.max()))
    safety_upper,r_up=_r_min(xu,yl,float(rs.min()),float(rs.max()))
    if not is_reference:safety_lower-=guard;safety_upper+=guard
    return dict(utility_lower=lower.tolist(),utility_upper=upper.tolist(),
                full_safety_lower=safety_lower,full_safety_upper=safety_upper,
                full_correlation_interval=[float(rs.min()),float(rs.max())],
                x_lower=xl,x_upper=xu,y_lower=yl,y_upper=yu,chi_lower=chil,chi_upper=chiu,
                q_lower=data['q_lower'].tolist(),q_upper=data['q_upper'].tolist(),
                sigma_lower=data['sigma_lower'],sigma_upper=data['sigma_upper'],
                policy_occupancy_endpoints=mus.tolist(),parameter_critical_points=roots,
                numeric_guard=float(guard),reference_structurally_exact=is_reference,
                all_policy_norm_upper=float(np.sqrt(1/data['q_lower'].min()-1)),
                candidate_norm_upper=float(np.sqrt(chiu)),
                actual_policy_and_reference_occupancies_vary=True,
                formal_directed_rounding_proof=False)


def normalization_remainder(Pcoeffs,raw,ref,rho,gamma,t_interval,rs,nominal_t=None):
    C,raw,ref,rho,gamma,interval=_inputs(Pcoeffs,raw,ref,rho,gamma,t_interval)
    rs=np.atleast_1d(np.asarray(rs,dtype=float))
    if not np.isfinite(rs).all() or rs.min()<0 or rs.max()>=1:raise ValueError('correlations in [0,1) required')
    nominal_t=float(sum(interval)/2 if nominal_t is None else nominal_t)
    if not interval[0]<=nominal_t<=interval[1]:raise ValueError('nominal_t must be in interval')
    data=_reference_data(C,raw,ref,rho,gamma,interval)
    N,D=data['N'],data['D'];d=float(poly.polyval(nominal_t,N)/poly.polyval(nominal_t,D))
    q=np.r_[(1-d)*ref[0],d*ref[1]]
    sigma=float(np.sqrt(q@(raw-q@raw)**2));w=(raw-q@raw)/sigma;v=np.sqrt(q)*w
    B=np.diag(1/np.sqrt(q))-np.outer(v,w)-np.outer(np.sqrt(q),np.ones(4))
    dw=float(max(np.max(abs(data['w_lower']-w)),np.max(abs(data['w_upper']-w))))
    dB=np.maximum(abs(data['B_lower']-B),abs(data['B_upper']-B))
    column=float(np.linalg.norm(dB,axis=0).max())
    guard=data['numeric_guard']+BASE_GUARD
    remainder=rs*dw+np.sqrt(1-rs*rs)*column+guard
    return dict(remainder=remainder.tolist(),nominal_t=nominal_t,nominal_q=q.tolist(),nominal_sigma=sigma,
                nominal_w=w.tolist(),nominal_B=B.tolist(),w_difference_max=dw,
                B_column_difference_norm_upper=column,
                q_lower=data['q_lower'].tolist(),q_upper=data['q_upper'].tolist(),
                sigma_lower=data['sigma_lower'],sigma_upper=data['sigma_upper'],
                B_lower=data['B_lower'].tolist(),B_upper=data['B_upper'].tolist(),
                numeric_guard=float(guard),uniform_over_all_simplex_occupancies=True,
                formula='r*max_abs(w-w0)+sqrt(1-r^2)*max_column_norm(B-B0)',
                formal_directed_rounding_proof=False)


def critical_bounds(Pcoeffs,raw,ref,rho,gamma,t_interval):
    """Critical row-normal projection with varying q and sigma.

    E1 q=b1, b1=(1-gamma)rho1. The vector sqrt(q)(E1-b1) is
    orthogonal to sqrt(q), hence s=abs(sum q raw(E1-b1)) /
    (sigma sqrt(sum q(E1-b1)^2)). Both weighted moments are low-degree
    rational functions of the reference's actual state mass.
    """
    C,raw,ref,rho,gamma,interval=_inputs(Pcoeffs,raw,ref,rho,gamma,t_interval)
    data=_reference_data(C,raw,ref,rho,gamma,interval)
    b1=(1-gamma)*rho[1]
    h=np.empty((2,2,2))
    h[0]=np.asarray([[0.,0.],[1.,1.]])-gamma*C[0,:,:,1]-b1
    h[1]=-gamma*C[1,:,:,1]
    weighted_raw=np.einsum('sa,sa,ksa->ks',ref,raw.reshape(2,2),h)
    numerator=poly.polyadd(poly.polymul(weighted_raw[:,0],data['D']),
                          poly.polymul(weighted_raw[:,1]-weighted_raw[:,0],data['N']))
    al,au,apoints,aguard=_rational_range(numerator,data['D'],interval)
    state_power=[]
    for s in range(2):
        coeff=np.zeros(3)
        for a in range(2):
            squared=poly.polymul(h[:,s,a],h[:,s,a])
            coeff[:len(squared)]+=ref[s,a]*squared
        state_power.append(coeff)
    power_numerator=poly.polyadd(poly.polymul(state_power[0],data['D']),
                                poly.polymul(poly.polysub(state_power[1],state_power[0]),data['N']))
    pl,pu,ppoints,pguard=_rational_range(power_numerator,data['D'],interval)
    if pl<=0:raise ValueError('positive weighted normal power interval required')
    abs_lower=0. if al<=0<=au else min(abs(al),abs(au))
    abs_upper=max(abs(al),abs(au))
    slo=abs_lower/(data['sigma_upper']*np.sqrt(pu))
    sup=abs_upper/(data['sigma_lower']*np.sqrt(pl))
    guard=max(data['numeric_guard'],aguard,pguard)+BASE_GUARD
    slo=max(0.,float(np.nextafter(slo-guard,-np.inf)))
    sup=min(1.,float(np.nextafter(sup+guard,np.inf)))
    clo=float(np.sqrt(max(0.,1-sup*sup)))
    cup=float(np.sqrt(max(0.,1-slo*slo)))
    return dict(s_lower=slo,s_upper=sup,c_lower=clo,c_upper=cup,
                normal_raw_moment_lower=al,normal_raw_moment_upper=au,
                normal_power_lower=pl,normal_power_upper=pu,
                sigma_lower=data['sigma_lower'],sigma_upper=data['sigma_upper'],
                q_lower=data['q_lower'].tolist(),q_upper=data['q_upper'].tolist(),
                parameter_critical_points=sorted(set(apoints+ppoints)),
                numeric_guard=float(guard),actual_reference_normalization=True,
                formula='s=abs(sum(q*raw*(E1-b1)))/(sigma*sqrt(sum(q*(E1-b1)^2)))',
                no_exact_critical_promise=True,formal_directed_rounding_proof=False)
