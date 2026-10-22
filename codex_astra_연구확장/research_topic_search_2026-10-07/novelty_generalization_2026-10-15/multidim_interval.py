"""Continuous two-parameter affine-MDP utility and normalization bounds.

Pcoeffs[k,s,a,next] multiply (1,t0,t1), shape (3,2,2,2). Rational
functions are enclosed by positive-denominator tensor Bernstein coefficients,
not by a grid. Actual policy and reference occupancies both vary. Float64
guards are numerical safeguards, not formal directed-rounding proofs.
"""
from __future__ import annotations
from functools import lru_cache
import itertools
import math
import numpy as np
from scipy.signal import convolve2d

BASE_GUARD=5e-12


def _inputs(Pcoeffs,raw,ref,rho,gamma,parameter_box):
    C=np.asarray(Pcoeffs,dtype=float);raw=np.asarray(raw,dtype=float).reshape(-1)
    ref=np.asarray(ref,dtype=float);rho=np.asarray(rho,dtype=float);gamma=float(gamma)
    box=np.asarray(parameter_box,dtype=float)
    if C.shape!=(3,2,2,2) or raw.shape!=(4,) or ref.shape!=(2,2) or rho.shape!=(2,) or box.shape!=(2,2):
        raise ValueError('require C(3,2,2,2), raw(4), ref(2,2), rho(2), box(2,2)')
    if not all(np.isfinite(a).all() for a in [C,raw,ref,rho,box]) or np.any(box[:,0]>box[:,1]):
        raise ValueError('finite inputs and ordered parameter box required')
    if not 0<gamma<1 or ref.min()<=0 or rho.min()<=0 or max(abs(ref.sum(1)-1))>2e-12 or abs(rho.sum()-1)>2e-12:
        raise ValueError('full-support reference/rho and 0<gamma<1 required')
    target=np.zeros((3,2,2));target[0]=1.
    if np.max(abs(C.sum(-1)-target))>2e-12:raise ValueError('coefficient rows must sum to (1,0,0)')
    corners=list(itertools.product(*box))
    values=np.asarray([C[0]+x*C[1]+y*C[2] for x,y in corners])
    if values.min()<-2e-12 or values.max()>1+2e-12:raise ValueError('stochastic affine family required')
    return C,raw,ref,rho,gamma,box,corners


def _policy(pi):
    pi=np.asarray(pi,dtype=float)
    if pi.shape!=(2,2) or not np.isfinite(pi).all() or pi.min()<0 or max(abs(pi.sum(1)-1))>2e-12:
        raise ValueError('stationary stochastic pi(2,2) required')
    return pi


def _affine(vec):return np.asarray([[vec[0],vec[2]],[vec[1],0.]],dtype=float)
def _eval(p,x,y):return float(np.polynomial.polynomial.polyval2d(x,y,p))
def _add(a,b):
    out=np.zeros((max(a.shape[0],b.shape[0]),max(a.shape[1],b.shape[1])))
    out[:a.shape[0],:a.shape[1]]+=a;out[:b.shape[0],:b.shape[1]]+=b
    return out
def _sub(a,b):return _add(a,-b)
def _mulpoly(a,b):return convolve2d(a,b,mode='full')


def _mass(C,pi,rho,gamma):
    T=np.einsum('sa,ksa->ks',pi,C[:,:,:,1])
    N=gamma*T[:,0];N[0]+=(1-gamma)*rho[1]
    D=-gamma*(T[:,1]-T[:,0]);D[0]+=1.
    return _affine(N),_affine(D)


@lru_cache(maxsize=4096)
def _bern_matrix(n,lo,hi):
    # Substitute t=lo+(hi-lo)u, then power-u to Bernstein coefficients.
    transform=np.zeros((n+1,n+1));bern=np.zeros_like(transform)
    for j in range(n+1):
        for k in range(j,n+1):transform[j,k]=math.comb(k,j)*lo**(k-j)*(hi-lo)**j
    for i in range(n+1):
        for j in range(i+1):bern[i,j]=math.comb(i,j)/math.comb(n,j)
    out=bern@transform;out.setflags(write=False);return out


def _bern_coeffs(p,shape,box):
    padded=np.zeros(shape);padded[:p.shape[0],:p.shape[1]]=p
    G0=_bern_matrix(shape[0]-1,*map(float,box[0]));G1=_bern_matrix(shape[1]-1,*map(float,box[1]))
    return G0@padded@G1.T


def _ratio_bounds(N,D,box):
    shape=(max(N.shape[0],D.shape[0]),max(N.shape[1],D.shape[1]))
    nb,db=_bern_coeffs(N,shape,box),_bern_coeffs(D,shape,box)
    dl=float(db.min())
    if dl<=0:raise ValueError('positive denominator Bernstein coefficients required')
    controls=nb/db
    scale=max(1.,float(abs(nb).max()+abs(db).max()))
    guard=BASE_GUARD+256*np.finfo(float).eps*scale/dl**2
    return float(np.nextafter(controls.min()-guard,-np.inf)),float(np.nextafter(controls.max()+guard,np.inf)),guard


def _mass_range(N,D,box,corners):
    values=[_eval(N,x,y)/_eval(D,x,y) for x,y in corners]
    denominator=min(_eval(D,x,y) for x,y in corners)
    if denominator<=0:raise ValueError('positive discounted denominator required')
    guard=BASE_GUARD+128*np.finfo(float).eps*max(1.,float(abs(N).sum()+abs(D).sum()))/denominator**2
    return max(0.,min(values)-guard),min(1.,max(values)+guard),guard


def _interval_mul(al,au,bl,bu):
    values=np.asarray([al*bl,al*bu,au*bl,au*bu]);return values.min(0),values.max(0)
def _divide(al,au,bl,bu):
    if np.min(bl)<=0:raise ValueError('positive interval divisor required')
    return _interval_mul(np.asarray(al),np.asarray(au),1/np.asarray(bu),1/np.asarray(bl))


def _reference(C,raw,ref,rho,gamma,box,corners):
    N,D=_mass(C,ref,rho,gamma);dl,du,guard=_mass_range(N,D,box,corners)
    endpoints=np.asarray([np.r_[(1-d)*ref[0],d*ref[1]] for d in [dl,du]])
    ql,qu=endpoints.min(0),endpoints.max(0)
    if ql.min()<=0:raise ValueError('positive reference occupancy floor required')
    means=np.sum(ref*raw.reshape(2,2),axis=1);seconds=np.sum(ref*raw.reshape(2,2)**2,axis=1)
    a,b=means[0],means[1]-means[0]
    mv=[a+b*dl,a+b*du];ml,mu=min(mv),max(mv)
    var=np.asarray([seconds[0]-a*a,seconds[1]-seconds[0]-2*a*b,-b*b])
    points=[dl,du]
    if var[2]<0:
        vertex=-var[1]/(2*var[2])
        if dl<=vertex<=du:points.append(vertex)
    vv=np.polynomial.polynomial.polyval(points,var);vg=BASE_GUARD*(1+max(abs(raw))**2)
    vl,vu=float(vv.min()-vg),float(vv.max()+vg)
    if vl<=0:raise ValueError('positive proxy variance interval required')
    sl,su=np.sqrt(vl),np.sqrt(vu);wl,wu=_divide(raw-mu,raw-ml,sl,su)
    Dl,Du=np.sqrt(ql),np.sqrt(qu);vlow,vup=_interval_mul(Dl,Du,wl,wu)
    Bl=np.zeros((4,4));Bu=np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            pl,pu=_interval_mul(vlow[i],vup[i],wl[j],wu[j])
            al,au=(1/Du[i],1/Dl[i]) if i==j else (0.,0.)
            Bl[i,j]=al-pu-Du[i];Bu[i,j]=au-pl-Dl[i]
    return dict(N=N,D=D,d_lower=dl,d_upper=du,q_lower=ql,q_upper=qu,
                sigma_lower=float(sl),sigma_upper=float(su),w_lower=wl,w_upper=wu,
                B_lower=Bl,B_upper=Bu,mean_coefficients=means,numeric_guard=max(guard,vg))


def _correlations(rs):
    rs=np.atleast_1d(np.asarray(rs,dtype=float))
    if not np.isfinite(rs).all() or rs.min()<0 or rs.max()>=1:raise ValueError('correlations in [0,1) required')
    return rs
def _r_min(x,y,lo,hi):
    r=lo if x>=0 or np.hypot(x,y)<1e-15 else float(np.clip(-x/np.hypot(x,y),lo,hi))
    return float(r*x-np.sqrt(max(0.,1-r*r))*y)


def utility_bounds(Pcoeffs,raw,ref,rho,gamma,pi,parameter_box,rs):
    C,raw,ref,rho,gamma,box,corners=_inputs(Pcoeffs,raw,ref,rho,gamma,parameter_box)
    pi=_policy(pi);rs=_correlations(rs);data=_reference(C,raw,ref,rho,gamma,box,corners)
    Np,Dp=_mass(C,pi,rho,gamma);pl,pu,mg=_mass_range(Np,Dp,box,corners)
    mus=np.asarray([np.r_[(1-d)*pi[0],d*pi[1]] for d in [pl,pu]])
    isref=bool(np.array_equal(pi,ref))
    if isref:
        xl=xu=yl=yu=chil=chiu=0.;lower=upper=np.zeros(len(rs));guard=data['numeric_guard']
    else:
        mp=np.sum(pi*raw.reshape(2,2),axis=1);mr=data['mean_coefficients']
        denominator=_mulpoly(Dp,data['D'])
        numerator=(mp[0]-mr[0])*denominator
        numerator=_add(numerator,(mp[1]-mp[0])*_mulpoly(Np,data['D']))
        numerator=_sub(numerator,(mr[1]-mr[0])*_mulpoly(data['N'],Dp))
        nl,nu,ng=_ratio_bounds(numerator,denominator,box)
        xl,xu=_divide(nl,nu,data['sigma_lower'],data['sigma_upper']);xl,xu=float(xl),float(xu)
        Nr,Dr=data['N'],data['D'];P0=_sub(Dp,Np);R0=_sub(Dr,Nr)
        cp=np.sum(pi*pi/ref,axis=1)
        cd=_mulpoly(_mulpoly(Dp,Dp),_mulpoly(Nr,R0))
        cn=_add(cp[0]*_mulpoly(_mulpoly(P0,P0),_mulpoly(Dr,Nr)),
                cp[1]*_mulpoly(_mulpoly(Np,Np),_mulpoly(Dr,R0)))
        cn=_sub(cn,cd)
        chil,chiu,cg=_ratio_bounds(cn,cd,box);chil=max(0.,chil);chiu=max(0.,chiu)
        square_min=0. if xl<=0<=xu else min(xl*xl,xu*xu);square_max=max(xl*xl,xu*xu)
        guard=max(data['numeric_guard'],mg,ng,cg)
        yl=float(np.sqrt(max(0.,chil-square_max-guard)));yu=float(np.sqrt(max(0.,chiu-square_min+guard)))
        lower=rs*xl-np.sqrt(1-rs*rs)*yu-guard;upper=rs*xu-np.sqrt(1-rs*rs)*yl+guard
    fl=_r_min(xl,yu,float(rs.min()),float(rs.max()));fu=_r_min(xu,yl,float(rs.min()),float(rs.max()))
    if not isref:fl-=guard;fu+=guard
    return dict(utility_lower=lower.tolist(),utility_upper=upper.tolist(),full_safety_lower=fl,full_safety_upper=fu,
        full_correlation_interval=[float(rs.min()),float(rs.max())],x_lower=xl,x_upper=xu,y_lower=yl,y_upper=yu,
        chi_lower=chil,chi_upper=chiu,q_lower=data['q_lower'].tolist(),q_upper=data['q_upper'].tolist(),
        sigma_lower=data['sigma_lower'],sigma_upper=data['sigma_upper'],policy_occupancy_endpoints=mus.tolist(),
        parameter_box=box.tolist(),parameter_critical_points=[list(point) for point in corners],
        numeric_guard=float(guard),reference_structurally_exact=isref,
        all_policy_norm_upper=float(np.sqrt(1/data['q_lower'].min()-1)),candidate_norm_upper=float(np.sqrt(chiu)),
        rational_bound_method='positive-denominator tensor Bernstein convex hull',
        actual_policy_and_reference_occupancies_vary=True,formal_directed_rounding_proof=False)


def normalization_remainder(Pcoeffs,raw,ref,rho,gamma,parameter_box,rs,nominal_parameters=None):
    C,raw,ref,rho,gamma,box,corners=_inputs(Pcoeffs,raw,ref,rho,gamma,parameter_box);rs=_correlations(rs)
    nominal=np.mean(box,axis=1) if nominal_parameters is None else np.asarray(nominal_parameters,dtype=float)
    if nominal.shape!=(2,) or np.any(nominal<box[:,0]) or np.any(nominal>box[:,1]):raise ValueError('nominal parameters must lie in box')
    data=_reference(C,raw,ref,rho,gamma,box,corners)
    d=_eval(data['N'],*nominal)/_eval(data['D'],*nominal);q=np.r_[(1-d)*ref[0],d*ref[1]]
    sigma=float(np.sqrt(q@(raw-q@raw)**2));w=(raw-q@raw)/sigma;v=np.sqrt(q)*w
    B=np.diag(1/np.sqrt(q))-np.outer(v,w)-np.outer(np.sqrt(q),np.ones(4))
    dw=float(max(np.max(abs(data['w_lower']-w)),np.max(abs(data['w_upper']-w))))
    dB=np.maximum(abs(data['B_lower']-B),abs(data['B_upper']-B));col=float(np.linalg.norm(dB,axis=0).max())
    guard=data['numeric_guard']+BASE_GUARD;rem=rs*dw+np.sqrt(1-rs*rs)*col+guard
    return dict(remainder=rem.tolist(),nominal_parameters=nominal.tolist(),nominal_q=q.tolist(),nominal_sigma=sigma,
        nominal_w=w.tolist(),nominal_B=B.tolist(),w_difference_max=dw,B_column_difference_norm_upper=col,
        q_lower=data['q_lower'].tolist(),q_upper=data['q_upper'].tolist(),sigma_lower=data['sigma_lower'],sigma_upper=data['sigma_upper'],
        B_lower=data['B_lower'].tolist(),B_upper=data['B_upper'].tolist(),numeric_guard=float(guard),
        uniform_over_all_simplex_occupancies=True,formal_directed_rounding_proof=False)


def critical_bounds(Pcoeffs,raw,ref,rho,gamma,parameter_box):
    C,raw,ref,rho,gamma,box,corners=_inputs(Pcoeffs,raw,ref,rho,gamma,parameter_box)
    data=_reference(C,raw,ref,rho,gamma,box,corners);b1=(1-gamma)*rho[1]
    h=-gamma*C[:,:,:,1].copy();h[0]+=np.asarray([[0.,0.],[1.,1.]])-b1
    raw_state=[];power_state=[]
    for s in range(2):
        first=np.zeros((2,2));second=np.zeros((3,3))
        for a in range(2):
            hp=_affine(h[:,s,a]);first=_add(first,ref[s,a]*raw[2*s+a]*hp)
            second=_add(second,ref[s,a]*_mulpoly(hp,hp))
        raw_state.append(first);power_state.append(second)
    A=_add(_mulpoly(raw_state[0],data['D']),_mulpoly(_sub(raw_state[1],raw_state[0]),data['N']))
    B=_add(_mulpoly(power_state[0],data['D']),_mulpoly(_sub(power_state[1],power_state[0]),data['N']))
    al,au,ag=_ratio_bounds(A,data['D'],box);bl,bu,bg=_ratio_bounds(B,data['D'],box)
    if bl<=0:raise ValueError('positive weighted normal power required')
    aa=0. if al<=0<=au else min(abs(al),abs(au));ab=max(abs(al),abs(au))
    guard=max(data['numeric_guard'],ag,bg)+BASE_GUARD
    sl=max(0.,float(np.nextafter(aa/(data['sigma_upper']*np.sqrt(bu))-guard,-np.inf)))
    su=min(1.,float(np.nextafter(ab/(data['sigma_lower']*np.sqrt(bl))+guard,np.inf)))
    return dict(s_lower=sl,s_upper=su,c_lower=float(np.sqrt(max(0.,1-su*su))),c_upper=float(np.sqrt(max(0.,1-sl*sl))),
        normal_raw_moment_lower=al,normal_raw_moment_upper=au,normal_power_lower=bl,normal_power_upper=bu,
        sigma_lower=data['sigma_lower'],sigma_upper=data['sigma_upper'],q_lower=data['q_lower'].tolist(),q_upper=data['q_upper'].tolist(),
        parameter_box=box.tolist(),numeric_guard=float(guard),actual_reference_normalization=True,
        no_exact_critical_promise=True,rational_bound_method='positive-denominator tensor Bernstein convex hull',formal_directed_rounding_proof=False)
