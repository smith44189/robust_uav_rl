"""Full-comparator known-model common-regret bounds using only ordinary LPs.

Exact arithmetic theorem: finite attained reward cover + full LP supports +
loose safety master + exact scalar safety oracle + occupancy radial repair.
Implementation: float64, dual residual corrections, and explicit guards.
No formal directed rounding and no unknown-transition learning certificate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import time
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog


def arc_support(A, B, ell, h):
    if not (0 < ell <= h < 1) or B < 0:
        raise ValueError("Require B>=0, 0<ell<=h<1")
    if B == 0:
        r = h if A >= 0 else ell
    elif A <= 0:
        r = ell
    else:
        r = float(np.clip(A/np.hypot(A,B),ell,h))
    return float(A*r+B*np.sqrt(1-r*r)), float(r)


@dataclass
class KnownModel:
    name: str
    transitions: np.ndarray  # one next-state row per action coordinate
    states: np.ndarray      # source state for each action coordinate
    initial: np.ndarray
    gamma: float
    raw: np.ndarray
    reference: np.ndarray   # conditional action probabilities, flattened
    support_cache: dict = field(default_factory=dict)
    support_lp_calls: int = 0

    def __post_init__(self):
        self.transitions=np.asarray(self.transitions,dtype=float)
        self.states=np.asarray(self.states,dtype=int)
        self.initial=np.asarray(self.initial,dtype=float)
        self.raw=np.asarray(self.raw,dtype=float)
        self.reference=np.asarray(self.reference,dtype=float)
        self.ns=len(self.initial)
        self.n=len(self.states)
        assert 0 < self.gamma < 1
        assert np.max(abs(self.transitions.sum(axis=1)-1))<1e-12
        self.E=np.eye(self.ns)[:,self.states]-self.gamma*self.transitions.T
        self.b=(1-self.gamma)*self.initial
        assert np.max(abs(self.E.T@np.ones(self.ns)-(1-self.gamma)))<1e-12
        assert abs(self.b.sum()-(1-self.gamma))<1e-12
        self.q=self.occupancy(self.reference)
        assert self.q.min()>0
        self.w=(self.raw-self.q@self.raw)/np.sqrt(self.q@((self.raw-self.q@self.raw)**2))
        self.m=np.sqrt(self.q)
        self.v=self.m*self.w
        self.T=np.eye(self.n)-np.outer(self.m,self.m)-np.outer(self.v,self.v)
        self.B=self.T/self.m[None,:]
        self.K=null_space(self.E*self.m[None,:])
        U,s,_=np.linalg.svd(self.T@self.K,full_matrices=False)
        self.residual_basis=U[:,s>1e-10]
        self.rank=self.residual_basis.shape[1]
        self.subspace_residual=float(np.linalg.norm((np.eye(self.n)-self.residual_basis@self.residual_basis.T)@self.T@self.K))
        assert self.subspace_residual<1e-10
        self.critical=float(np.sqrt(max(0,1-np.linalg.norm(self.K.T@self.v)**2)))

    def occupancy(self,pi):
        Ppi=np.zeros((self.ns,self.ns))
        for i in range(self.n):
            Ppi[self.states[i]]+=pi[i]*self.transitions[i]
        d=np.linalg.solve(np.eye(self.ns)-self.gamma*Ppi.T,(1-self.gamma)*self.initial)
        return d[self.states]*pi

    def deploy(self,mu):
        """Rebuild actual occupancy from conditional policy, checking the flow."""
        pi=np.maximum(mu,0).copy()
        for s in range(self.ns):
            at=self.states==s
            if pi[at].sum()>1e-15:
                pi[at]/=pi[at].sum()
            else:
                pi[at]=self.reference[at]
        actual=self.occupancy(pi)
        assert actual.min()>-1e-12
        assert np.max(abs(self.E@actual-self.b))<1e-11
        return actual,pi

    def support(self,Z):
        """Full occupancy support; policy primal and Bellman-residual dual."""
        key=tuple(np.round(Z,13))
        if key in self.support_cache:
            old,lo,hi,diag=self.support_cache[key]
            # Cache rounding is not assumed exact; transfer with unit mass.
            error=float(np.max(abs(Z-old)))
            return lo-error,hi+error,diag
        lp=linprog(-Z,A_eq=self.E,b_eq=self.b,bounds=(0,None),method='highs')
        self.support_lp_calls+=1
        if not lp.success:
            raise RuntimeError(lp.message)
        actual,pi=self.deploy(lp.x)
        V=-lp.eqlin.marginals
        deficit=max(0,float(np.max(Z-self.E.T@V)))
        guard=2e-11*(1+np.max(abs(Z))+np.max(abs(V)))
        Ppi=np.zeros((self.ns,self.ns));rpi=np.zeros(self.ns)
        for i in range(self.n):
            Ppi[self.states[i]]+=pi[i]*self.transitions[i]
            rpi[self.states[i]]+=pi[i]*Z[i]
        Vpi=np.linalg.solve(np.eye(self.ns)-self.gamma*Ppi,rpi)
        bellman_residual=float(np.max(abs(rpi+self.gamma*Ppi@Vpi-Vpi)))
        lo=float(self.b@Vpi)-bellman_residual-guard
        hi=float(self.b@V)+deficit+guard
        assert hi>=lo-1e-10
        diag=dict(primal_dual_gap=hi-lo,dual_residual_correction=deficit,
                  policy_bellman_residual=bellman_residual)
        self.support_cache[key]=(Z.copy(),lo,hi,diag)
        return lo,hi,diag


def sphere_cover(d,N):
    """Constructive global angular cover. Returns local unit rows and cosα."""
    if d==0:
        return np.empty((0,0)),1.
    if d==1:
        return np.array([[-1.],[1.]]),1.
    if 4*N*N<=d-1:
        raise ValueError("Need 4N^2>d-1 for the constructive acute-angle bound")
    count=(2*N+1)**d-(2*N-1)**d
    if count>200000:
        raise ValueError("Direction cover exceeds declared implementation cap")
    rows=np.array([k for k in itertools.product(range(-N,N+1),repeat=d)
                   if max(abs(x) for x in k)==N],dtype=float)
    assert len(rows)==count
    rows/=np.linalg.norm(rows,axis=1)[:,None]
    return rows,float(np.sqrt(1-(d-1)/(4*N*N)))


def make_scenarios(model,ell,h,N,segments):
    local,cover_cos=sphere_cover(model.rank,N)
    if model.rank==0:
        raise ValueError("Rank-zero problem is an ordinary proxy-maximization LP")
    directions=local@model.residual_basis.T
    theta=np.linspace(np.arccos(h),np.arccos(ell),segments+1)
    max_gap=float(np.max(np.diff(theta))) if len(theta)>1 else 0.
    rewards=np.concatenate([np.cos(a)*model.w[None,:]+
                            np.sin(a)*directions/model.m[None,:] for a in theta])
    assert np.max(abs(rewards@model.q))<1e-9
    assert np.max(abs((rewards*rewards)@model.q-1))<1e-9
    moments=(rewards*model.w[None,:])@model.q
    assert moments.min()>=ell-1e-9 and moments.max()<=h+1e-9
    return rewards,dict(residual_rank=model.rank,directions=len(local),
                        angle_nodes=len(theta),scenarios=len(rewards),
                        cover_cos=cover_cos,residual_loss=1-cover_cos,
                        angular_factor=float(1/np.cos(max_gap/2)),
                        maximum_angle_gap=max_gap)


def safety_loss(model,mu,ell,h):
    x=float(model.w@(mu-model.q))
    y=float(np.linalg.norm(model.B@(mu-model.q)))
    loss,r=arc_support(-x,y,ell,h)
    return dict(loss=max(0.,loss),raw_loss=loss,worst_correlation=r,proxy_gain=x,residual_norm=y)


def repair_safety(model,mu,ell,h,eta):
    """Mix occupancies, then reconstruct and evaluate the deployed policy."""
    if eta<=0:
        raise ValueError("Positive eta required by radial convergence theorem")
    actual,_=model.deploy(mu)
    before=safety_loss(model,actual,ell,h)
    margin=1e-10
    scale=min(1.,max(0.,eta-margin)/(before['loss']+margin))
    repaired=model.q+scale*(actual-model.q)
    deployed,pi=model.deploy(repaired)
    after=safety_loss(model,deployed,ell,h)
    assert after['loss']<=eta+1e-12
    return deployed,pi,dict(before=before,after=after,retained_occupancy_fraction=scale,
                            mixture_deployment_error=float(np.max(abs(deployed-repaired))))


def master_lower(model,Z,Hlo,eta):
    J=len(Z)
    A=np.vstack([np.column_stack([-Z,-np.ones(J)]),
                 np.column_stack([-Z,np.zeros(J)])])
    rhs=np.r_[-Hlo,eta-Z@model.q]
    lp=linprog(np.r_[np.zeros(model.n),1.],A_ub=A,b_ub=rhs,
               A_eq=np.column_stack([model.E,np.zeros(model.ns)]),b_eq=model.b,
               bounds=(0,None),method='highs')
    if not lp.success:
        raise RuntimeError(lp.message)
    lam=np.maximum(0.,-lp.ineqlin.marginals[:J])
    tau=np.maximum(0.,-lp.ineqlin.marginals[J:])
    y=-lp.eqlin.marginals.copy()
    scale=(1-2e-12)/max(1.,float(lam.sum()))
    lam*=scale; tau*=scale; y*=scale
    assert lam.sum()<=1
    target=(lam+tau)@Z
    deficit=max(0.,float(np.max(target-model.E.T@y)))
    guard=2e-10*(1+np.max(abs(target))+np.max(abs(y)))
    lower=float(lam@Hlo-tau@(eta-Z@model.q)-model.b@y)-deficit-guard
    return lp.x[:-1],lower,dict(objective=float(lp.fun),dual_lower=lower,
                                dual_residual_correction=deficit,
                                dual_sum_lambda=float(lam.sum()),
                                numerical_guard=guard,
                                primal_flow_residual=float(np.max(abs(model.E@lp.x[:-1]-model.b))))


def certificate_level(model,ell,h,eta,N,segments):
    start=time.perf_counter()
    Z,cover=make_scenarios(model,ell,h,N,segments)
    support=[model.support(z) for z in Z]
    Hlo=np.array([a for a,_,_ in support]); Hhi=np.array([b for _,b,_ in support])
    mu,lower,master=master_lower(model,Z,Hlo,eta)
    mu,pi,repair=repair_safety(model,mu,ell,h,eta)
    sampled_upper=max(0.,float(np.max(Hhi-Z@mu)))
    p=model.B@mu
    radius=max(np.linalg.norm(model.B[:,i]-p) for i in range(model.n))
    omitted=np.sqrt(1-ell*ell)*cover['residual_loss']*radius
    upper=cover['angular_factor']*sampled_upper+omitted+1e-10
    assert upper>=lower-1e-9
    return dict(occupancy=mu.tolist(),policy=pi.tolist(),lower=lower,upper=float(upper),
                certified_gap=float(upper-lower),cover=cover,repair=repair,
                master=master,sampled_regret_upper=sampled_upper,
                residual_radius_upper=float(radius),omitted_direction_addend=float(omitted),
                maximum_support_primal_dual_gap=max(d['primal_dual_gap'] for _,_,d in support),
                support_lp_calls_cumulative=model.support_lp_calls,
                elapsed_seconds=time.perf_counter()-start)


def all_vertices_for_audit(model):
    """Independent audit only. Never called by certificate_level."""
    actions=[np.flatnonzero(model.states==s) for s in range(model.ns)]
    vertices=[]
    for chosen in itertools.product(*actions):
        pi=np.zeros(model.n); pi[list(chosen)]=1.
        vertices.append(model.occupancy(pi))
    return np.array(vertices)


def audit_regret(model,mu,vertices,ell,h):
    best=(-np.inf,None)
    for nu in vertices:
        A=float(model.w@(nu-mu))
        B=float(np.linalg.norm(model.B@(nu-mu)))
        val,r=arc_support(A,B,ell,h)
        if val>best[0]:best=(val,r)
    return dict(regret=float(best[0]),worst_correlation=float(best[1]))
