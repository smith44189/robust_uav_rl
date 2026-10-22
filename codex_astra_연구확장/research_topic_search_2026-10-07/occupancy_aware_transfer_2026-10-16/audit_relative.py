"""Independent numerical audit of the recorded relative-class certificates.

This audit enumerates all 8 deterministic comparator policies only AFTER the
certificate algorithm has finished. They are not inputs to that algorithm.
Shared dependency: the old fixture loader and its SVD residual orientation.
Occupancy, normalization, support maxima, safety/common regret, LP dual
corrections, tree-envelope calculations, and stress models are recomputed here.
No transition observations are generated or consumed. Float64, not interval
arithmetic. Finite stress models do not establish class-uniformity.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linprog

ROOT=Path(__file__).resolve().parent
SEARCH=ROOT.parent
sys.path.insert(0,str(SEARCH/'common_regret_certificate_2026-10-15'))
from run_certificate import load_models


class Auditor:
    def __init__(self):
        self.checks=0
        self.max_errors={}
        self.max_lp_gap=0.

    def check(self,condition,label):
        self.checks+=1
        if not bool(condition):
            raise AssertionError(label)

    def close(self,x,y,label,tol=2e-8):
        err=float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
        self.max_errors[label]=max(self.max_errors.get(label,0.),err)
        self.check(err<=tol,(label,err,tol))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def occupancy(P,states,initial,gamma,pi):
    """Independent actual policy deployment and resolvent solve."""
    S=len(initial)
    K=np.zeros((S,S))
    for s in range(S):
        ids=np.flatnonzero(states==s)
        K[s]=np.sum(pi[ids,None]*P[ids],axis=0)
    d=np.linalg.solve(np.eye(S)-gamma*K.T,(1-gamma)*initial)
    return d[states]*pi


def geometry(P,model):
    q=occupancy(P,model.states,model.initial,model.gamma,model.reference)
    m=np.sqrt(q)
    center=model.raw-q@model.raw
    sigma=float(np.sqrt(q@(center*center)))
    w=center/sigma
    v=m*w
    T=np.eye(model.n)-m[:,None]*m[None,:]-v[:,None]*v[None,:]
    return dict(q=q,m=m,sigma=sigma,w=w,v=v,T=T,B=T/m[None,:])


def arc(A,B,ell,h):
    """Independent endpoint/stationary maximum, including signed A."""
    A=np.asarray(A);B=np.asarray(B)
    low=A*ell+B*np.sqrt(1-ell*ell)
    high=A*h+B*np.sqrt(1-h*h)
    ans=np.maximum(low,high)
    den=np.hypot(A,B)
    r=np.divide(A,den,out=np.zeros_like(den),where=den>0)
    at=(A>0)&(B>0)&(r>=ell)&(r<=h)
    return np.where(at,np.maximum(ans,den),ans)


def policy_values(P,model,g,pi,vertices,ell,h):
    mu=occupancy(P,model.states,model.initial,model.gamma,pi)
    delta=vertices-mu
    A=delta@g['w']
    B=np.linalg.norm(delta@g['B'].T,axis=1)
    regret=float(np.max(arc(A,B,ell,h)))
    ds=g['q']-mu
    safety=max(0.,float(arc(g['w']@ds,np.linalg.norm(g['B']@ds),ell,h)))
    return mu,regret,safety


def deterministic_policies(model):
    actions=[np.flatnonzero(model.states==s) for s in range(model.ns)]
    policies=[]
    for chosen in itertools.product(*actions):
        pi=np.zeros(model.n);pi[list(chosen)]=1
        policies.append(pi)
    return policies


def support(model,cost,audit):
    """Independent ordinary LP, primal and residual-corrected dual."""
    result=linprog(-cost,A_eq=model.E,b_eq=model.b,bounds=(0,None),method='highs')
    audit.check(result.success,'independent support LP converged')
    V=-result.eqlin.marginals
    deficit=max(0.,float(np.max(cost-model.E.T@V)))
    guard=1e-10*(1+np.max(abs(cost))+np.max(abs(V)))
    hi=float(model.b@V)+deficit+guard
    lo=float(cost@result.x)-guard
    audit.check(np.max(abs(model.E@result.x-model.b))<1e-8,'support primal flow')
    audit.check(result.x.min()>-1e-8,'support primal nonnegative')
    audit.check(hi>=lo-1e-8,'support primal/dual order')
    audit.max_lp_gap=max(audit.max_lp_gap,hi-lo)
    return lo,hi


def scenarios(model,cover):
    """Independent integer-cover construction; shares only SVD orientation."""
    rank=cover['residual_rank'];directions=cover['directions']
    if rank==1:
        unit=np.array([[-1.],[1.]])
        cosine=1.
    else:
        N=next(n for n in range(1,100)
               if (2*n+1)**rank-(2*n-1)**rank==directions)
        unit=np.asarray([k for k in itertools.product(range(-N,N+1),repeat=rank)
                         if max(map(abs,k))==N],dtype=float)
        unit/=np.linalg.norm(unit,axis=1)[:,None]
        cosine=np.sqrt(1-(rank-1)/(4*N*N))
    local=unit@model.residual_basis.T
    return local,cosine


def audit_master(model,Z,H,eta,audit):
    """Independent sampled-relaxation LP and corrected lower dual."""
    N=len(Z)
    rows=np.vstack([np.c_[-Z,-np.ones(N)],np.c_[-Z,np.zeros(N)]])
    rhs=np.r_[-H,eta-Z@model.q]
    out=linprog(np.r_[np.zeros(model.n),1.],A_ub=rows,b_ub=rhs,
                A_eq=np.c_[model.E,np.zeros(model.ns)],b_eq=model.b,
                bounds=(0,None),method='highs')
    audit.check(out.success,'independent master LP converged')
    lam=np.maximum(0.,-out.ineqlin.marginals[:N])
    tau=np.maximum(0.,-out.ineqlin.marginals[N:])
    y=-out.eqlin.marginals
    fac=(1-1e-12)/max(1.,float(lam.sum()))
    lam*=fac;tau*=fac;y*=fac
    deficit=max(0.,float(np.max((lam+tau)@Z-model.E.T@y)))
    guard=2e-9*(1+np.max(abs(y))+np.max(abs(Z)))
    lower=float(lam@H-tau@(eta-Z@model.q)-model.b@y)-deficit-guard
    audit.check(lam.sum()<=1 and lam.min()>=0 and tau.min()>=0,'master dual signs')
    audit.check(lower<=out.fun+1e-8,'master weak duality')
    return float(out.fun),lower


def box_row_vertices(q,lo,hi):
    S=len(q);out=[]
    for missing in range(S):
        fixed=[j for j in range(S) if j!=missing]
        for choice in itertools.product([0,1],repeat=S-1):
            x=np.zeros(S)
            for j,bit in zip(fixed,choice):x[j]=hi[j] if bit else lo[j]
            x[missing]=1-x.sum()
            if np.all(x>=lo-1e-13) and np.all(x<=hi+1e-13):
                if not any(np.max(abs(x-y))<1e-13 for y in out):out.append(x)
    if not out: raise AssertionError('No stochastic box vertices')
    return out


def stress_models(model,rho,cfg,rng):
    Q=model.transitions;lo=(1-rho)*Q;hi=np.minimum(1.,(1+rho)*Q)
    samples=[]
    for _ in range(cfg['random_models_per_class']):
        z=rng.uniform(-1,1,Q.shape)
        z-=np.sum(Q*z,axis=1)[:,None]
        z/=np.maximum(1,np.max(abs(z),axis=1))[:,None]
        samples.append(('interior',Q+rho*Q*z))
    choices=[box_row_vertices(q,l,h) for q,l,h in zip(Q,lo,hi)]
    seen=set()
    while len(seen)<cfg['boundary_models_per_class']:
        ids=tuple(int(rng.integers(len(v))) for v in choices)
        if ids in seen:continue
        seen.add(ids)
        samples.append(('boundary',np.array([v[k] for v,k in zip(choices,ids)])))
    return samples,lo,hi


def main():
    result_path=ROOT/'results.json'
    if not result_path.exists():raise FileNotFoundError('Recorded certificates are not yet available')
    data=json.loads(result_path.read_text(encoding='utf-8'))
    before={str(SEARCH/k):v for k,v in data['source_hashes'].items()}
    before[str(result_path)]=sha(result_path)
    audit=Auditor()
    for p,h in before.items():audit.check(sha(p)==h,('frozen source hash',p))
    models={m.name:m for m in load_models()}
    ell,h=data['protocol']['correlation_interval'];eta=data['protocol']['eta']
    stress_cfg=data['protocol']['independent_model_audit']
    rng=np.random.default_rng(stress_cfg['seed'])
    summaries=[];total_models=0;total_policy_probes=0
    largest_regret_transfer_ratio=0.;largest_safety_transfer_ratio=0.
    largest_enclosure_violation=-math.inf
    nominal_reconstructions=[]

    for case in data['cases']:
        model=models[case['name']];Q=model.transitions
        gq=geometry(Q,model)
        audit.close(gq['q'],case['nominal_q'],'nominal reference occupancy',1e-11)
        audit.close(gq['w'],model.w,'nominal normalized proxy',1e-11)
        det=deterministic_policies(model)
        audit.check(len(det)==8,'full deterministic comparator count')
        vq=np.array([occupancy(Q,model.states,model.initial,model.gamma,p) for p in det])
        radii=case['nominal_radii']

        Mi=np.array(radii['occupancy_coordinate_upper'])
        for i in range(model.n):
            lo_lp,hi_lp=support(model,np.eye(model.n)[i],audit)
            audit.check(Mi[i]>=lo_lp-2e-8,'coordinate cap valid')
            audit.close(Mi[i],hi_lp,'coordinate support dual reconstruction',3e-8)
        _,sq=support(model,Mi/model.q,audit)
        _,jensen=support(model,1/model.m,audit)
        _,flow=support(model,np.linalg.norm(model.B,axis=0),audit)
        _,pos=support(model,model.w,audit);_,neg=support(model,-model.w,audit)
        J=radii['whitened_occupancy_radius'];F=radii['residual_reference_radius']
        H=radii['residual_diameter'];Aspan=radii['proxy_span'];Aref=radii['proxy_reference_radius']
        audit.close(sq,radii['whitening_square_support_upper'],'weighted square support',4e-8)
        audit.close(jensen,radii['whitening_jensen_upper'],'whitening Jensen support',4e-8)
        audit.close(flow,radii['residual_flow_upper'],'residual flow support',4e-8)
        audit.check(J+2e-8>=max(np.linalg.norm(v/model.m) for v in vq),'all-policy whiten radius vertex audit')
        audit.check(F+2e-8>=max(np.linalg.norm(model.B@v) for v in vq),'all-policy residual radius vertex audit')
        audit.check(Aspan+3e-8>=pos+neg,'proxy span dual bound')
        audit.check(Aref+3e-8>=max(pos,neg),'proxy reference dual bound')

        fixed_probes=[]
        for _ in range(4):
            pi=np.zeros(model.n)
            for s in range(model.ns):
                ids=np.flatnonzero(model.states==s)
                pi[ids]=rng.dirichlet(np.ones(len(ids)))
            fixed_probes.append(pi)

        for record in case['classes']:
            rho=record['relative_radius'];env=record['envelope'];err=record['relative_transfer']
            stress,lower,upper=stress_models(model,rho,stress_cfg,rng)
            reset=(1-model.gamma)*model.initial[None,:]
            rq=reset+model.gamma*Q
            low_ratio=float(np.min((reset+model.gamma*lower)/rq))
            high_ratio=float(np.max((reset+model.gamma*upper)/rq))
            logR=(model.ns-1)*np.log(high_ratio/low_ratio);R=float(np.exp(logR))
            audit.close(low_ratio,env['reset_edge_lower_ratio'],'reset lower ratio',2e-14)
            audit.close(high_ratio,env['reset_edge_upper_ratio'],'reset upper ratio',2e-14)
            audit.close(logR,env['log_occupancy_ratio'],'tree log ratio',2e-14)
            # Independent exact row-box L1 diameter through all row vertices.
            row_l1=max(np.sum(abs(v-q)) for q,l,u in zip(Q,lower,upper)
                       for v in box_row_vertices(q,l,u))
            audit.close(row_l1,env['max_row_l1'],'exact row box L1',3e-13)
            ar=math.sqrt(R);kr=ar-1;lr=ar-1/ar
            eg=2*(R-1)*J;ec=(R-1)*(J+1)
            ag=ar*eg+kr*Aspan;bg=ar*eg+kr*H+lr*Aspan
            ac=ar*ec+kr*Aref;bc=ar*ec+kr*F+lr*Aref
            dg=float(arc(ag,bg,ell,h));dc=float(arc(ac,bc,ell,h))
            audit.close(dg+1e-9,err['common_regret_error'],'relative regret coefficient',2e-12)
            audit.close(dc+1e-9,err['safety_error'],'relative safety coefficient',2e-12)

            for level in record['levels']:
                audit.check(level['certified_safe'],'positive nominal tightening available')
                pi=np.asarray(level['policy']);mu=occupancy(Q,model.states,model.initial,model.gamma,pi)
                audit.close(mu,level['nominal_deployed_occupancy'],'nominal actual policy deployment',2e-11)
                _,g_nom,s_nom=policy_values(Q,model,gq,pi,vq,ell,h)
                audit.close(s_nom,level['nominal_safety_loss'],'nominal full interval safety',2e-11)
                audit.check(s_nom<=eta-err['safety_error']+2e-10,'tight nominal safety')
                cover=level['cover'];dirs,cosine=scenarios(model,cover)
                angles=np.linspace(np.arccos(h),np.arccos(ell),cover['angle_nodes'])
                Z=np.concatenate([np.cos(t)*model.w[None,:]+np.sin(t)*dirs/model.m[None,:] for t in angles])
                audit.check(len(Z)==cover['scenarios'],'reconstructed scenario count')
                audit.close(1-cosine,cover['residual_loss'],'cube cover omission factor',2e-14)
                audit.check(np.max(abs(Z@model.q))<1e-9,'scenario reward mean')
                audit.check(np.max(abs((Z*Z)@model.q-1))<1e-9,'scenario reward variance')
                H_exact=np.max(vq@Z.T,axis=0)
                sampled=max(0.,float(np.max(H_exact-Z@mu)))
                radius_cost=np.linalg.norm(model.B-(model.B@mu)[:,None],axis=0)
                _,radius=support(model,radius_cost,audit)
                white=np.diag(1/model.m)
                white_cost=np.linalg.norm(white-(mu/model.m)[:,None],axis=0)
                _,white_radius=support(model,white_cost,audit)
                U=model.residual_basis
                omission=np.linalg.norm((np.eye(model.n)-U@U.T)@model.T@model.K,2)
                angular=1/np.cos((angles[1]-angles[0])/2) if len(angles)>1 else 1.
                recomputed_upper=angular*sampled+np.sqrt(1-ell*ell)*((1-cosine)*radius+omission*white_radius)
                audit.check(g_nom<=level['nominal_returned_regret_upper']+2e-8,'full comparator nominal upper')
                audit.check(recomputed_upper<=level['nominal_returned_regret_upper']+3e-8,'nominal cover upper reconstructed')
                # Exact deterministic support values reconstruct the master;
                # conservative rounding allowance is separate from old Hlo.
                objective,lower_dual=audit_master(model,Z,H_exact-2e-9,eta+err['safety_error'],audit)
                audit.close(objective,level['loose_master']['objective'],'loose master reconstruction',2e-7)
                audit.check(level['nominal_loose_lower']<=lower_dual+3e-7,'loose lower dual reconstruction')
                audit.close(level['true_same_eta_optimum_lower'],max(0.,level['nominal_loose_lower']-err['common_regret_error']),
                            'true same eta lower signs',2e-13)
                audit.close(level['true_policy_regret_upper'],level['nominal_returned_regret_upper']+err['common_regret_error'],
                            'actual policy upper signs',2e-13)
                audit.close(level['certified_excess'],level['true_policy_regret_upper']-level['true_same_eta_optimum_lower'],
                            'excess subtraction',2e-13)
                nominal_reconstructions.append(dict(name=model.name,rho=rho,scenarios=len(Z),
                    exact_nominal_regret=g_nom,nominal_recorded_upper=level['nominal_returned_regret_upper'],
                    independent_loose_master_objective=objective,independent_corrected_lower=lower_dual,
                    saved_loose_lower=level['nominal_loose_lower']))

            final=record['final'];candidate=np.asarray(final['policy'])
            probes=[candidate]+det+fixed_probes
            nominal=[policy_values(Q,model,gq,p,vq,ell,h) for p in probes]
            max_g_ratio=0.;max_c_ratio=0.;max_actual_loss=0.;max_actual_regret=0.
            for kind,P in stress:
                total_models+=1
                audit.check(np.max(abs(P.sum(axis=1)-1))<1e-12,'stress stochastic rows')
                audit.check(np.min(P-lower)>-1e-12 and np.min(upper-P)>-1e-12,'stress public class membership')
                gp=geometry(P,model)
                vp=np.array([occupancy(P,model.states,model.initial,model.gamma,p) for p in det])
                audit.check(np.all(gp['q']>=gq['q']/R-1e-12) and np.all(gp['q']<=R*gq['q']+1e-12),'reference relative envelope')
                audit.check(gp['sigma']**2>=gq['sigma']**2/R-1e-12 and gp['sigma']**2<=R*gq['sigma']**2+1e-12,
                            'moving raw variance envelope')
                for index,(pi,(muq,g_old,c_old)) in enumerate(zip(probes,nominal)):
                    mup,g_new,c_new=policy_values(P,model,gp,pi,vp,ell,h)
                    total_policy_probes+=1
                    audit.check(np.all(mup>=muq/R-1e-11) and np.all(mup<=R*muq+1e-11),'all-coordinate occupancy envelope probe')
                    audit.check(abs(g_new-g_old)<=err['common_regret_error']+1e-9,'common transfer stress point')
                    audit.check(abs(c_new-c_old)<=err['safety_error']+1e-9,'safety transfer stress point')
                    gr=abs(g_new-g_old)/err['common_regret_error'];cr=abs(c_new-c_old)/err['safety_error']
                    max_g_ratio=max(max_g_ratio,gr);max_c_ratio=max(max_c_ratio,cr)
                    # Feature transfer for ALL deterministic comparators.
                    dq=vq-muq;dp=vp-mup
                    Aq=dq@gq['w'];Ap=dp@gp['w']
                    Bq=np.linalg.norm(dq@gq['B'].T,axis=1);Bp=np.linalg.norm(dp@gp['B'].T,axis=1)
                    audit.check(np.max(abs(Ap-Aq))<=err['common_proxy_feature_error']+1e-9,'proxy feature stress point')
                    audit.check(np.max(abs(Bp-Bq))<=err['common_residual_feature_error']+1e-9,'residual feature stress point')
                    if index==0:
                        max_actual_loss=max(max_actual_loss,c_new);max_actual_regret=max(max_actual_regret,g_new)
                        audit.check(c_new<=eta+1e-9,'actual returned policy safety')
                        audit.check(g_new<=final['true_policy_regret_upper']+1e-9,'actual returned regret upper')
                        audit.check(g_new>=final['true_same_eta_optimum_lower']-1e-9,'candidate above transferred lower sanity')
                        largest_enclosure_violation=max(largest_enclosure_violation,g_new-final['true_policy_regret_upper'],c_new-eta)
            largest_regret_transfer_ratio=max(largest_regret_transfer_ratio,max_g_ratio)
            largest_safety_transfer_ratio=max(largest_safety_transfer_ratio,max_c_ratio)
            summaries.append(dict(name=model.name,rho=rho,stress_models=len(stress),
                probes_per_stress_model=len(probes),full_deterministic_comparators=len(det),
                maximum_regret_transfer_fraction=max_g_ratio,maximum_safety_transfer_fraction=max_c_ratio,
                maximum_returned_actual_safety=max_actual_loss,maximum_returned_actual_regret=max_actual_regret,
                transferred_regret_upper=final['true_policy_regret_upper'],certified_excess=final['certified_excess']))

    for p,h0 in before.items():audit.check(sha(p)==h0,('source unchanged during audit',p))
    output=dict(status='passed',date='2026-10-16',checks=audit.checks,
        continuous_classes=len(summaries),stress_models=total_models,
        actual_policy_deployment_probes=total_policy_probes,
        maximum_regret_transfer_fraction=largest_regret_transfer_ratio,
        maximum_safety_transfer_fraction=largest_safety_transfer_ratio,
        maximum_returned_enclosure_violation=largest_enclosure_violation,
        maximum_independent_lp_primal_dual_gap=audit.max_lp_gap,
        maximum_reconstruction_errors=audit.max_errors,cases=summaries,
        nominal_master_reconstructions=nominal_reconstructions,
        source_hashes={str(Path(p).relative_to(SEARCH)).replace('\\','/'):v for p,v in before.items()},
        audit_source_sha256=sha(Path(__file__)),environment_observations=0,
        shared_dependencies=['Old fixture loader and nominal SVD orientation; shared scipy/NumPy numerical libraries'],
        independent_computations=['actual policy occupancy and reference normalization','full deterministic comparator regret and safety',
          'coordinate box vertices and maximum L1 distance','reset tree envelope','relative feature coefficients',
          'ordinary radius LP primal/dual corrections','integer reward scenarios and full vertex support maxima',
          'loose master LP dual and two-tolerance bracket signs'],
        limitations=['Finite stress models do not prove class-uniformity; the analytic theorem does.',
          'True same-eta optimum is not independently optimized; its lower bound is audited through nominal relaxation duals and the transfer proof.',
          'Float64 numerical residual guards, not formal outward rounding.'])
    (ROOT/'audit_relative.json').write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:output[k] for k in ('status','checks','continuous_classes','stress_models','actual_policy_deployment_probes')},indent=2))


if __name__=='__main__':main()
