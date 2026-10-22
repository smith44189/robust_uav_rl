"""Independent deterministic checks of the same-family normal lower bound.

No environment observations or training. The continuum and sampling theorem
are analytic; policy meshes support, rather than replace, that proof.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import mpmath as mp

ROOT=Path(__file__).resolve().parent
CHECKS=0
MAX_ERROR=0.
GAMMA=.8
ELL=1/np.sqrt(2)
HIGH=.9
G=np.array([1.,1.,-1.,-1.])/2
B=np.array([1.,-1.,1.,-1.])/2
K=np.array([1.,-1.,-1.,1.])/2
N=(-17*G+4*B)/np.sqrt(305)
M=(4*G+17*B)/np.sqrt(305)
V=(N+M)/np.sqrt(2)
STATE=np.array([[1.,1.,0.,0.],[0.,0.,1.,1.]])
BASE=np.array([[.8,.6,.4,.2],[.2,.4,.6,.8]])
EBASE=STATE-GAMMA*BASE


def check(ok,label,count=None):
    global CHECKS
    arr=np.asarray(ok)
    CHECKS+=int(arr.size if count is None else count)
    if not bool(np.all(arr)):raise AssertionError(label)


def close(a,b,label,tol=3e-11):
    global MAX_ERROR
    diff=np.abs(np.asarray(a)-np.asarray(b))
    MAX_ERROR=max(MAX_ERROR,float(np.max(diff)))
    check(diff<=tol,label)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def model(phi):
    S=np.eye(4)+(np.cos(phi)-1)*(np.outer(N,N)+np.outer(M,M))+np.sin(phi)*(np.outer(N,M)-np.outer(M,N))
    E=EBASE@S
    P=((STATE-E)/GAMMA).T.reshape(2,2,2)
    u=np.cos(phi)*M-np.sin(phi)*N
    c=(np.cos(phi)-np.sin(phi))/np.sqrt(2)
    s=(np.cos(phi)+np.sin(phi))/np.sqrt(2)
    tau=min(.5/(-u[u<0]))
    ah=HIGH*c-np.sqrt(1-HIGH*HIGH)*s
    return {'phi':phi,'P':P,'E':E,'u':u,'c':c,'s':s,'tau':tau,'ah':ah}


def deployed(ctx,policies):
    """Policies are (probability action1 at state0, state1)."""
    p=ctx['P'][:,:,1]
    a=policies[:,0];b=policies[:,1]
    T0=p[0,0]*(1-a)+p[0,1]*a
    T1=p[1,0]*(1-b)+p[1,1]*b
    d1=(.1+GAMMA*T0)/(1-GAMMA*(T1-T0))
    mu=np.column_stack(((1-d1)*(1-a),(1-d1)*a,d1*(1-b),d1*b))
    z=2*(mu-.25)
    alpha=z@ctx['u'];e=z@K;x=z@V
    y=np.sqrt(np.maximum(0.,np.sum(z*z,axis=1)-x*x))
    low=ELL*x-np.sqrt(1-ELL*ELL)*y
    high=HIGH*x-np.sqrt(1-HIGH*HIGH)*y
    return {'mu':mu,'z':z,'alpha':alpha,'e':e,'x':x,'y':y,'low':low,'high':high}


def ray_policy(ctx,length):
    mu=.25+.5*length*ctx['u']
    rows=mu.reshape(2,2)
    return rows[:,1]/rows.sum(axis=1)


def bernoulli_kl(p,q):
    mp.mp.dps=70
    p=mp.mpf(float(p));q=mp.mpf(float(q))
    return float(p*mp.log(p/q)+(1-p)*mp.log((1-p)/(1-q)))


def main():
    oldfiles=[ROOT/'nearcritical_same_optimum.md',ROOT/'nearcritical_same_optimum_checks.py',ROOT/'nearcritical_same_optimum_checks.json',
              ROOT.parent/'geometry_certification_2026-10-14/geometry_safe_transfer.md',
              ROOT.parent/'orientation_validation_2026-10-14/orientation_minimax_lower_bound_reviewed.md',
              ROOT/'protocol_calibration_learning.json']
    oldfiles=[p for p in oldfiles if p.exists()]
    before={str(p):sha(p) for p in oldfiles}
    close(np.stack([G,B,K])@np.stack([G,B,K]).T,np.eye(3),'orthonormal state-action coordinates')
    close(np.stack([N,M,K])@np.stack([N,M,K]).T,np.eye(3),'orthonormal normal-axis coordinates')
    close(np.sum(EBASE*EBASE,axis=1),66/125,'row derivative Lipschitz constant')
    check(np.sqrt(66/125)<GAMMA,'unit transition parameter Lipschitz bound')
    mesh=np.array([(a,b) for a in np.linspace(0,1,41) for b in np.linspace(0,1,41)])
    pair_summaries=[]
    total_policies=0
    max_alpha_transport_ratio=0.
    max_kl_ratio=0.
    min_success_separation=math.inf
    for eta in [1e-5,1e-4,.001,.003,1/300]:
        for epsilon in [.0001,.001,.005,.01,.02]:
            cap1=.4;cap2=.4+10*epsilon
            phi1=np.arcsin(eta/cap1);phi2=np.arcsin(eta/cap2)
            one=model(phi1);two=model(phi2)
            delta_phi=phi1-phi2
            check(0<phi2<phi1<.01,'hard pair in existing public phi family')
            check(delta_phi<=64*eta*epsilon+1e-16,'inverse sine pair distance')
            extra=[]
            for ctx,cap in [(one,cap1),(two,cap2)]:
                check(np.min(ctx['P'])>=.1 and np.max(ctx['P'])<=.9,'Bernoulli support bounds')
                close(ctx['P'].sum(axis=2),1.,'stochastic transition rows')
                close(ctx['E']@np.full(4,.25),np.full(2,.1),'same known reference flow')
                close(ctx['E']@ctx['u'],0.,'actual safe axis in flow kernel')
                close(ctx['E']@K,0.,'second controllable occupancy direction')
                close(ctx['u']@ctx['u'],1.,'unit projected axis')
                close(V@ctx['u'],ctx['c'],'attainable fraction')
                check(ctx['tau']>=.8,'positive ray length lower')
                check(ctx['ah']>=.3,'high correlation gain lower')
                check(ctx['ah']*(ctx['tau']-cap)>=.06-1e-12,'h deficit dominates eta')
                check(0<ctx['s']-ELL<2*eta,'same-family O(eta) tube inclusion')
                check(ctx['tau']*np.sin(ctx['phi'])>=4*eta/3-1e-12,'hard pair outside b<eta anchor regime')
                extra.extend([ray_policy(ctx,cap),ray_policy(ctx,cap-epsilon/(2*ctx['ah'])),ray_policy(ctx,0.)])
                cap_out=deployed(ctx,np.array([ray_policy(ctx,cap)]))
                close(cap_out['alpha'][0],cap,'actual deployed axis cap')
                close(cap_out['e'][0],0.,'cap has no perpendicular component')
                close(cap_out['low'][0],-eta,'cap exact public eta safety')
                close(cap_out['high'][0],ctx['ah']*cap,'cap high utility')
            policies=np.vstack([mesh,np.asarray(extra)])
            total_policies+=len(policies)
            out1=deployed(one,policies);out2=deployed(two,policies)
            for ctx,out,cap in [(one,out1,cap1),(two,out2,cap2)]:
                close(out['mu']@ctx['E'].T,.1,'actual policy occupancy flow')
                close(out['z'],out['alpha'][:,None]*ctx['u'][None,:]+out['e'][:,None]*K[None,:],'full two-dimensional feasible decomposition')
                close(out['x'],ctx['c']*out['alpha'],'x from actual normalization')
                close(out['y']**2,ctx['s']**2*out['alpha']**2+out['e']**2,'orthogonal norm identity')
                check(out['low']<=-np.sin(ctx['phi'])*out['alpha']+2e-12,'all policies eta safety implies axial cap')
                check(out['high']<=ctx['ah']*out['alpha']+2e-12,'all policies high utility bounded by alpha')
                # Axis-cap Pareto property rules out positive-positive interior maxima.
                A=out['x']-ctx['c']*cap
                coefficient_b=-(out['y']-ctx['s']*cap)
                check(~((A>2e-12)&(coefficient_b>2e-12)),'axis-cap Pareto property across full policy mesh')
                # Check endpoint maximization against an independent fine r grid.
                endpoints=np.maximum(A*ELL+coefficient_b*np.sqrt(1-ELL*ELL),A*HIGH+coefficient_b*np.sqrt(1-HIGH*HIGH))
                for r in np.linspace(ELL,HIGH,19):
                    check(A*r+coefficient_b*np.sqrt(1-r*r)<=endpoints+2e-12,'continuum endpoint lemma numerical support')
            transported=np.abs(out1['alpha']-out2['alpha'])
            check(transported<=18*delta_phi+2e-12,'same policy actual-alpha transport')
            max_alpha_transport_ratio=max(max_alpha_transport_ratio,float(transported.max()/(18*delta_phi)))
            # These are necessary conditions for actual joint success; the proof
            # does not mistake them for sufficient full-regret certification.
            necessary1=(out1['low']>=-eta-2e-12)&(out1['high']>=one['ah']*cap1-epsilon-2e-12)
            necessary2=(out2['low']>=-eta-2e-12)&(out2['high']>=two['ah']*cap2-epsilon-2e-12)
            check(np.any(necessary1) and np.any(necessary2),'both necessary-success sets nonempty')
            check(~(necessary1&necessary2),'no policy can satisfy both success conditions')
            threshold=.4+5*epsilon
            check(out2['alpha'][necessary1]<threshold,'world1 successful outputs below event threshold')
            check(out2['alpha'][necessary2]>threshold,'world2 successful outputs above event threshold')
            gap1=float((threshold-out2['alpha'][necessary1].max())/epsilon)
            gap2=float((out2['alpha'][necessary2].min()-threshold)/epsilon)
            min_success_separation=min(min_success_separation,gap1,gap2)
            max_kl=0.
            for p,q in zip(one['P'][:,:,1].ravel(),two['P'][:,:,1].ravel()):
                check(abs(p-q)<=delta_phi+2e-15,'each Bernoulli mean 1-Lipschitz')
                for left,right in [(p,q),(q,p)]:
                    kl=bernoulli_kl(left,right)
                    check(kl<50000*eta*eta*epsilon*epsilon,'ordered KL bound')
                    max_kl=max(max_kl,kl)
            max_kl_ratio=max(max_kl_ratio,max_kl/(50000*eta*eta*epsilon*epsilon))
            pair_summaries.append({'eta':eta,'epsilon':epsilon,'phi1':float(phi1),'phi2':float(phi2),
                                   'phi_distance':float(delta_phi),'cap1':cap1,'cap2':cap2,
                                   'same_policy_mesh_count':len(policies),'necessary_set_counts':[int(necessary1.sum()),int(necessary2.sum())],
                                   'threshold_separation_in_epsilon_units':[gap1,gap2],
                                   'maximum_ordered_row_kl':max_kl})

    geometry_equality_error=MAX_ERROR
    # Reward affine mapping preserves the uncertainty class and changes constants.
    scale=.2
    close(50000/scale**4,31250000.,'bounded reward lower-bound constant',tol=1e-7)
    close((1/300)*scale,1/1500,'bounded eta range')
    close(.02*scale,.004,'bounded epsilon range')
    check(.5-scale*2>=0 and .5+scale*2<=1,'whole normalized q=.25 reward class bounded')
    inclusion_small=.4*np.sin(.006);inclusion_full=.4*np.sin(.01)
    check(.003>inclusion_small,'frozen phi=.006 protocol does not contain this eta=.003 hard pair')
    check(1/300<inclusion_full,'theorem range stays inside public phi=.01 family')
    for delta in [.0001,.001,.01,.05,.1,.25]:
        kl=bernoulli_kl(1-delta,delta)
        check(kl>=.25*np.log(1/delta),'log-confidence form with delta<=1/4')
    for path,digest in before.items():check(sha(Path(path))==digest,'prior frozen file unchanged')
    result={'status':'passed','checks':CHECKS,'max_equality_error':MAX_ERROR,
            'max_geometry_equality_error':geometry_equality_error,
            'largest_absolute_error_explanation':'Float64 conversion of 50000/(.2)^4 to 31250000 differs by 7.45e-9 (relative 2.39e-16); its separately declared tolerance is 1e-7.',
            'engineering_note':'An initial checker run stopped before calculations because a local coefficient B shadowed the fixed basis B. Renamed the local variable; no theorem, tolerances, environment data or frozen source changed.',
            'source_sha256':sha(Path(__file__)),'proof_sha256':sha(ROOT/'normal_hard_pair_same_family.md'),
            'environment_observations_generated':0,'policy_training_runs':0,
            'hard_pairs':len(pair_summaries),'deployed_stationary_policies_across_pairs':total_policies,
            'max_alpha_transport_bound_ratio':max_alpha_transport_ratio,'max_kl_bound_ratio':max_kl_ratio,
            'min_observed_necessary_set_separation_epsilon_units':min_success_separation,
            'theorem':{'eta_normalized_max':1/300,'epsilon_normalized_max':.02,'phi_public_max':.01,
                       'delta_exact_kl':'0<delta<1/2','delta_log_form':'0<delta<=1/4','kl_denominator_constant':50000,
                       'eta_bounded_max':1/1500,'epsilon_bounded_max':.004,'bounded_scale':.2,'bounded_kl_constant':31250000},
            'protocol_inclusion':{'general_condition':'eta <= .4 sin(Phi)',
                                  'eta_limit_phi006':float(inclusion_small),'eta_limit_phi01':float(inclusion_full),
                                  'frozen_eta003_phi006_included':False},
            'pair_summaries':pair_summaries,'prior_source_hashes':before,'prior_files_unchanged':True,
            'scope':['All-stationary-output and adaptive-sampling claims rest on the analytic proof, not the finite policy mesh.',
                     'Necessary success conditions are not mislabeled sufficient regret certificates.',
                     'The same public correlation interval, q, raw proxy, dimensions and full eta-safe benchmark are used as in the orientation family.',
                     'Hard pair belongs to the public phi<=.01 family, but not automatically to the frozen phi<=.006 experiment at eta=.003.',
                     'No new exponent, universal instance-wise hardness, or unrestricted deployment-policy-class claim.']}
    (ROOT/'normal_hard_pair_same_family_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','checks':CHECKS,'max_error':MAX_ERROR,'hard_pairs':len(pair_summaries),'new_observations':0}))


if __name__=='__main__':main()
