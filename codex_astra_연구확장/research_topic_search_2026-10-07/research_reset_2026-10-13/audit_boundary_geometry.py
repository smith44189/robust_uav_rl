"""Independent nonrectangular-MDP and bounded-reward audit."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
checks=0;error_max=0.
def check(a,b,tol=1e-11):
    global checks,error_max
    checks+=1
    error=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    error_max=max(error_max,error)
    assert error<=tol,(a,b,error)
def sha(name):return hashlib.sha256((HERE/name).read_bytes()).hexdigest()

def independent(p):
    gamma=.8;initial=np.array([1.,0.,0.])
    states=[0,1,1,2]
    P=np.array([[0,p,1-p],[0,1,0],[0,1,0],[0,0,1.]])
    E=np.eye(3)[:,states]-gamma*P.T
    q=np.array([1-gamma,gamma*p/2,gamma*p/2,gamma*(1-p)])
    check(E@q,(1-gamma)*initial)
    raw=np.array([0.,-1.,1.,1.]);mean=q@raw;variance=q@(raw-mean)**2
    check(mean,gamma*(1-p));check(variance,gamma-gamma**2*(1-p)**2)
    w=(raw-mean)/np.sqrt(variance);v=np.sqrt(q)*w;A=E*np.sqrt(q)[None,:]
    Q,_=np.linalg.qr(A.T)
    normal=Q@(Q.T@v);tangent=v-normal
    c=np.linalg.norm(tangent);rc=np.linalg.norm(normal)
    check(c*c,p/(1-gamma*(1-p)**2));check(rc,np.sqrt(1-p/(1-gamma*(1-p)**2)))
    return q,w,c,rc,E

def main():
    g=.8;p0=.5;ell=np.sqrt(3/8);h=.9
    q,w,c,rc,E=independent(p0)
    L=np.sqrt(g*p0);B0=L*(h*c-np.sqrt(1-h*h)*rc)
    check(rc,ell);check(B0,L*(h*np.sqrt(5/8)-np.sqrt(1-h*h)*np.sqrt(3/8)))
    step=1e-5
    derivative=(independent(.5+step)[3]-independent(.5-step)[3])/(2*step)
    check(derivative,-5/(16*np.sqrt(3/8)),1e-9)
    rng=np.random.default_rng(90271013)
    minimum_q=1.;maximum_reward=0.;minimum_reward=1.
    populated=0;policycases=0;slackcases=0
    for p in np.linspace(.4,.6,201):
        q,w,c,rc,E=independent(float(p));L=np.sqrt(g*p);minimum_q=min(minimum_q,q.min())
        assert q.min()>=.16-1e-13
        check(q@w,0);check(q@w**2,1)
        a_l=ell*c-np.sqrt(1-ell**2)*rc;a_h=h*c-np.sqrt(1-h**2)*rc
        if p<.5-1e-12:assert a_l<0
        if p>.5+1e-12:assert a_l>0
        for u in [-1.,-.7,-.1,0.,.1,.5,1.]:
            mu=np.array([1-g,g*p*(1-u)/2,g*p*(1+u)/2,g*(1-p)])
            check(E@mu,np.array([1-g,0,0]));assert mu.min()>=-1e-13
            delta=(mu-q)/np.sqrt(q);x=w@(mu-q)
            residue=delta-x*np.sqrt(q)*w
            y=np.linalg.norm(residue)
            check(x,L*c*u);check(y,L*rc*abs(u))
            f=ell*x-np.sqrt(1-ell**2)*y
            if p<.5-1e-12 and u!=0:assert f<0
            if p>=.5-1e-12 and u>=0:assert f>=-1e-12
            policycases+=1
            for r in np.linspace(ell,h,11):
                # An explicit true reward attaining this policy's worst return.
                if y>1e-12:
                    z=r*w-np.sqrt(1-r*r)*residue/(y*np.sqrt(q))
                else:
                    b=rng.normal(size=4);b-=np.sqrt(q)*(np.sqrt(q)@b)
                    b-=np.sqrt(q)*w*((np.sqrt(q)*w)@b);b/=np.linalg.norm(b)
                    z=r*w+np.sqrt(1-r*r)*b/np.sqrt(q)
                check(q@z,0);check(q@z**2,1);check(q@(w*z),r)
                reward=.5+.2*z
                assert reward.min()>=-1e-12 and reward.max()<=1+1e-12
                maximum_reward=max(maximum_reward,reward.max());minimum_reward=min(minimum_reward,reward.min())
                check(q@reward,.5);check(q@(reward-.5)**2,.04)
                expected=r*x-np.sqrt(1-r*r)*y
                check(reward@(mu-q),.2*expected)
                populated+=1
            if u>=0:
                rgrid=np.linspace(ell,h,2001)
                alpha=rgrid*c-np.sqrt(1-rgrid*rgrid)*rc
                regrets=L*np.maximum(alpha,0)-L*alpha*u
                endpoint=max(L*max(a_l,0)-L*a_l*u,L*max(a_h,0)-L*a_h*u)
                check(regrets.max(),endpoint)
                if abs(p-p0)<1e-12:check(endpoint,B0*(1-u))
        if p<p0:
            A=-a_l;B=a_h
            assert A>0 and B>0
            for eta in [0.,1e-6,.0001,.001,.005,.02,.1]:
                ustar=min(B/(A+B),eta/(L*A))
                direct=max(L*A*ustar,L*B*(1-ustar))
                formula=max(L*A*B/(A+B),L*B-(B/A)*eta)
                check(direct,formula)
                assert L*A*ustar<=eta+1e-12
                # Every candidate including endpoints and the crossing is worse.
                candidates=np.r_[np.linspace(0,min(1,eta/(L*A)),501),ustar]
                minimum=np.min(np.maximum(L*A*candidates,L*B*(1-candidates)))
                check(minimum,formula)
                slackcases+=1
    # Whole-class coordinate bound, rather than only rewards numerically sampled.
    whole_class_bound=1/np.sqrt(.16)
    check(whole_class_bound,2.5);check(.5-.2*whole_class_bound,0);check(.5+.2*whole_class_bound,1)
    report={'status':'passed','independent_inference_implementation_imports':False,'date':'2026-10-13','checks':checks,'maximum_numeric_error':error_max,'population_models':201,'policy_geometries_checked':policycases,'explicit_worst_reward_checks':populated,'slack_optimum_checks':slackcases,'actual_environment_queries':0,'q_not_inference_oracle':True,'gamma':.8,'action_counts':[1,2,1],'p_interval':[.4,.6],'minimum_q':minimum_q,'threshold_at_p_half':ell,'threshold_derivative_at_p_half':derivative,'reference_regret_at_boundary_normalized':B0,'reference_regret_at_boundary_bounded':.2*B0,'whole_class_normalized_coordinate_bound':whole_class_bound,'whole_class_bounded_reward_range':[0,1],'sampled_explicit_reward_range':[minimum_reward,maximum_reward],'analytical_audit':['Nonrectangular occupancy flow and projection formulas agree over the whole parameter interval.','The full normalized mean-zero variance-one ambiguity class obeys |Z_i|<=1/sqrt(q_i)<=2.5. Therefore adding [0,1] to .5+.2 Z removes no true rewards; correlations and policy safety are unchanged, and regret scales by .2.','Below p=.5 the exact-safe policy set is only the fixed reference u=0; at p=.5 all u>=0 are safe and optimum u=1 has zero robust-value regret.','Finite adaptive transcript coupling uses shared algorithm randomness and at most n Bernoulli disagreements, bounded by n|p-.5|. This supports the continuity proof for event {tau<=n,U!=0}; the union over n yields the impossibility for delta_s+delta_p<1.','Known exact q would identify p=(q_1+q_2)/gamma and invalidate the statistical impossibility.','Absorbing rows being freely generatively queried do not reveal p; the only informative row is root.','eta-safe optimum is the crossing of two linear regret terms clipped by eta/(L A); the documented formula is correct.'],'limitations':['This is robust-value regret comparing each policy\'s own worst-case true reward, not same-realized-reward regret.','The statistical impossibility is an analytical continuity argument, not an empirical claim inferred from finite simulations.','This family gives a sharp counterexample; it does not assert all boundary-optimal safe RL problems are unlearnable.','The pointwise bound is valid for this uniformly positive-q family; it does not extend unrestricted unbounded reward geometry to arbitrary pointwise bounded ambiguity classes.','The known-model eta-safety value formula does not prove a general learned-policy algorithm or sample-optimal positive result.'],'inputs':{'boundary_learnability_theory.md':sha('boundary_learnability_theory.md')},'audit_source_sha256':sha('audit_boundary_geometry.py')}
    target=HERE/'verification_boundary_geometry.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
