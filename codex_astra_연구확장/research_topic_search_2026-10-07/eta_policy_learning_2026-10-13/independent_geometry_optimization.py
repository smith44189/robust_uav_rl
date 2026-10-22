"""Independent arithmetic audit of exact interval eta-safe optimization."""
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
checks=0;max_error=0.
def close(a,b,tol=2e-11):
    global checks,max_error
    checks+=1
    error=float(np.max(abs(np.asarray(a)-np.asarray(b))))
    max_error=max(max_error,error)
    assert error<=tol,(error,a,b)
def sha(name):return hashlib.sha256((HERE/name).read_bytes()).hexdigest()

gamma=.8;ell=np.sqrt(3/8);high=.9
def f(p,r):
    p=np.asarray(p);D=1-gamma*(1-p)**2
    x=np.sqrt(gamma)*p/np.sqrt(D);y=np.sqrt(gamma*p-x*x)
    return r*x-np.sqrt(1-r*r)*y
def H(p,u):
    low=f(p,ell);hi=f(p,high)
    return np.maximum(np.maximum(low,0)-np.asarray(u)*low,hi*(1-np.asarray(u)))

def main():
    mx2=Fraction(422500,1295029);Mx2=Fraction(722500,704969)
    numerator=Fraction(5684,39605);ymin2=Fraction(312,3125)
    My2=numerator**2/(4*ymin2)
    assert Mx2+My2<Fraction(26,25)**2
    assert Fraction(3,8)*mx2>Fraction(5,8)*My2
    slope_lower=np.sqrt(3/8)*np.sqrt(float(mx2))-np.sqrt(5/8)*np.sqrt(float(My2))
    assert slope_lower>.17
    close(f(.5,ell),0)
    assert f(.4,high)>0
    for p in np.linspace(.4,.6,201):
        # Independent true-MDP flow and whitening, without imported functions.
        states=[0,1,1,2];P=np.array([[0,p,1-p],[0,1,0],[0,1,0],[0,0,1.]])
        E=np.eye(3)[:,states]-gamma*P.T
        q=np.array([1-gamma,gamma*p/2,gamma*p/2,gamma*(1-p)])
        close(E@q,[1-gamma,0,0])
        raw=np.array([0.,-1.,1.,1.]);w=(raw-q@raw)/np.sqrt(q@(raw-q@raw)**2)
        for u in [0,.2,.5,1.]:
            mu=q+np.array([0,-gamma*p*u/2,gamma*p*u/2,0])
            x=w@(mu-q);z=(mu-q)/np.sqrt(q)-x*np.sqrt(q)*w;y=np.linalg.norm(z)
            for r in [ell,.7,high]:close(r*x-np.sqrt(1-r*r)*y,u*f(p,r))
    rng=np.random.default_rng(90271301)
    intervals=[(.4,.6),(.4,.5),(.5,.6),(.5,.5),(.4,.4),(.6,.6)]
    intervals.extend(tuple(sorted(rng.uniform(.4,.6,2))) for _ in range(400))
    comparisons=0;optimization_checks=0;max_closed_gap=0.
    for a,b in intervals:
        grid=np.linspace(a,b,1001)
        d=max(0,-float(f(a,ell)));B=float(f(b,high))
        for u in np.r_[np.linspace(0,1,21),rng.uniform(0,1,8)]:
            close(np.min(u*f(grid,ell)),u*f(a,ell))
            close(np.max(H(grid,u)),max(d*u,B*(1-u)))
            comparisons+=1
        for eta in [1e-6,.0001,.001,.01,.04,.1,.5]:
            optimal=1. if d==0 else min(B/(B+d),eta/d)
            close(np.max(H(grid,optimal)),max(d*optimal,B*(1-optimal)))
            assert np.min(optimal*f(grid,ell))>=-eta-1e-12
            cap=1 if d==0 else min(1,eta/d)
            candidates=np.r_[np.linspace(0,cap,1001),optimal]
            value=np.min(np.maximum(d*candidates,B*(1-candidates)))
            expected=max(d*optimal,B*(1-optimal))
            gap=abs(value-expected);max_closed_gap=max(max_closed_gap,gap)
            close(value,expected);optimization_checks+=1
    report={'status':'passed','checks':checks,'maximum_numeric_error':max_error,'population_models':201,'intervals':len(intervals),'robust_safety_and_regret_comparisons':comparisons,'closed_form_optimum_checks':optimization_checks,'maximum_closed_form_optimum_gap':max_closed_gap,'environment_samples':0,'learner_source_imports':False,'rational_certificate':{'normalized_L':'26/25','bounded_L':'26/125','x_prime_upper_squared':str(Mx2),'y_prime_abs_upper_squared':str(My2),'derivative_vector_norm_bound':float(np.sqrt(float(Mx2+My2))),'monotone_derivative_lower':float(slope_lower),'all_L_inequalities_checked_with_exact_fractions':True},'algorithm':{'interval_safety':'d=max(0,-F_low(p_lower,1)), d*u<=eta','interval_regret':'max(d*u,F_high(p_upper,1)*(1-u))','optimal_policy':'u=1 if d=0 else min(B/(B+d),eta/d)'},'scientific_scope':['Known fixed 3-state family only, one unknown Bernoulli root probability.','q is computed for candidate p; true q is not a learner oracle.','Arithmetic p and u grids are not environmental samples.','CI-safe point objective is a required strong baseline.','Active safety cap can make CI-safe point and interval minimax policies identical.','[0,1] reward geometry scales functions and Lipschitz constants by .2; eta must use the same units.'],'sources':{'independent_geometry_optimization.md':sha('independent_geometry_optimization.md'),'independent_geometry_optimization.py':sha('independent_geometry_optimization.py')}}
    target=HERE/'independent_geometry_optimization.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
