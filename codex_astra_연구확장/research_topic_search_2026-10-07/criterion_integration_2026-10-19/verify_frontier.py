"""Check the analytic frontier against actual rewards and full occupancy LPs."""
from pathlib import Path
import json
import math
import hashlib
import numpy as np
import mpmath as mp
import sympy as sp
from scipy.optimize import linprog, minimize_scalar

HERE = Path(__file__).resolve().parent
mp.mp.dps = 80
checks = 0
lp_count = 0
max_lp_error = 0.0

def check(condition, message):
    global checks
    checks += 1
    if not bool(condition):
        raise AssertionError(message)

def close(x, y, tol=1e-55):
    check(abs(x-y) <= mp.mpf(str(tol))*max(1,abs(x),abs(y)), f'{x} != {y}')

def raw_setup(a):
    q=np.array([.25,.25,.5]); d=np.sqrt(q)
    k=np.array([1.,-1.,0.])/np.sqrt(2)
    u=np.array([.5,.5,-1/np.sqrt(2)])
    v=(3*k+4*u)/5; e=(4*k-3*u)/5; w=v/d
    lo=float((4*mp.sqrt(1-a*a)-3*a)/5)
    hi=float((4*mp.sqrt(1-a*a)+3*a)/5)
    # Critical point for the minus-slope sign, plus reward endpoints.
    rvalues=[lo,.8,hi]
    rewards=np.array([(r*v+sgn*np.sqrt(1-r*r)*e)/d for r in rvalues for sgn in [-1,1]])
    for r in rvalues:
        for sgn in [-1,1]:
            z=(r*v+sgn*np.sqrt(1-r*r)*e)/d
            check(abs(q@z)<2e-14,'reward mean')
            check(abs(q@(z*z)-1)<2e-14,'reward variance')
            check(abs(q@(z*w)-r)<2e-14,'reward correlation')
    return q,rewards,rvalues

def solve(c,A=None,b=None):
    global lp_count
    E=np.array([[1,1,0],[0,0,1]])
    result=linprog(c,A_ub=A,b_ub=b,A_eq=np.pad(E,((0,0),(0,len(c)-3))),
                   b_eq=[.5,.5],bounds=[(0,None)]*len(c),method='highs',
                   options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    lp_count+=1
    check(result.success,result.message)
    return result

# Exact identities in algebraic symbols, including the approximation breakpoint.
p,a,k=sp.symbols('P a k',positive=True)
tg=(p-a)/(p+a); opt=sp.sqrt(2)*p*a/(p+a)
check(sp.simplify((p*(1-k/2)/sp.sqrt(2))/opt-(2-k)*(p+a)/(4*a))==0,'ratio identity')
check(sp.simplify(p*(1-tg)/sp.sqrt(2)-opt)==0,'branch junction')
check(sp.simplify(2*tg-1-(p-3*a)/(p+a))==0,'breakpoint additive error')
check(sp.simplify((sp.sqrt(2)*a)/opt-(1+a/p))==0,'proxy policy ratio')

rows=[]
for astr in ['.01','.005','.001','.0001','.00001','.000001']:
    aa=mp.mpf(astr); pp=(24*mp.sqrt(1-aa*aa)+7*aa)/25
    lo=(4*mp.sqrt(1-aa*aa)-3*aa)/5
    hi=(4*mp.sqrt(1-aa*aa)+3*aa)/5
    tgg=(pp-aa)/(pp+aa); gg=mp.sqrt(2)*pp*aa/(pp+aa)
    rr=aa/(2*mp.sqrt(2)); kc=2*tgg
    check(mp.mpf('.6')<lo<mp.mpf('.8')<hi<1,'interval ordering')
    check(pp>3*aa,'P > 3a')
    close((3*lo-4*mp.sqrt(1-lo*lo))/5,-aa)
    close((3*hi-4*mp.sqrt(1-hi*hi))/5,aa)
    close((3*lo+4*mp.sqrt(1-lo*lo))/5,pp)
    q,Z,rvals=raw_setup(aa)
    returns=np.array([(1 if z[0]>z[1] else -1)*(z[0]-z[1])/4 for z in Z])
    # Solve ordinary MDP support LPs, not a preselected candidate menu.
    supports=np.array([-solve(-z).fun for z in Z])
    vertices=np.array([[.5,0,.5],[0,.5,.5]])
    check(np.max(np.abs(supports-np.max(vertices@Z.T,axis=0)))<2e-13,'full support LP')
    # Exact R constraints from the full moment formulas at lo and hi.
    sm_lo=-float(aa)/math.sqrt(2); sm_hi=float(aa)/math.sqrt(2)
    # R(mu) = max(-sm_lo*t, sm_hi*(1-t)) for t>=0. Approx k<2 forces t>0.
    kvals=[1.,1.1,1.5,1.9,float(kc),1.99,2.,3.]
    frontier=[]
    for kk in kvals:
        tstar=min(mp.mpf(str(kk))/2,tgg)
        pred=max(pp*(1-tstar),aa*(1+tstar))/mp.sqrt(2)
        # Variables are all three occupancies plus objective epigraph.
        A=np.column_stack([-Z,-np.ones(len(Z))]); b=-supports
        # Safety is imposed for every extreme reward; full continuum equivalence
        # follows separately from monotonic scalar slope extrema in the proof.
        A=np.vstack([A,np.column_stack([-Z,np.zeros(len(Z))])]); b=np.r_[b,.01-Z@q]
        # Negative t is dominated for this problem; restrict losslessly to t>=0.
        # On that full interval, the next inequalities exactly enforce R's sublevel.
        rad=float(kk*rr)
        A=np.vstack([A,[-1,1,0,0],[2*(-sm_lo),-2*(-sm_lo),0,0],[-2*sm_hi,2*sm_hi,0,0]])
        b=np.r_[b,0,rad,rad-sm_hi]
        res=solve([0.,0.,0.,1.],A,b)
        err=abs(res.fun-float(pred))
        max_lp_error=max(max_lp_error,err)
        check(err<3e-9,f'full occupancy frontier LP a={aa} k={kk}: {res.fun} vs {float(pred)}')
        achieved_t=2*(res.x[0]-res.x[1])
        check(abs(achieved_t-float(tstar))<3e-7,'frontier policy')
        check(float(aa)*abs(achieved_t)/math.sqrt(2)<.01,'positive-tolerance safety')
        frontier.append({'k':kk,'t':float(tstar),'G':float(pred),'ratio':float(pred/gg),
                         'lp_value':res.fun,'lp_error':err})
    # Numerical continuum values from raw scalar returns at 301 policies.
    # This validates formulas; calculus monotonicity, not a grid, proves extrema.
    for tt in np.linspace(-1,1,301):
        def rv(r):
            sminus=(3*r-4*np.sqrt(1-r*r))/(5*np.sqrt(2))
            splus=(3*r+4*np.sqrt(1-r*r))/(5*np.sqrt(2))
            F=tt*(sminus if tt>=0 else splus)
            return max(0,sminus)-F
        numeric=max(rv(float(lo)),rv(float(hi)),
                    -minimize_scalar(lambda r:-rv(r),bounds=(float(lo),float(hi)),method='bounded').fun)
        if tt>=0:
            check(abs(numeric-float(aa)*max(tt,1-tt)/np.sqrt(2))<3e-12,'R continuum check')
        else:
            check(numeric>float(aa)/np.sqrt(2)-3e-12,'negative policy exclusion')
        fullg=float(np.max(supports-Z@np.array([.25+tt/4,.25-tt/4,.5])))
        if tt>=0:
            check(abs(fullg-float(max(pp*(1-tt),aa*(1+tt))/mp.sqrt(2)))<3e-12,'G formula')
    rows.append({'a':float(aa),'low':float(lo),'high':float(hi),'R_opt':float(rr),'G_opt':float(gg),
                 'critical_k':float(kc),'proxy_ratio':float(1+aa/pp),
                 'additive_error_threshold':float(rr*(kc-1)), 'frontier':frontier})

result={'status':'passed','date':'2026-10-19','checks':checks,'full_occupancy_lp_solves':lp_count,
        'maximum_lp_error':max_lp_error,'rows':rows,'new_environment_observations':0,
        'review_scope':'same-agent analytic derivation and independently coded numerical checks; no independent reviewer',
        'proof_sha256':hashlib.sha256((HERE/'approximation_frontier.md').read_bytes()).hexdigest()}
(HERE/'frontier_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
