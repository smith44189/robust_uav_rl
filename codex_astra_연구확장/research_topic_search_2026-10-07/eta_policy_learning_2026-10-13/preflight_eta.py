"""Independent dense-model LP check of the closed form before sampling."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.optimize import linprog
from eta_core import coefficients, choose, optimum, regret

HERE=Path(__file__).resolve().parent


def main():
    rng=np.random.default_rng(27412999);checks=0;maximum_gap=0.
    for _ in range(256):
        lo,hi=np.sort(rng.uniform(.4,.6,2));ps=np.linspace(lo,hi,257)
        a,b=coefficients(ps)
        for eta in [.0005,.001,.0025]:
            # Dense uncertainty constraints form an independent linear program.
            A=[];rhs=[]
            for aa,bb in zip(a,b):
                A.extend([[-aa,0.],[-aa,-1.],[-bb,-1.]])
                rhs.extend([eta,-max(aa,0.),-bb])
            lp=linprog([0.,1.],A_ub=A,b_ub=rhs,bounds=[(0,1),(0,None)],method='highs')
            assert lp.success
            d=max(0.,-float(a[0]));bh=float(b[-1])
            u=min(bh/(bh+d),eta/d if d else 1.)
            objective=max(d*u,bh*(1-u))
            gap=abs(objective-lp.fun);maximum_gap=max(maximum_gap,gap)
            assert gap<1e-8
            assert np.min(a*u)>=-eta-1e-12
            assert abs(np.max(regret(ps,u))-objective)<1e-12
            checks+=3
    for n in [256,1024,4096,16384,65536,262144,1048576]:
        for fraction in np.linspace(.3,.7,41):
            successes=int(n*fraction)
            for eta in [.0005,.001,.0025]:
                for method in ['reference','point_tightening_global','point_tightening_sharp',
                               'ci_safe_point_objective','ci_minimax']:
                    output=choose(method,successes,n,eta,.05/7)
                    assert output['ci_safety_constraint_satisfied']
                    assert 0<=output['u']<=1
                    checks+=2
    for p in [.4,.5,.6]:
        for eta in [.0005,.001,.0025]:
            u,value=optimum(p,eta)
            grid=np.linspace(0,1,10001)
            a,_=coefficients(p)
            feasible=grid[a*grid>=-eta-1e-14]
            assert value<=min(regret(p,feasible))+1e-10
            checks+=1
    result={'status':'passed','checks':checks,'maximum_dense_lp_gap':maximum_gap,
            'environment_queries':0,'parameter_rng_is_not_environment_sampling':True,
            'scope':'Dense uncertain-model LP plus inference safety checks; analytic endpoint proof separate.',
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in [HERE/'eta_core.py',Path(__file__)]}}
    out=HERE/'preflight_results.json';assert not out.exists()
    out.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
