"""Deterministic checks of continuous-box analytic bounds; zero MDP queries."""
from pathlib import Path
import hashlib
import itertools
import json
import time
import numpy as np
import multidim_interval as helper

HERE=Path(__file__).resolve().parent
checks=0
maxima={}

def test(name,violation,tolerance=2e-10):
    global checks
    checks+=1
    value=float(np.max(np.atleast_1d(violation)))
    maxima[name]=max(maxima.get(name,0.),value,0.)
    assert value<=tolerance,(name,value,tolerance)

def fixture():
    p=np.asarray([[.2,.4],[.6,.8]])
    C=np.zeros((3,2,2,2));C[0,:,:,1]=p;C[0,:,:,0]=1-p
    C[1,0,0]=[-1,1];C[2,1,1]=[-1,1]
    g=np.asarray([1,1,-1,-1])/2;b=np.asarray([1,-1,1,-1])/2
    n=(-17*g+4*b)/np.sqrt(305);m=(4*g+17*b)/np.sqrt(305)
    return C,2*(n+m)/np.sqrt(2),np.full((2,2),.5),np.full(2,.5),.8

def deploy(C,pi,rho,gamma,points):
    # Independent full discounted-flow solves, rather than scalar mass formula.
    ps=C[0]+points[:,0,None,None,None]*C[1]+points[:,1,None,None,None]*C[2]
    T=np.sum(ps*pi[None,:,:,None],axis=2)
    rhs=np.broadcast_to((1-gamma)*rho[:,None],(len(points),2,1))
    d=np.linalg.solve(np.eye(2)[None]-gamma*T.transpose(0,2,1),rhs)[:,:,0]
    return ps,(d[:,:,None]*pi).reshape(-1,4)

def actual(C,raw,ref,rho,gamma,pi,points,rs):
    ps,mu=deploy(C,pi,rho,gamma,points);_,q=deploy(C,ref,rho,gamma,points)
    sigma=np.sqrt(np.sum(q*(raw[None]-q@raw[:,None])**2,axis=1))
    v=np.sqrt(q)*(raw[None]-(q@raw)[:,None])/sigma[:,None]
    z=(mu-q)/np.sqrt(q);x=np.sum(v*z,axis=1)
    y=np.linalg.norm(z-x[:,None]*v,axis=1);chi=np.sum(z*z,axis=1)
    F=rs[None]*x[:,None]-np.sqrt(1-rs*rs)[None]*y[:,None]
    rstar=np.where(x>=0,rs.min(),np.clip(-x/np.maximum(np.hypot(x,y),1e-300),rs.min(),rs.max()))
    full=rstar*x-np.sqrt(1-rstar*rstar)*y
    # QR row-space projection is independent of the one-normal scalar formula.
    E=np.tile(np.asarray([[1,1,0,0],[0,0,1,1]])[None],(len(points),1,1))-gamma*ps.reshape(-1,4,2).transpose(0,2,1)
    Q=np.linalg.qr((E*np.sqrt(q)[:,None,:]).transpose(0,2,1),mode='reduced')[0]
    s=np.linalg.norm(np.einsum('nki,nk->ni',Q,v),axis=1)
    return dict(q=q,sigma=sigma,x=x,y=y,chi=chi,F=F,full=full,s=s,c=np.sqrt(np.maximum(0,1-s*s)),mu=mu)

def box_points(box,n=13):
    grid=np.asarray(list(itertools.product(*[np.linspace(*axis,n) for axis in box])))
    return np.unique(grid,axis=0)

def main():
    started=time.perf_counter();C,raw,ref,rho,gamma=fixture();rs=np.linspace(1/np.sqrt(2),.9,37)
    rng=np.random.default_rng(928414)
    policies=[ref,np.eye(2),np.eye(2)[::-1],np.asarray([[1,0],[1,0]]),np.asarray([[0,1],[0,1]])]
    policies.extend(np.stack((a,1-a),axis=1) for a in rng.uniform(0,1,(19,2)))
    policies.extend([np.asarray([[.50000001,.49999999],[.5,.5]]),np.asarray([[1e-8,1-1e-8],[1-1e-8,1e-8]])])
    boxes=[np.asarray([[-.03,.03],[-.03,.03]]),np.asarray([[-.03,.03],[.012,.012]]),np.zeros((2,2)),
           np.asarray([[.024,.025],[-.017,-.015]]),np.asarray([[-.03,-.029999],[-.03,-.029999]]),
           np.asarray([[.025,.025],[-.025,-.025]])]
    for width in [.04,.01,.001,.00001]:
        for _ in range(3):
            center=rng.uniform(-.03+width/2,.03-width/2,2)
            boxes.append(np.column_stack((center-width/2,center+width/2)))
    deployments=0;simplex_comparisons=0;rational_comparisons=0
    for box in boxes:
        points=box_points(box)
        crit=helper.critical_bounds(C,raw,ref,rho,gamma,box)
        ref_actual=actual(C,raw,ref,rho,gamma,ref,points,rs)
        test('critical_s_lower',crit['s_lower']-ref_actual['s'])
        test('critical_s_upper',ref_actual['s']-crit['s_upper'])
        test('critical_c_lower',crit['c_lower']-ref_actual['c'])
        test('critical_c_upper',ref_actual['c']-crit['c_upper'])
        rem=helper.normalization_remainder(C,raw,ref,rho,gamma,box,rs)
        # Arbitrary simplex points, including all vertices, not just attainable occupancies.
        mus=np.vstack((np.eye(4),rng.dirichlet(np.ones(4),28)))
        nominal=np.mean(box,axis=1)
        _,qn=deploy(C,ref,rho,gamma,nominal[None]);qn=qn[0]
        sign=raw-qn@raw;sign/=np.sqrt(qn@(sign*sign));vn=np.sqrt(qn)*sign
        zn=(mus-qn)/np.sqrt(qn);xn=zn@vn;yn=np.linalg.norm(zn-xn[:,None]*vn,axis=1)
        fn=xn[:,None]*rs[None]-yn[:,None]*np.sqrt(1-rs*rs)[None]
        for j in range(len(points)):
            q=ref_actual['q'][j];w=raw-q@raw;w/=np.sqrt(q@(w*w));v=np.sqrt(q)*w
            z=(mus-q)/np.sqrt(q);x=z@v;y=np.linalg.norm(z-x[:,None]*v,axis=1)
            F=x[:,None]*rs[None]-y[:,None]*np.sqrt(1-rs*rs)[None]
            test('all_simplex_normalization_remainder',abs(F-fn)-np.asarray(rem['remainder'])[None])
            simplex_comparisons+=F.size
        for pi in policies:
            bound=helper.utility_bounds(C,raw,ref,rho,gamma,pi,box,rs)
            ac=actual(C,raw,ref,rho,gamma,pi,points,rs);deployments+=len(points)
            for name in ['x','y','chi','sigma']:
                test(name+'_lower',bound[name+'_lower']-ac[name]);test(name+'_upper',ac[name]-bound[name+'_upper'])
            test('q_lower',np.asarray(bound['q_lower'])[None]-ac['q']);test('q_upper',ac['q']-np.asarray(bound['q_upper'])[None])
            test('utility_lower',np.asarray(bound['utility_lower'])[None]-ac['F']);test('utility_upper',ac['F']-np.asarray(bound['utility_upper'])[None])
            test('full_safety_lower',bound['full_safety_lower']-ac['full']);test('full_safety_upper',ac['full']-bound['full_safety_upper'])
            if np.array_equal(pi,ref):test('reference_exact',max(abs(bound['full_safety_lower']),max(abs(np.array(bound['utility_lower'])))),0.)
    # Independently exercise polynomial/Bernstein conversion with generic signed numerators.
    for _ in range(150):
        center=rng.uniform(-.4,.4,2);width=rng.uniform(.001,.3,2);box=np.column_stack((center-width,center+width))
        N=rng.normal(size=(4,4));D=np.ones((1,1))
        for k in range(4):
            affine=np.asarray([[2.,rng.uniform(-.4,.4)],[rng.uniform(-.4,.4),0.]])
            D=helper._mulpoly(D,affine)
        lo,hi,_=helper._ratio_bounds(N,D,box)
        pts=box_points(box,17)
        values=np.asarray([np.polynomial.polynomial.polyval2d(*p,N)/np.polynomial.polynomial.polyval2d(*p,D) for p in pts])
        test('generic_rational_lower',lo-values);test('generic_rational_upper',values-hi);rational_comparisons+=len(values)
    source_names=['multidim_interval.py','multidim_interval_selftest.py']
    result={'status':'passed','checks':checks,'boxes':len(boxes),'policies':len(policies),'policy_intervals':len(boxes)*len(policies),
            'actual_population_deployments_checked':deployments,'all_simplex_correlation_comparisons':simplex_comparisons,
            'generic_rational_comparisons':rational_comparisons,'max_positive_violations':maxima,
            'source_hashes':{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in source_names},
            'environment_transition_queries':0,'dense_checks_are_not_the_continuum_proof':True,
            'continuum_proof':'positive-denominator tensor Bernstein rational convex hull and interval algebra',
            'formal_directed_rounding_proof':False,'seconds':time.perf_counter()-started}
    (HERE/'multidim_interval_selftest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
