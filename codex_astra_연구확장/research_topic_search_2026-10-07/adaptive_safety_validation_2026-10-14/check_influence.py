"""Directional finite differences for coupled policy/reference influence."""
from pathlib import Path
import hashlib,json
import numpy as np
from adaptive_core import geometry,attach_public,safety_influence,occupancy,minimum_utility

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'nearcritical_validation_2026-10-14'

def main():
    data=json.loads((PRIOR/'generic_models.json').read_text());contexts={c['name']:c for c in data['contexts']}
    cfg=json.loads((PRIOR/'protocol_generic_learning.json').read_text());rng=np.random.default_rng(27454041)
    checks=0;max_error=0.;zero_row_shift_error=0.
    for case in data['cases']:
        public=contexts[case['context']];P=np.array(case['transition']);S,A,_=P.shape
        raw=np.array(public['raw_proxy']);ref=np.array(public['reference_policy']);rho=np.array(public['initial_distribution'])
        ctx=attach_public(geometry(P,raw,ref,rho,cfg['gamma']),public)
        for pi in [np.array(public['nominal_ray_policy']),rng.dirichlet(np.ones(A),size=S),rng.dirichlet(np.ones(A),size=S)]:
            value,grad,detail=safety_influence(ctx,pi,cfg['ell'],cfg['high'])
            assert grad is not None
            for _ in range(3):
                direction=rng.normal(size=P.shape);direction-=direction.mean(2,keepdims=True)
                direction/=np.max(np.abs(direction))
                step=1e-6
                plus=geometry(P+step*direction,raw,ref,rho,cfg['gamma']);minus=geometry(P-step*direction,raw,ref,rho,cfg['gamma'])
                vp=minimum_utility(plus,occupancy(plus['P'],pi,rho,cfg['gamma']),cfg['ell'],cfg['high'])[0]
                vm=minimum_utility(minus,occupancy(minus['P'],pi,rho,cfg['gamma']),cfg['ell'],cfg['high'])[0]
                fd=(vp-vm)/(2*step);linear=float(np.sum(grad*direction.reshape(S*A,S)))
                error=abs(fd-linear);max_error=max(max_error,error);checks+=1
                assert error<3e-7,(case['case'],error,detail)
                shifted=grad+rng.normal(size=(S*A,1))
                zero_row_shift_error=max(zero_row_shift_error,abs(float(np.sum((shifted-grad)*direction.reshape(S*A,S)))))
    target=HERE/'influence_preflight.json';assert not target.exists()
    target.write_text(json.dumps({'status':'passed','directional_derivative_checks':checks,
       'maximum_absolute_gradient_error':max_error,'row_shift_invariance_error':zero_row_shift_error,
       'actual_environment_queries':0,'coverage':'Fixed policies with varying q, proxy sigma, actual deployed occupancy, and full interval minimum.',
       'gradient_checks_do_not_prove_finite_sample_CI_coverage':True,
       'source_sha256':{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ['adaptive_core.py','check_influence.py']}},indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','checks':checks,'maximum_error':max_error}))

if __name__=='__main__':main()
