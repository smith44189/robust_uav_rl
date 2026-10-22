"""Reproduce the exact 3,125 checks originally executed inline on 2026-10-15.

The verification calculations below are restored from that recorded execution.
Only artifact handling changes: preserve the original checks JSON, compare the
computed payload with it, and write a supplementary provenance JSON instead.
No environment observations or training are generated.
"""
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import numpy as np

folder=Path(__file__).resolve().parent
root=folder.parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


paths=[folder/'anisotropic_transfer.md',folder/'anisotropic_transfer_checks.py',
       folder/'anisotropic_transfer_checks.json',
       root/'research_reset_2026-10-13'/'eta_safe_learning_upper_bound.md',
       root/'geometry_certification_2026-10-14'/'geometry_safe_transfer.md',
       root/'calibration_robustness_2026-10-14'/'normal_hard_pair_same_family.md']
before={str(p):sha(p) for p in paths}
original_path=folder/'reference_anchor_rate_map_checks.json'
original_hash=sha(original_path)
original=json.loads(original_path.read_text(encoding='utf-8'))
checks=0
maxerror=0.


def check(ok,label):
    global checks
    checks+=1
    if not bool(ok):
        raise AssertionError(label)


def close(a,b,label):
    global maxerror
    err=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    maxerror=max(maxerror,err)
    check(err<=2e-13,label)


exactcases=0
for eta in [Fraction(1,1000000),Fraction(3,1000),Fraction(1,10),Fraction(1),Fraction(10)]:
    for fraction in [Fraction(0),Fraction(1,100),Fraction(1,4),Fraction(1,2),Fraction(3,4),Fraction(1)]:
        Delta=eta*fraction;lam=2*Delta/(eta+Delta);beta=eta-Delta
        check(0<=lam<=1,'mixing weight')
        check((1-lam)*(eta+Delta)==beta,'exact all-r safety budget')
        for Z in [Fraction(1),Fraction(3),Fraction(10)]:
            check(4*Delta+lam*Z==4*Delta+2*Z*Delta/(eta+Delta),'regret coefficient identity')
            check(4*Delta+lam*Z<=Delta*(4+2*Z/eta),'conservative denominator bound')
            exactcases+=1

q=np.array([.1,.2,.3,.4]);raw=np.array([-2.,.5,1.,3.])
w=raw-q@raw;v=np.sqrt(q)*w/np.sqrt(q@(w*w));Z=np.sqrt(1/q.min()-1)
mu=[]
for i in range(11):
    for j in range(11-i):
        for k in range(11-i-j):
            mu.append(np.array([i,j,k,10-i-j-k])/10)
mu.append(q.copy());mu=np.array(mu)
rs=np.array([0.,.1,.5,1/np.sqrt(2),.9,1.])


def values(occupancies):
    z=(occupancies-q)/np.sqrt(q);x=z@v
    y=np.linalg.norm(z-x[:,None]*v,axis=1)
    return x[:,None]*rs-np.sqrt(1-rs*rs)[None,:]*y[:,None]


F=values(mu);V=F.max(axis=0);R=(V[None,:]-F).max(axis=1);Rref=V.max()
check(np.min(V)>=-2e-13,'reference included in full finite comparator')
check(np.min(R)>=-2e-13,'nonnegative regret')
check(Rref<=Z+2e-13,'reference regret bounded by Z')
check(np.max(np.linalg.norm((mu-q)/np.sqrt(q),axis=1))<=Z+2e-13,'whitened occupancy norm bound')
mixturecases=0
for lam in [0.,.01,.2,.5,1.]:
    mixed=(1-lam)*mu+lam*q
    FM=values(mixed);RM=(V[None,:]-FM).max(axis=1)
    close(FM,(1-lam)*F,'positive homogeneous full-r value formula')
    for i in range(len(mu)):
        check(RM[i]<=(1-lam)*R[i]+lam*Rref+2e-13,'convex regret mixing')
        check(RM[i]-R[i]<=lam*Z+2e-13,'mixing cost coefficient Z')
        mixturecases+=1
for p,digest in before.items():
    check(sha(Path(p))==digest,'prior frozen source unchanged')

result={
    'status':'passed','date':'2026-10-15','checks':checks,
    'exact_rational_cases':exactcases,'population_mixture_cases':mixturecases,
    'max_numeric_equality_error':maxerror,'numeric_tolerance':2e-13,
    'note_sha256':sha(folder/'reference_anchor_rate_map.md'),
    'prior_sources_unchanged':before,'environment_observations_generated':0,
    'policy_training_runs':0,
    'verification_spec':{
        'exact_etas':['1/1000000','3/1000','1/10','1','10'],
        'delta_over_eta':['0','1/100','1/4','1/2','3/4','1'],
        'Zs':['1','3','10'],'numeric_q':q.tolist(),'raw_proxy':raw.tolist(),
        'occupancy_menu':'all nonnegative four-coordinate integer compositions summing to10, divided by10, plus q',
        'correlations':rs.tolist(),'mixing_weights':[0,.01,.2,.5,1.],
        'equalities':['lambda=2Delta/(eta+Delta)',
                      '(1-lambda)(eta+Delta)=eta-Delta',
                      'positive homogeneous Fr under reference occupancy mixing'],
        'inequalities':['Rref<=Z','Rmix<= (1-lambda)Rsource+lambda Rref',
                        'Rmix-Rsource<=lambda Z']},
    'scope':[
        'Finite comparator/correlation calculations verify algebra only; the analytic theorem is for full policy and correlation classes.',
        'The earliest scalar reference-shrink bound was already present in eta_safe_learning_upper_bound.md Section3.',
        'No claim of new Slater exponent, efficient global solver, empirical coverage, or complete minimax classification.']}

# Artifact reproduction checks do not inflate the original scientific check count.
assert result==original,'Recomputed full result payload differs from the original JSON'
assert sha(original_path)==original_hash,'Original result JSON changed'
provenance={
    'status':'passed','date':'2026-10-15',
    'source_sha256':sha(Path(__file__)),
    'original_result_path':str(original_path),
    'original_result_sha256':original_hash,
    'original_result_unchanged':True,
    'recomputed_payload_exactly_matches_original':True,
    'scientific_checks':checks,
    'exact_rational_cases':exactcases,
    'population_mixture_cases':mixturecases,
    'max_numeric_equality_error':maxerror,
    'note_sha256':result['note_sha256'],
    'prior_sources_unchanged':before,
    'environment_observations_generated':0,
    'policy_training_runs':0,
    'restoration_scope':'Calculation code restored from the recorded inline execution, with formatting changes and artifact handling changed to preserve rather than overwrite the original result JSON. All computed payload fields, including source hashes and numerical results, match the original exactly.'}
(folder/'reference_anchor_rate_map_checks_provenance.json').write_text(
    json.dumps(provenance,indent=2),encoding='utf-8')
print(json.dumps({k:provenance[k] for k in [
    'status','scientific_checks','recomputed_payload_exactly_matches_original',
    'max_numeric_equality_error','environment_observations_generated']}))
