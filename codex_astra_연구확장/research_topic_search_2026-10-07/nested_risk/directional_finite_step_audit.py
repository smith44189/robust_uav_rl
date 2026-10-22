"""Exact finite-pool Taylor-tube checks. No sampled-data experiment or fitting.

Theorem assumes known uniform directional gradient Lipschitz constants. It is
an interval-analysis consequence, not an RL-wide smoothness guarantee.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import importlib.util
import json
import random

HERE=Path(__file__).resolve().parent


def tube(lm,um,lg,ug,L,eta):
    return ([a+eta*min(b,F(0))-c*eta*eta/2 for a,b,c in zip(lm,lg,L)],
            [a+eta*max(b,F(0))+c*eta*eta/2 for a,b,c in zip(um,ug,L)],
            [a-c*eta for a,c in zip(lg,L)],
            [a+c*eta for a,c in zip(ug,L)])


def risk(means,k):
    return sum(sorted(means)[:k])/k


def encode(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,dict):return {k:encode(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [encode(v) for v in x]
    return x


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    source=HERE/'directional_certificate_math.py'
    before=sha(source)
    spec=importlib.util.spec_from_file_location('exact_box_oracle',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    oracle=module.tail_interval
    checks=0;positive_tubes=0
    def check(condition,msg):
        nonlocal checks
        assert condition,msg
        checks+=1
    examples=[]
    for eps in [F(1,2),F(1,10),F(1,100),F(1,10000)]:
        mu=[F(0),F(1),1+eps,F(3)]
        good=[F(-1),F(2),F(2),F(-10)]
        bad=[F(-1),F(2),F(-2),F(-10)]
        eta=F(1,10)
        tt=tube(mu,mu,good,good,[F(0)]*4,eta)
        low=oracle(*tt,2)['lower']['value']
        gain=risk([a+eta*b for a,b in zip(mu,good)],2)-risk(mu,2)
        check(low==F(1,2),'benign fixed-step derivative certificate')
        check(gain==F(1,20),'benign fixed-step actual gain')
        check(gain>=eta*low,'benign certified finite gain')
        # Positive-width initial intervals do not require exact benign rank ID.
        rad=F(1,20)
        initial=([m-rad for m in mu],[m+rad for m in mu],
                 [g-rad for g in good],[g+rad for g in good])
        uncertain=tube(*initial,[F(0)]*4,eta)
        ulow=oracle(*uncertain,2)['lower']['value']
        check(ulow==F(9,20),'benign positive-width interval certificate')
        check(gain>=eta*ulow,'benign uncertainty-aware finite gain')
        # In the conflicting case the first actual mean switch is eps/4.
        before_switch=eps/8
        bad_before=oracle(*tube(mu,mu,bad,bad,[F(0)]*4,before_switch),2)['lower']['value']
        at_switch=oracle(*tube(mu,mu,bad,bad,[F(0)]*4,eps/4),2)['lower']['value']
        check(bad_before==F(1,2),'conflicting small-step certificate')
        check(at_switch<=F(-3,2),'conflicting switch blocks positive tube')
        # eta=eps/2 is beyond the eps/3 improvement crossing. For the largest
        # epsilon the fourth task can also enter; that only lowers the risk.
        harmful_step=eps/2
        harmful_gain=risk([a+harmful_step*b for a,b in zip(mu,bad)],2)-risk(mu,2)
        check(harmful_gain<0,'conflicting finite step actually harms')
        examples.append(dict(epsilon=eps,benign_fixed_step=eta,
                             benign_lower_derivative=low,benign_actual_gain=gain,
                             initial_interval_radius=rad,uncertain_lower_derivative=ulow,
                             uncertain_certified_gain=eta*ulow,
                             initial_benign_tail_identified=eps>2*rad,
                             conflicting_first_switch=eps/4,
                             conflicting_before_switch=before_switch,
                             conflicting_before_lower=bad_before,
                             conflicting_switch_lower=at_switch,
                             conflicting_harmful_step=harmful_step,
                             conflicting_harmful_gain=harmful_gain))
    rng=random.Random(202610070092)
    for case in range(300):
        n=4;k=2
        mu=[F(rng.randrange(0,61),20) for _ in range(n)]
        g=[F(rng.randrange(5,31) if case%3==0 else rng.randrange(-20,31),10) for _ in range(n)]
        curv=[F(rng.randrange(-10,11),10) for _ in range(n)]
        L=[abs(a)+F(rng.randrange(0,4),10) for a in curv]
        rad=[F(rng.randrange(0,4),100) for _ in range(n)]
        eta=F(rng.randrange(1,21),100)
        lm=[a-r for a,r in zip(mu,rad)];um=[a+r for a,r in zip(mu,rad)]
        lg=[a-r for a,r in zip(g,rad)];ug=[a+r for a,r in zip(g,rad)]
        lmt,umt,lgt,ugt=tube(lm,um,lg,ug,L,eta)
        for i in range(n):
            times=[F(0),eta]
            if curv[i] and 0 < -g[i]/curv[i] < eta:
                times.append(-g[i]/curv[i])
            vals=[mu[i]+t*g[i]+curv[i]*t*t/2 for t in times]
            check(min(vals)>=lmt[i] and max(vals)<=umt[i],'whole quadratic path inside mean tube')
            derivatives=[g[i],g[i]+curv[i]*eta]
            check(min(derivatives)>=lgt[i] and max(derivatives)<=ugt[i],'whole derivative path inside gradient tube')
        c=oracle(lmt,umt,lgt,ugt,k)['lower']['value']
        end=[a+eta*b+eta*eta*d/2 for a,b,d in zip(mu,g,curv)]
        gain=risk(end,k)-risk(mu,k)
        check(gain>=c*eta,'finite-pool gain versus tube integral bound')
        if c>0:positive_tubes+=1
    check(sha(source)==before,'oracle source unchanged')
    result=dict(status='passed',checks=checks,source_sha256=sha(Path(__file__)),
                oracle_source_sha256=before,random_exact_quadratic_cases=300,
                positive_certificates_in_quadratic_cases=positive_tubes,
                examples=encode(examples),
                assumption='Known L_i bounds |d²/dt² mu_i(theta+t*d)| uniformly for 0<=t<=eta_max, along a fixed direction; initial simultaneous mean/gradient intervals are valid.',
                scope='Finite fixed task pool. Tube certification and adaptive step-size search use the same simultaneous initial confidence event. No population risk, unknown smoothness estimation, generic RL tightness, or novel interval-analysis claim.')
    (HERE/'directional_finite_step_audit_results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:result[k] for k in ['status','checks','random_exact_quadratic_cases','positive_certificates_in_quadratic_cases']},indent=2))


if __name__=='__main__':main()
