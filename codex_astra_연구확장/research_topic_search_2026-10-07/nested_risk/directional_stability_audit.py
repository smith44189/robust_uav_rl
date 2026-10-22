"""Independent exact stability math and read-only Gaussian-result audit.

No new simulation grid, fitted parameters, or altered source/results. Radius
formula is exhaustive Fraction arithmetic; numerical comparison uses the root
experiment's vectorized confidence-box solver only as the comparison target.
"""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import random

import numpy as np

HERE = Path(__file__).resolve().parent


def exact_radius(mu, g, sm, sg, k):
    best = None
    for ss in combinations(range(len(mu)), k):
        outside = set(range(len(mu))) - set(ss)
        rank = max(max(F(0), mu[i]-mu[j])/(sm[i]+sm[j])
                   for i in ss for j in outside)
        gradient = max(F(0), sum(g[i] for i in ss))/sum(sg[i] for i in ss)
        row = dict(radius=max(rank, gradient), selected=ss,
                   rank_radius=rank, gradient_radius=gradient)
        if best is None or row['radius'] < best['radius']:
            best = row
    return best


def exact_lower(mu, g, sm, sg, k, r):
    ll = []
    for ss in combinations(range(len(mu)), k):
        outside = set(range(len(mu))) - set(ss)
        if max(mu[i]-r*sm[i] for i in ss) <= min(mu[j]+r*sm[j] for j in outside):
            ll.append(sum(g[i]-r*sg[i] for i in ss)/k)
    return min(ll)


def encode(obj):
    if isinstance(obj, F):
        return str(obj)
    if isinstance(obj, dict):
        return {k:encode(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)):
        return [encode(v) for v in obj]
    return obj


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = HERE/'run_directional_certificate.py'
    result_path = HERE/'directional_certificate_run_01'/'results.json'
    protocol_path = HERE/'directional_certificate_protocol_01.json'
    input_paths = [source, result_path, protocol_path, HERE/'directional_certificate_math.py']
    hashes = {str(p):digest(p) for p in input_paths}
    spec = importlib.util.spec_from_file_location('root_directional_comparison_only', source)
    root = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(root)
    checks = 0
    def check(condition, message):
        nonlocal checks
        assert condition, message
        checks += 1
    rng = random.Random(202610070091)
    max_error = 0.0
    for ci in range(400):
        n = rng.randrange(2,8)
        k = rng.randrange(1,n)
        mu = [F(x,10) for x in rng.sample(range(-30,31),n)]
        g = [F(rng.randrange(-15,16),10) for _ in range(n)]
        selected = sorted(range(n),key=lambda i:mu[i])[:k]
        target = sum(g[i] for i in selected)/k
        if target < 0:
            g = [-v for v in g]
        elif target == 0:
            g = [v+F(1,10) for v in g]
        sm = [F(rng.randrange(1,21),10) for _ in range(n)]
        sg = [F(rng.randrange(1,21),10) for _ in range(n)]
        answer = exact_radius(mu,g,sm,sg,k)
        rr = answer['radius']
        check(rr>0, f'positive radius {ci}')
        check(exact_lower(mu,g,sm,sg,k,rr/2)>0, f'below radius {ci}')
        check(exact_lower(mu,g,sm,sg,k,rr)<=0, f'at radius {ci}')
        check(exact_lower(mu,g,sm,sg,k,2*rr)<=0, f'above radius {ci}')
        fm,fg,fsm,fsg = [np.array(v,dtype=float) for v in (mu,g,sm,sg)]
        low,high = 0.0,1.0
        def boundary(r):
            return root.box_bounds(fm-r*fsm,fm+r*fsm,fg-r*fsg,fg+r*fsg,k)[0]
        while boundary(high)>0:
            high *= 2
        for _ in range(70):
            middle = (low+high)/2
            if boundary(middle)>0:
                low=middle
            else:
                high=middle
        error = abs((low+high)/2-float(rr))
        max_error=max(max_error,error)
        check(error<2e-12,f'bisection/subset agreement {ci}: {error}')
    examples=[]
    for epsilon in [F(1,2),F(1,10),F(1,100),F(1,10000)]:
        mu=[F(0),F(1),1+epsilon,F(3)]
        same=[F(-1),F(2),F(2),F(-10)]
        conflict=[F(-1),F(2),F(-2),F(-10)]
        good=exact_radius(mu,same,[F(1)]*4,[F(1)]*4,2)
        bad=exact_radius(mu,conflict,[F(1)]*4,[F(1)]*4,2)
        check(good['radius']==F(1,2),'benign epsilon-invariant radius')
        check(bad['radius']==epsilon/2,'conflicting epsilon radius')
        examples.append(dict(epsilon=epsilon,means=mu,benign_gradients=same,
                             conflicting_gradients=conflict,benign=good,conflicting=bad,
                             mean_tail_id_radius=epsilon/2))

    # The finite-sample factor 2 cannot be dropped. A one-task gradient interval
    # centered at its adverse allowed error has lower endpoint g - 2 r sigma.
    check(F(1)-2*F(3,4)<0 and F(3,4)<F(1), 'empirical-center factor two witness')

    raw=json.loads(result_path.read_text(encoding='utf8'))
    protocol=json.loads(protocol_path.read_text(encoding='utf8'))
    check(raw['protocol']==protocol,'embedded protocol identity')
    rows=raw['rows']; groups=raw['groups']; n=protocol['tasks']; k=protocol['tail_count']
    expected=len(protocol['games'])*len(protocol['methods'])*protocol['seeds']
    check(len(rows)==expected,'row count')
    keys=set(); false_count=0; certificate_count=0
    for row in rows:
        key=(row['game'],row['method'],row['seed'])
        check(key not in keys,'unique row')
        keys.add(key)
        check(row['method'] in protocol['methods'],'known method')
        check(protocol['seed_base']<=row['seed']<protocol['seed_base']+protocol['seeds'],'known seed')
        game=raw['games'][row['game']]
        selected=sorted(range(n),key=lambda i:game['mu'][i])[:k]
        target=sum(game['gradient'][i] for i in selected)/k
        check(abs(target-row['true_gradient'])<1e-14,'true finite-pool gradient')
        check(sum(row['counts'])==row['samples'],'sample accounting')
        check(all(isinstance(c,int) and c>=protocol['initial_samples_per_task'] for c in row['counts']),'task count domain')
        check(row['samples']<=protocol['max_total_samples'],'hard sample cap')
        sign=1 if row['lower'] is not None and row['lower']>0 else -1 if row['upper'] is not None and row['upper']<0 else 0
        check(sign==row['sign'],'reported sign from saved interval')
        error=bool(sign and sign*target<=0)
        check(error==row['false_certificate'],'false certificate flag')
        check(bool(sign) or row['samples']==protocol['max_total_samples'],'stop at certificate or cap')
        if row['lower'] is not None and row['upper'] is not None:
            check(row['lower']<=row['upper'],'ordered interval')
        if row['method']=='tail_identification_first' and sign:
            check(row['tail_identified'],'tail-first certificate has tail ID')
        false_count+=int(error);certificate_count+=bool(sign)
    for group in groups:
        rr=[r for r in rows if r['game']==group['game'] and r['method']==group['method']]
        check(len(rr)==protocol['seeds'],'group count')
        check(abs(group['mean_samples']-sum(r['samples'] for r in rr)/len(rr))<1e-12,'mean samples')
        check(group['median_samples']==float(np.median([r['samples'] for r in rr])),'median samples')
        check(group['certificate_count']==sum(bool(r['sign']) for r in rr),'certificate count')
        check(group['false_certificates']==sum(bool(r['false_certificate']) for r in rr),'false count')
        check(group['stopped_without_tail_id']==sum(bool(r['sign']) and not r['tail_identified'] for r in rr),'no-tail-ID count')
    for p in input_paths:
        check(hashes[str(p)]==digest(p),'input remains unchanged')
    result=dict(status='passed',checks=checks,source_sha256=digest(Path(__file__)),
                input_sha256=hashes,random_exact_radius_cases=400,
                max_bisection_vs_fraction_error=max_error,
                examples=encode(examples),gaussian_results_audited=len(rows),
                gaussian_observed_certificates=certificate_count,
                gaussian_observed_false_certificates=false_count,
                scope='Exact mathematical cases and read-only saved-result accounting. No experiment rerun. This does not independently reconstruct raw Gaussian samples, which were not saved, or empirically prove the probability guarantee.',
                factor_two='Empirical box is inside the true-centered 2*beta box on the simultaneous confidence event. Sufficient condition is 2*beta<rho, not beta<rho.',
                generalization='Finite pool and fixed direction only. Generic confidence validity and distance to an alternative are not claimed novel.')
    (HERE/'directional_stability_audit_results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:result[k] for k in ['status','checks','max_bisection_vs_fraction_error','gaussian_results_audited','gaussian_observed_certificates','gaussian_observed_false_certificates']},indent=2))


if __name__=='__main__':
    main()
