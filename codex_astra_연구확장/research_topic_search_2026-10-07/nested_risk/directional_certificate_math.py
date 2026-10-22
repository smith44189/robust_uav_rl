"""Exact confidence-box functional optimization, independent Fraction checks.

No data simulation or policy fitting. Bounds range over the closed top-k face:
ties may admit multiple selected sets. With a positive true k-gap the target
directional policy gradient is unique and lies in the returned interval.
"""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
import hashlib
import json
import random

HERE = Path(__file__).resolve().parent


def tail_interval(mean_lower, mean_upper, gradient_lower, gradient_upper, k):
    """Min/max average gradient over all means/gradients in a product box.

    Inputs can be floats or Fractions. Returned witness selected sets refer to
    arbitrary assignments of ties, not a hidden stable-index tie convention.
    Runtime O(N^2 log N), suitable for modest fixed task pools.
    """
    n = len(mean_lower)
    assert 0 < k < n
    assert all(len(v) == n for v in [mean_upper, gradient_lower, gradient_upper])
    assert all(l <= u for l, u in zip(mean_lower, mean_upper))
    assert all(l <= u for l, u in zip(gradient_lower, gradient_upper))
    best_lower = best_upper = None
    for threshold in sorted(set(mean_lower) | set(mean_upper)):
        forced = [i for i in range(n) if mean_upper[i] < threshold]
        ambiguous = [i for i in range(n) if mean_lower[i] <= threshold <= mean_upper[i]]
        need = k - len(forced)
        if need < 0 or need > len(ambiguous):
            continue
        low_set = forced + sorted(ambiguous, key=lambda i: (gradient_lower[i], i))[:need]
        high_set = forced + sorted(ambiguous, key=lambda i: (-gradient_upper[i], i))[:need]
        low = sum(gradient_lower[i] for i in low_set) / k
        high = sum(gradient_upper[i] for i in high_set) / k
        if best_lower is None or low < best_lower['value']:
            best_lower = dict(value=low, selected=sorted(low_set), threshold=threshold)
        if best_upper is None or high > best_upper['value']:
            best_upper = dict(value=high, selected=sorted(high_set), threshold=threshold)
    assert best_lower is not None and best_upper is not None
    return dict(lower=best_lower, upper=best_upper)


def brute_force(ml, mu, gl, gu, k):
    n = len(ml)
    feasible = []
    for selected_tuple in combinations(range(n), k):
        selected = set(selected_tuple)
        excluded = set(range(n)) - selected
        if max(ml[i] for i in selected) <= min(mu[j] for j in excluded):
            feasible.append(selected_tuple)
    return min(sum(gl[i] for i in s)/k for s in feasible), max(sum(gu[i] for i in s)/k for s in feasible), feasible


def stringify(obj):
    if isinstance(obj, F):
        return str(obj)
    if isinstance(obj, dict):
        return {k:stringify(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)):
        return [stringify(v) for v in obj]
    return obj


def main():
    rng = random.Random(2026100798)
    checks = 0
    for case in range(500):
        n = rng.randrange(2,8)
        k = rng.randrange(1,n)
        ml = [F(rng.randrange(-10,11),10) for _ in range(n)]
        mu = [l + F(rng.randrange(0,11),10) for l in ml]
        gl = [F(rng.randrange(-10,11),10) for _ in range(n)]
        gu = [l + F(rng.randrange(0,11),10) for l in gl]
        solved = tail_interval(ml,mu,gl,gu,k)
        lower,upper,feasible = brute_force(ml,mu,gl,gu,k)
        assert solved['lower']['value'] == lower
        assert solved['upper']['value'] == upper
        assert tuple(solved['lower']['selected']) in feasible
        assert tuple(solved['upper']['selected']) in feasible
        checks += 4
    examples = {}
    inputs = {
        'all_means_ambiguous_gradients_positive': ([0]*4,[1]*4,[F(1,5)]*4,[F(2,5)]*4,2),
        'irrelevant_bad_gradient_task_excluded': ([0,F(1,5),F(1,5),F(4,5)],
                                                [F(1,10),F(1,2),F(1,2),1],
                                                [F(3,10),F(1,10),F(3,25),-2],
                                                [F(2,5),F(1,5),F(11,50),-1],2),
        'boundary_gradient_conflict_unresolved': ([0,F(1,5),F(1,5)],
                                                 [F(1,10),F(1,2),F(1,2)],
                                                 [F(1,10),F(1,2),F(-1,2)],
                                                 [F(1,10),F(1,2),F(-1,2)],2),
        'exact_mean_tie_gradient_face': ([0,0],[0,0],[-1,1],[-1,1],1)
    }
    for name,args in inputs.items():
        args = [[F(x) for x in arr] if isinstance(arr,list) else arr for arr in args]
        solved=tail_interval(*args)
        lower,upper,sets=brute_force(*args)
        assert lower==solved['lower']['value'] and upper==solved['upper']['value']
        checks+=2
        examples[name]=dict(inputs=args,bounds=solved,number_of_feasible_tail_sets=len(sets),
                            feasible_sets=sets,tail_identified=len(sets)==1,
                            positive_direction_certified=lower>0,negative_direction_certified=upper<0)
    assert examples['all_means_ambiguous_gradients_positive']['positive_direction_certified']
    assert not examples['all_means_ambiguous_gradients_positive']['tail_identified']
    assert examples['irrelevant_bad_gradient_task_excluded']['positive_direction_certified']
    assert not examples['irrelevant_bad_gradient_task_excluded']['tail_identified']
    assert not examples['boundary_gradient_conflict_unresolved']['positive_direction_certified']
    checks+=5
    result=dict(status='passed',checks=checks,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                randomized_exact_cases=500,examples=stringify(examples),
                confidence_radius='For each of 2N R/G coordinate streams, radius sigma*sqrt(2*log(2*N*pi^2*n^2/(3*delta))/n). Known subGaussian proxy, iid observations per task, all-n union bound. Correlation within a paired (R,G) draw is allowed.',
                adaptation='Arms/tasks may be selected using past observations; the all-sample-count event makes the interval valid at stopping. Score clipping or estimated subGaussian parameters change the target/coverage and are not implicitly allowed.',
                tie_caveat='The optimizer is exact for the closed top-k face, permitting all boundary ties. A positive true k-gap gives a unique gradient. At a tie, the positive-direction derivative of the lower-tail mean is the minimum over active-face directional gradients. Requiring the entire interval to be positive is sufficient but may be conservative.',
                allocation_candidate='Baseline engineering rule: use extremizing sets S_lower/S_upper; evaluate hypothetical one-task doubling of both R/G sample counts at fixed means (radii divided by sqrt(2), with the actual logarithmic confidence factor if used), choose greatest resulting interval-width decrease per extra sample, and include deterministic round-robin exploration. This is a heuristic, not a proved instance-optimal allocation.',
                research_gate='CI validity and avoiding unnecessary top-k identification are not themselves new. A contribution needs a sharp gradient-contrast-dependent complexity result or demonstrable labelled-sample advantage over strong generic pure-exploration/functional-estimation baselines.')
    (HERE/'directional_certificate_math_results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(dict(status=result['status'],checks=checks,examples=result['examples']),indent=2))


if __name__=='__main__':
    main()
