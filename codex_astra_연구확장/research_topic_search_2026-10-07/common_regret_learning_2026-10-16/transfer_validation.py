"""Independent deterministic model-pair transfer checks; no observations."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from general_transfer import (occupancy,normalization,arc_support,uniform_transfer_bound,
                              explicit_pair_bound,multinomial_l1_radius,same_eta_bracket)

ROOT=Path(__file__).resolve().parent
SEARCH=ROOT.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def old_cases():
    path=SEARCH/'reward_regret_learning_screen_2026-10-13'/'protocol_learning.json'
    cfg=json.loads(path.read_text(encoding='utf-8'))
    base=np.array(cfg['base_transitions'])
    cases=[]
    for row in cfg['cases']:
        kind=row['transitions']
        if isinstance(kind,str):
            if kind=='base': P=base.copy()
            elif kind=='within_state_action_contrast_quarter':
                mid=base.mean(axis=1,keepdims=True);P=mid+.25*(base-mid)
            else: raise ValueError(kind)
        else: P=np.array(kind)
        cases.append(dict(name=row['name'],P=P.reshape(6,3),states=np.repeat(np.arange(3),2),
                          initial=np.array(cfg['initial_state_probability']),
                          reference=np.full(6,.5),raw=np.array(cfg['raw_proxy_reward']).ravel(),
                          gamma=row['discount']))
    return cases,path


def policies():
    rows=[]
    for choice in itertools.product([0.,1.],repeat=3):
        p=np.array(choice);rows.append(np.column_stack([p,1-p]).ravel())
    for choice in itertools.product([.2,.5,.8],repeat=3):
        p=np.array(choice);rows.append(np.column_stack([p,1-p]).ravel())
    return rows


def occ(case,P,pi):
    return occupancy(P,case['states'],case['initial'],pi,case['gamma'])


def metric(case,P,pi,stats,vertices,ell,h):
    mu=occ(case,P,pi)
    disp=vertices-mu
    aa=disp@stats['w']
    bb=np.linalg.norm(disp@stats['B'].T,axis=1)
    regret=max(arc_support(A,B,ell,h)[0] for A,B in zip(aa,bb))
    dx=mu-stats['q']
    safety=arc_support(-float(stats['w']@dx),float(np.linalg.norm(stats['B']@dx)),ell,h)[0]
    return mu,float(regret),float(safety)


def main():
    out=ROOT/'transfer_validation_results.json'
    if out.exists():
        raise FileExistsError('Preserve recorded validation; use a separate file for revised checks')
    cases,old_path=old_cases()
    sources=[Path(__file__).resolve(),ROOT/'general_transfer.py',ROOT/'general_transfer_agent.md',old_path]
    hashes={str(p.relative_to(SEARCH)):sha(p) for p in sources}
    pi_rows=policies()
    ell,h=.1,.9
    entries=[];feature_pairs=0;policy_comparisons=0
    for case in cases:
        P=case['P']
        statp=normalization(occ(case,P,case['reference']),case['raw'])
        vp=np.array([occ(case,P,pi) for pi in pi_rows[:8]])
        targets=[('identity',0.,P)]
        uniform=np.full_like(P,1/3)
        cycling=np.eye(3)[np.arange(len(P))%3]
        for label,R in [('uniform',uniform),('cycling',cycling)]:
            for tau in [.001,.01,.05]:
                targets.append((label,tau,(1-tau)*P+tau*R))
        for label,tau,Q in targets:
            statq=normalization(occ(case,Q,case['reference']),case['raw'])
            vq=np.array([occ(case,Q,pi) for pi in pi_rows[:8]])
            pair=explicit_pair_bound(P,Q,case['states'],case['initial'],case['reference'],
                                     case['raw'],case['gamma'],ell,h)
            # A declared finite two-model audit class. These are not fitted
            # assumptions inferred about an unobserved continuum of models.
            beta=pair['q_min_pair']/2
            sigma0=pair['raw_std_min_pair']/2
            universal=uniform_transfer_bound(pair['max_row_l1'],case['gamma'],beta,
                                             sigma0,pair['raw_range'],ell,h)
            observed=dict(common_regret=0.,raw_safety=0.,clipped_safety=0.,
                          occupancy_l1=0.,proxy_feature=0.,residual_feature=0.)
            for pi in pi_rows:
                mp,gp,cp=metric(case,P,pi,statp,vp,ell,h)
                mq,gq,cq=metric(case,Q,pi,statq,vq,ell,h)
                differences=[abs(gp-gq),abs(cp-cq),abs(max(0,cp)-max(0,cq))]
                for key,value in zip(['common_regret','raw_safety','clipped_safety'],differences):
                    observed[key]=max(observed[key],value)
                    assert value<=pair[key+'_error']+1e-10
                    assert value<=universal[key+'_error']+1e-10
                distance=float(np.sum(abs(mp-mq)))
                observed['occupancy_l1']=max(observed['occupancy_l1'],distance)
                assert distance<=pair['occupancy_l1_bound']+1e-10
                policy_comparisons+=1
                for np_,nq_ in zip(vp,vq):
                    dp=np_-mp;dq=nq_-mq
                    da=abs(float(statp['w']@dp-statq['w']@dq))
                    db=abs(float(np.linalg.norm(statp['B']@dp)-np.linalg.norm(statq['B']@dq)))
                    observed['proxy_feature']=max(observed['proxy_feature'],da)
                    observed['residual_feature']=max(observed['residual_feature'],db)
                    assert da<=pair['proxy_feature_error']+1e-10
                    assert db<=pair['residual_feature_error']+1e-10
                    assert da<=universal['proxy_feature_error']+1e-10
                    assert db<=universal['residual_feature_error']+1e-10
                    feature_pairs+=1
            entries.append(dict(case=case['name'],perturbation=label,weight=tau,
                                explicit_pair=pair,public_finite_pair_class=universal,
                                observed_maximum_changes=observed))
    # Exact same-eta bandit optimum; exercise two-solve bracket algebra without
    # rerunning a reward-cover LP and without generating observations.
    L=1/np.sqrt(2);M=33/65
    def bandit_opt(eta):
        t=min(16/49,eta/(L*M))
        return float(L*max(1-t,M*(1+t)))
    eta=.05;dc=.005;dg=.003
    bracket=same_eta_bracket(eta,dg,dc,bandit_opt(eta+dc),bandit_opt(eta-dc),eta-dc)
    exact=bandit_opt(eta)
    assert bracket['true_optimum_lower']<=exact<=bracket['true_optimum_upper']
    zero=same_eta_bracket(eta,0.,0.,exact,exact,eta)
    assert zero['excess_regret_upper']==0
    # Confidence formula: enumerate binomial outcomes, rather than sample them.
    confidence=multinomial_l1_radius([250,400,700],2,.1,fit_displacement=.01)
    tails=[]
    prob=.23
    for m,e in zip(confidence['per_row_sample_counts'],confidence['per_row_l1_radii']):
        tail=sum(math.comb(m,k)*prob**k*(1-prob)**(m-k)
                 for k in range(m+1) if 2*abs(k/m-prob)>e)
        tails.append(float(tail))
    assert sum(tails)<=.1
    for p in sources:
        assert sha(p)==hashes[str(p.relative_to(SEARCH))]
    result=dict(status='passed',date='2026-10-16',source_hashes=hashes,
                model_pairs=len(entries),policy_comparisons=policy_comparisons,
                full_comparator_feature_pairs=feature_pairs,entries=entries,
                bracket_algebra_check=dict(bracket=bracket,exact_same_eta_optimum=exact,
                                           zero_transfer_bracket=zero),
                confidence_formula_check=dict(formula=confidence,binomial_probability=prob,
                                               enumerated_row_tail_probabilities=tails,
                                               union_upper=sum(tails),observations_generated=0),
                environment_observations=0,statistical_coverage_experiment=False,
                scope='Deterministic perturbation and exact-form metric checks on four previous full MDPs. Public floors here describe explicit finite model-pair audit classes, not an inferred unknown-model class. Float64 checks, no outward rounding.')
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status='passed',model_pairs=len(entries),
                          policy_comparisons=policy_comparisons,feature_pairs=feature_pairs,
                          confidence_union=sum(tails)),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
