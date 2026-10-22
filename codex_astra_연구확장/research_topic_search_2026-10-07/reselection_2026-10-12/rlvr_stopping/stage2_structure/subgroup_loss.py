"""Finite-alphabet signed subgroup averaging, a reference implementation.

Exact mean of normalized size-k subgroup clipped losses. Rewards, normalization
coefficients and sampling-policy quantities are frozen/detached. It supports a
per-response mean of token losses or a fixed global token denominator only.
Random total-token denominators that depend on the chosen subgroup are outside
this count-only compression. No novelty or learning-performance claim.
"""
from __future__ import annotations

import itertools
import math
import numpy as np


def signed_coefficients(rewards,k,ddof=0,normalization_epsilon=1e-6):
    rewards=np.asarray(rewards,dtype=float)
    n=len(rewards)
    if rewards.ndim!=1 or not np.isfinite(rewards).all() or not 2<=k<=n or ddof not in [0,1] or not np.isfinite(normalization_epsilon) or normalization_epsilon<0:
        raise ValueError("finite reward vector,2<=k<=n,ddof0/1,nonnegativeepsilon required")
    levels,counts=np.unique(rewards,return_counts=True)
    if len(levels)>4:
        raise ValueError("reference compression restricted to at most4 exact rewardlevels")
    positive,negative=np.zeros(n),np.zeros(n)
    denominator=math.comb(n-1,k-1)
    states_total=0
    for level_index,level in enumerate(levels):
        remaining=counts.copy();remaining[level_index]-=1
        pos,neg=0.,0.
        ranges=[range(min(int(c),k-1)+1) for c in remaining]
        for state in itertools.product(*ranges):
            if sum(state)!=k-1:continue
            probability=math.prod(math.comb(int(c),int(s)) for c,s in zip(remaining,state))/denominator
            group_counts=np.asarray(state,dtype=int);group_counts[level_index]+=1
            # Count-based degeneracy guard: a repeated decimal reward must give
            # exactly zero even if its arithmetic mean rounds differently.
            if np.count_nonzero(group_counts)==1:
                advantage=0.
            else:
                mean=(float(np.asarray(state)@levels)+level)/k
                squared=float(np.asarray(state)@((levels-mean)**2))+(level-mean)**2
                standard_deviation=math.sqrt(max(0.,squared/(k-ddof)))
                advantage=0. if standard_deviation==0 else (level-mean)/(standard_deviation+normalization_epsilon)
            pos+=probability*max(advantage,0.)
            neg+=probability*min(advantage,0.)
            states_total+=1
        positive[rewards==level]=pos
        negative[rewards==level]=neg
    return {"positive":positive,"negative":negative,"mean":positive+negative,"histogram_states":states_total,
            "n":n,"k":k,"levels":levels.tolist(),"ddof":ddof,"epsilon":normalization_epsilon,
            "target":"All size-k subgroup losses averaged, not a single full-n normalized loss"}


def compressed_objective(ratios,coefficients,clip_epsilon=.2):
    ratios=np.asarray(ratios,dtype=float)
    if ratios.shape!=coefficients["positive"].shape or not np.isfinite(ratios).all() or np.any(ratios<=0) or not 0<=clip_epsilon<1:raise ValueError("positive finite one-ratio-per-response and clipping epsilon in [0,1) required")
    clipped=np.clip(ratios,1-clip_epsilon,1+clip_epsilon)
    return float(np.mean(coefficients["positive"]*np.minimum(ratios,clipped)+
                         coefficients["negative"]*np.maximum(ratios,clipped)))
