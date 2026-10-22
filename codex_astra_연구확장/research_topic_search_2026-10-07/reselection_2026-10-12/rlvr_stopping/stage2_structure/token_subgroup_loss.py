"""Differentiable token helper for the explicit all-subgroup reference.

Response means are taken AFTER each token's clipped surrogate. The mask and
positive/negative normalization coefficients are frozen. This does not cover
random subgroup-total-token denominators or outcome-adaptive supergroup sizes.
It is a reference prototype, not an integrated RLVR trainer or novelty claim.
"""
from __future__ import annotations

import torch


def compressed_token_surrogate(ratios,mask,coefficients,clip_epsilon=.2):
    """Return an objective to maximize; callers minimize its negative.

    ratios: positive finite [responses,tokens] torch tensor, retains autograd.
    mask: same-shape fixed validity mask; every response has at least one token.
    coefficients: detached output from subgroup_loss.signed_coefficients.
    """
    if ratios.ndim!=2 or mask.shape!=ratios.shape or not 0<=clip_epsilon<1:
        raise ValueError('2D ratios and matching mask; clipping epsilon in [0,1)')
    if not bool(torch.isfinite(ratios).all()) or bool((ratios<=0).any()):
        raise ValueError('finite positive ratios, including masked padding')
    valid=mask.to(dtype=torch.bool).detach()
    lengths=valid.sum(dim=1)
    if bool((lengths==0).any()):raise ValueError('every response needs a valid token')
    positive=torch.as_tensor(coefficients['positive'],dtype=ratios.dtype,device=ratios.device).detach()
    negative=torch.as_tensor(coefficients['negative'],dtype=ratios.dtype,device=ratios.device).detach()
    if positive.shape!=(ratios.shape[0],) or negative.shape!=positive.shape:
        raise ValueError('one coefficient pair per response')
    clipped=ratios.clamp(1-clip_epsilon,1+clip_epsilon)
    token_min=torch.minimum(ratios,clipped)
    token_max=torch.maximum(ratios,clipped)
    response_min=(token_min*valid).sum(dim=1)/lengths
    response_max=(token_max*valid).sum(dim=1)/lengths
    return (positive*response_min+negative*response_max).mean()
