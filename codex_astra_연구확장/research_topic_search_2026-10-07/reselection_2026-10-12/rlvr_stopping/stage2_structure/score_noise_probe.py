"""Exact fixed-target subgroup moments with a valid irrelevant score component."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from structure_probe import binomial, h, u_values

HERE=Path(__file__).resolve().parent


def main():
    cfg=json.loads((HERE/'protocol_score_noise.json').read_text(encoding='utf-8'))
    files=['score_noise_probe.py','protocol_score_noise.json','structure_probe.py']
    hashes={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in files}
    out=HERE/'run_score_noise_01';out.mkdir(exist_ok=False)
    k=cfg['reference_k'];a=cfg['reward_score_scale'];rows=[]
    for ddof in cfg['ddofs']:
        fixed_values=h(np.arange(k+1),k,ddof)
        for p in cfg['probabilities']:
            pk=binomial(k,p)
            mean=float(pk@fixed_values)
            fixed_signal_variance=float(pk@(fixed_values-mean)**2)*a*a
            mixed_probability=1-p**k-(1-p)**k
            fixed_noise_unit_variance=(k-ddof)/k**2*mixed_probability
            for n in cfg['supergroup_sizes']:
                un=u_values(n,k,ddof);pn=binomial(n,p)
                subgroup_mean=float(pn@un)*a
                subgroup_signal_variance=float(pn@(un-mean)**2)*a*a
                noise_by_count=np.zeros(n+1)
                successes=np.arange(1,n)
                noise_by_count[1:n]=un[1:n]**2*(1/successes+1/(n-successes))
                subgroup_noise_unit_variance=float(pn@noise_by_count)
                assert abs(subgroup_mean-a*mean)<2e-13
                for c in cfg['score_noise_scales']:
                    fixed_variance=fixed_signal_variance+c*c*fixed_noise_unit_variance
                    subgroup_variance=subgroup_signal_variance+c*c*subgroup_noise_unit_variance
                    disjoint_variance=fixed_variance/(n/k)
                    assert subgroup_variance<=disjoint_variance+2e-13
                    rows.append({'p':p,'ddof':ddof,'n':n,'c':c,'reference_k':k,
                                 'mean':subgroup_mean,'fixed8_mean':a*mean,
                                 'fixed8_signal_variance':fixed_signal_variance,
                                 'fixed8_noise_unit_variance':fixed_noise_unit_variance,
                                 'subgroup_signal_variance':subgroup_signal_variance,
                                 'subgroup_noise_unit_variance':subgroup_noise_unit_variance,
                                 'subgroup_total_variance':subgroup_variance,
                                 'matched_disjoint_variance':disjoint_variance,
                                 'variance_ratio':subgroup_variance/disjoint_variance,
                                 'generation_cost_both':n,'numerical_moments_only':True})
    assert all(hashlib.sha256((HERE/f).read_bytes()).hexdigest()==v for f,v in hashes.items())
    result={'status':'completed','protocol':cfg,'rows':rows,'source_hashes':hashes,
            'actual_generated_responses':0,'neural_training_performed':False}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'rows':len(rows),'balanced_n64':[{key:r[key] for key in ['ddof','c','variance_ratio']}
                     for r in rows if r['p']==.5 and r['n']==64]}))


if __name__=='__main__':main()
