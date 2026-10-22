"""Illustrative sufficient relative-CI sample counts; generates no observations."""
from pathlib import Path
import json
import math
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'common_regret_certificate_2026-10-15'))
from run_certificate import load_models


def sufficient_samples(positive_transition_floor,rho,coordinates,delta):
    if not (positive_transition_floor>0 and 0<rho<1 and coordinates>=1 and 0<delta<1):
        raise ValueError('Positive transition floor and valid confidence inputs required')
    epsilon=rho/(1+rho)
    n=math.ceil(3*math.log(2*coordinates/delta)/(positive_transition_floor*epsilon**2))
    return dict(public_positive_transition_floor=positive_transition_floor,
        relative_radius=rho,per_row_samples_sufficient=n,
        multiplicative_chernoff_epsilon=epsilon,simultaneous_delta=delta,
        coordinates_in_union=coordinates)


def main():
    cfg=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    rows=[]
    for model in load_models():
        if model.name not in cfg['nominal_cases']: continue
        for rho in cfg['relative_transition_radii']:
            # This floor holds on the declared public class. If this floor is
            # not public in a different learning problem, this design bound
            # is not available there. The fitted center would be empirical,
            # not necessarily the supplied center used by our certificates.
            p0=float((1-rho)*np.min(model.transitions))
            out=sufficient_samples(p0,rho,model.n*model.ns,.05)
            out.update(case=model.name,total_samples_sufficient=model.n*out['per_row_samples_sufficient'])
            rows.append(out)
    result=dict(status='computed',rows=rows,new_environment_observations=0,
        formula='N >= 3 log(2 J/delta)/(p0 [rho/(1+rho)]^2) per action row',
        proof='Union bound of two-sided multiplicative Chernoff; |phat-p|<=eps*p implies |p-phat|<=rho*phat.',
        scope='A conservative sufficient sampling design, not a necessary sample lower bound. No samples are generated, no learned envelope is claimed, and the empirical center need not equal the supplied nominal fixture.')
    (ROOT/'confidence_cost.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    for r in rows:
        if r['relative_radius']==.0001:
            print(json.dumps(r),flush=True)


if __name__=='__main__': main()
