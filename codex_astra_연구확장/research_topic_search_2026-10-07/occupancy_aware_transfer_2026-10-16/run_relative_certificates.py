"""Full MDP certificates for public continuous transition uncertainty classes."""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
from relative_core import nominal_radii,tree_envelope,relative_transfer,prepare_cover,two_tolerance_certificate

ROOT=Path(__file__).resolve().parent
SEARCH=ROOT.parent
sys.path.insert(0,str(SEARCH/'common_regret_certificate_2026-10-15'))
from run_certificate import load_models
sys.path.insert(0,str(SEARCH/'common_regret_learning_2026-10-16'))
from general_transfer import uniform_transfer_bound

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if (ROOT/'results.json').exists(): raise FileExistsError('Preserve recorded certificates')
    cfg=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    src=[ROOT/'relative_core.py',ROOT/'protocol.json',Path(__file__).resolve(),
         SEARCH/'common_regret_certificate_2026-10-15'/'certificate_core.py',
         SEARCH/'common_regret_certificate_2026-10-15'/'run_certificate.py',
         SEARCH/'common_regret_learning_2026-10-16'/'general_transfer.py',
         SEARCH/'reward_regret_learning_screen_2026-10-13'/'protocol_learning.json']
    hashes={str(p.relative_to(SEARCH)).replace('\\','/'):sha(p) for p in src}
    ell,h=cfg['correlation_interval']; cases=[]; start=time.perf_counter()
    for model in load_models():
        if model.name not in cfg['nominal_cases']: continue
        radii=nominal_radii(model); records=[]
        raw_sigma=float(np.sqrt(model.q@((model.raw-model.q@model.raw)**2)))
        for rho in cfg['relative_transition_radii']:
            lower=(1-rho)*model.transitions
            upper=np.minimum(1.,(1+rho)*model.transitions)
            envelope=tree_envelope(model,lower,upper)
            errors=relative_transfer(model,envelope,radii,ell,h)
            R=envelope['occupancy_upper_ratio']
            previous=uniform_transfer_bound(envelope['max_row_l1'],model.gamma,
                float(model.q.min()/R),raw_sigma/np.sqrt(R),float(np.ptp(model.raw)),ell,h)
            records.append(dict(relative_radius=rho,envelope=envelope,
                relative_transfer=errors,previous_additive_transfer=previous,levels=[]))
        for level in cfg['cover_levels']:
            active=[r for r in records if not r['levels'] or r['levels'][-1]['certified_excess']>cfg['target_same_eta_excess']]
            if not active: break
            cover=prepare_cover(model,ell,h,level['cube_resolution'],level['correlation_segments'])
            for r in active:
                ans=two_tolerance_certificate(model,cover,ell,h,cfg['eta'],r['relative_transfer'])
                r['levels'].append(ans)
                print(json.dumps(dict(case=model.name,rho=r['relative_radius'],
                    scenarios=ans['cover']['scenarios'],certified_excess=ans['certified_excess'],
                    transfer=r['relative_transfer']['common_regret_error'])),flush=True)
        for r in records:
            r['final']=r['levels'][-1]
            r['met_target']=bool(r['final']['certified_excess']<=cfg['target_same_eta_excess'])
        cases.append(dict(name=model.name,nominal_q=model.q.tolist(),nominal_sigma=raw_sigma,
            discount=model.gamma,nominal_radii=radii,classes=records,
            support_lp_calls=model.support_lp_calls))
    for p in src: assert sha(p)==hashes[str(p.relative_to(SEARCH)).replace('\\','/')]
    classes=[r for c in cases for r in c['classes']]
    output=dict(status='completed',date='2026-10-16',protocol=cfg,source_hashes=hashes,cases=cases,
        summary=dict(nominal_models=len(cases),continuous_model_classes=len(classes),
            met_target=sum(r['met_target'] for r in classes),
            maximum_certified_excess=max(r['final']['certified_excess'] for r in classes),
            maximum_true_policy_safety_upper=max(r['final']['true_policy_safety_upper'] for r in classes),
            ordinary_mdp_support_lp_calls=sum(c['support_lp_calls'] for c in cases),
            new_environment_observations=0,elapsed_seconds=time.perf_counter()-start),
        scope='Continuous public relative transition envelopes, all stationary policies. No data-acquisition claim; float64 with guards, no formal directed rounding.')
    (ROOT/'results.json').write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(output['summary']),flush=True)


if __name__=='__main__': main()
