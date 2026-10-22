"""Pre-draw design checks use rounded EXPECTED counts, not observations."""
from pathlib import Path
import concurrent.futures
import hashlib,json,time
import numpy as np
import calibration_core as c

HERE=Path(__file__).resolve().parent


def job(item):
    width,theta,phi,m=item
    cfg={'phi_prior_halfwidth':width,'alpha_per_checkpoint':.0125,
         'correlation_grid_points':129,'theta_cells':6,'phi_cells':2,
         'candidate_budget_fractions':[.1,.25,.5,.75,.9,1,1.1],
         'eta':.003,'performance_epsilon':.02}
    probabilities=c.model(theta,phi).reshape(4,2)
    next1=np.rint(m*probabilities[:,1]).astype(int)
    counts=np.c_[m-next1,next1]
    begin=time.perf_counter();_,info=c.infer(counts,cfg)
    return {'prior_phi_halfwidth':width,'theta_evaluation_only':theta,'phi_evaluation_only':phi,
            'expected_row_count':m,'mock_counts':counts.tolist(),'confidence':info['confidence'],
            'selected':info['bank'][info['selected_index']]['name'],
            'bank':[{k:p[k] for k in ['name','fraction']}|{'certificate':p['certificate']} for p in info['bank']],
            'seconds':time.perf_counter()-begin}


def main():
    tasks=[(.0003,-.08,.0003,32768),(.0003,-.08,.0003,262144),
           (.006,.08,-.004,1048576),(.006,-.08,.004,1048576)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(job,tasks))
    out={'status':'completed','population_only_rounded_expected_counts':True,
         'environment_observations_generated':0,'no_random_draws':True,'rows':rows,
         'source_sha256':{p:hashlib.sha256((HERE/p).read_bytes()).hexdigest()
                           for p in ['calibration_core.py','calibration_interval_helpers.py','population_preflight.py']}}
    (HERE/'population_preflight.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps([{'width':r['prior_phi_halfwidth'],'theta':r['theta_evaluation_only'],
                       'phi':r['phi_evaluation_only'],'m':r['expected_row_count'],'selected':r['selected'],
                       'joint':next(p['certificate']['joint_certified'] for p in r['bank'] if p['name']==r['selected']),
                       'bank_summary':[{k:p['certificate'][k] for k in ['safety_lower','regret_excess_upper','joint_certified']}|{'name':p['name']} for p in r['bank']]} for r in rows],indent=2))


if __name__=='__main__':main()
