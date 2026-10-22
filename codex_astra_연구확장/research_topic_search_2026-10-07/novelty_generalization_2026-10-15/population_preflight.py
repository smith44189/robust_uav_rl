"""Expected-count preflight. No random sampling or environment queries."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import time
import numpy as np
import multidim_core as c

HERE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def job(payload):
    parameters,m,cfg=payload
    counts=[]
    for base,t in zip([.2,.8],parameters):
        n=int(round(m*(base+t)));counts.append([m-n,n])
    _,info=c.infer(counts,cfg)
    selected=info['bank'][info['selected_index']]
    scenario=next(item for item in info['bank'] if item['name']=='scenario_robust')
    return {'evaluation_parameters':parameters,'expected_counts_rounded_not_observations':counts,
            'per_row_budget':m,'selected':selected['name'],
            'selected_certificate':selected['certificate'],
            'scenario_certificate':scenario['certificate'],
            'confidence':info['confidence'],'cells':len(info['cells']),
            'estimated_q':info['estimated_q'],'estimated_critical':info['estimated_critical'],
            'seconds':info['seconds']}


def main():
    cfg=json.loads((HERE/'protocol_multidim_draft.json').read_text(encoding='utf-8'))
    begin=time.perf_counter()
    parameters=cfg['private_parameters_sampling_evaluation_only']
    payloads=[(p,1048576,cfg['learner']) for p in parameters]
    payloads.append(([0.,0.],262144,cfg['learner']))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(job,payloads))
    result={'date':'2026-10-15','status':'completed','no_random_draws':True,
            'environment_observations_generated':0,'rows':rows,
            'configuration':cfg,'seconds':time.perf_counter()-begin,
            'source_sha256':{name:sha(HERE/name) for name in ['multidim_core.py','multidim_interval.py','population_preflight.py','protocol_multidim_draft.json']}}
    (HERE/'population_preflight.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    summary=[]
    for row in rows:
        summary.append({'parameters':row['evaluation_parameters'],'per_row_budget':row['per_row_budget'],
                        'selected':row['selected'],'selected_joint':row['selected_certificate']['joint_certified'],
                        'selected_excess_upper':row['selected_certificate']['regret_excess_upper'],
                        'scenario_joint':row['scenario_certificate']['joint_certified'],
                        'scenario_excess_upper':row['scenario_certificate']['regret_excess_upper']})
    print(json.dumps({'rows':summary,'seconds':result['seconds']},indent=2),flush=True)


if __name__=='__main__':main()
