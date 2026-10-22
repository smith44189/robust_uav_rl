"""Sequential fresh-sampler timing and exact replay; not a new performance test."""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
import run_learning_screen as m

HERE=Path(__file__).resolve().parent


def main():
    out=HERE/'timing_replay_results.json'
    if out.exists():raise FileExistsError('Preserve the prior timing result')
    cfg=json.loads((HERE/'protocol_learning.json').read_text(encoding='utf-8'))
    main=json.loads((HERE/'run_01/results.json').read_text(encoding='utf-8'))
    lookup={(r['case'],r['method'],r['seed'],r['budget']):r for r in main['rows']}
    hashes={name:m.sha(HERE/name) for name in ['run_learning_screen.py','protocol_learning.json','run_01/results.json','timing_replay.py']}
    records=[];physical=0;checks=0
    for public,p,truth in m.create_cases(cfg):
        for offset in range(8):
            methods=cfg['methods'][offset%5:]+cfg['methods'][:offset%5]
            for method in methods:
                seed=cfg['seed_base']+offset
                start=time.perf_counter()
                streams=m.Streams(p,seed,max(cfg['budgets']))
                rows=m.run_arm(streams,public,truth,method,seed,cfg)
                seconds=time.perf_counter()-start
                generated=int(streams.generated.sum())
                assert generated==max(cfg['budgets'])
                for row in rows:
                    old=lookup[public['name'],method,seed,row['budget']]
                    assert row['counts']==old['counts']
                    assert row['selected_policy_index']==old['selected_policy_index']
                    assert abs(row['excess_regret']-old['excess_regret'])<1e-12
                    checks+=3
                physical+=generated
                records.append({'case':public['name'],'method':method,'seed':seed,'wall_seconds':seconds,
                                'actual_regenerated_transitions':generated,
                                'full_menu_endpoint_model_calls':rows[-1]['model_evaluations_so_far']})
    groups=[]
    for method in cfg['methods']:
        r=[x for x in records if x['method']==method]
        groups.append({'method':method,'replays':len(r),'median_wall_seconds':float(np.median([x['wall_seconds'] for x in r])),
                       'mean_wall_seconds':float(np.mean([x['wall_seconds'] for x in r])),
                       'mean_full_menu_endpoint_model_calls':float(np.mean([x['full_menu_endpoint_model_calls'] for x in r]))})
    assert all(m.sha(HERE/name)==digest for name,digest in hashes.items())
    result={'status':'passed','replays':len(records),'source_and_input_hashes':hashes,'groups':groups,'rows':records,
            'replay_checks':checks,'additional_actual_generated_transitions':physical,
            'additional_logical_final_arm_transition_charges':physical,
            'no_shared_sampler_across_arms':True,'method_order_balanced':True,
            'scope':'8 existing main seeds times4 cases times5 methods, run sequentially with fresh sampler. Includes allocations, model computations, sampling and fixed checkpoints. Wall timing in this tiny generative simulator does not predict expensive environment runtime. This is exact replay/timing, not independent statistical confirmation.'}
    m.write(out,result)
    print(json.dumps({'groups':groups,'additional_actual_generated_transitions':physical,'replay_checks':checks},indent=2),flush=True)


if __name__=='__main__':main()
