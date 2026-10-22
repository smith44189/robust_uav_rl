"""No-draw design check using rounded EXPECTED Bernoulli counts."""
from pathlib import Path
import concurrent.futures
import hashlib,json,time
import varying_q_core as c

HERE=Path(__file__).resolve().parent
CONFIG={'alpha_per_checkpoint':.0125,'parameter_lower':-.03,'parameter_upper':.03,
        'eta':.003,'performance_epsilon':.02,'correlation_grid_points':129,'model_cells':32,
        'candidate_budget_fractions':[.1,.25,.5,.75,.9,.95,1,1.1],
        'scenario_models':5,'scenario_correlation_points':33,'scenario_safety_fraction':.95}


def job(pair):
    t,m=pair;n=round((.2+t)*m);counts=[m-n,n];start=time.perf_counter()
    _,info=c.infer(counts,CONFIG)
    return {'t_evaluation_only':t,'expected_row_samples':m,'mock_counts':counts,
            'confidence':info['confidence'],'estimated_q':info['estimated_q'],
            'selected':info['bank'][info['selected_index']]['name'],
            'bank':[{'name':x['name'],'certificate':x['certificate']} for x in info['bank']],
            'seconds':time.perf_counter()-start}


def main():
    tasks=[(-.025,262144),(-.025,1048576),(0.,262144),(.025,32768)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(job,tasks))
    out={'date':'2026-10-15','status':'completed','no_random_draws':True,
         'population_only_expected_counts_not_actual_observations':True,'environment_observations_generated':0,
         'configuration':CONFIG,'rows':rows,'source_sha256':{p:hashlib.sha256((HERE/p).read_bytes()).hexdigest()
             for p in ['varying_q_core.py','interval_utilities.py','population_preflight.py']}}
    (HERE/'population_preflight.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps([{'t':r['t_evaluation_only'],'m':r['expected_row_samples'],'selected':r['selected'],
                       'bank':[{'name':x['name'],'safety':x['certificate']['safety_lower'],
                                'excess':x['certificate']['regret_excess_upper'],
                                'joint':x['certificate']['joint_certified']} for x in r['bank']]} for r in rows],indent=2))


if __name__=='__main__':main()
