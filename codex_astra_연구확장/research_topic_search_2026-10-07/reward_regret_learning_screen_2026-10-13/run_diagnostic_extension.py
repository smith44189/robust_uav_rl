"""Explicit exploratory harder-menu check; original confirmatory run untouched."""
from __future__ import annotations
import concurrent.futures
import json
from pathlib import Path
import time
import numpy as np
import run_learning_screen as m

HERE=Path(__file__).resolve().parent


def main():
    path=HERE/'protocol_diagnostic_02.json'
    cfg=json.loads(path.read_text(encoding='utf-8'))
    out=HERE/'diagnostic_02';out.mkdir(exist_ok=False)
    inputs={name:m.sha(HERE/name) for name in ['protocol_learning.json','protocol_diagnostic_02.json','run_learning_screen.py','run_diagnostic_extension.py']}
    cases=m.create_cases(cfg)
    references=[{'case':public['name'],'true_menu_optimum':truth['optimum'],'true_regrets':truth['regrets'].tolist(),
                 'policy_menu_size':len(public['menu']),'true_ref_occupancy':truth['model']['ref'].tolist()}
                for public,p,truth in cases]
    m.write(out/'references.json',references)
    m.write(out/'provenance.json',{'source_hashes':inputs,'exploratory_extension':True,
                                 'main_gate_not_replaced':True,'policy_menu_size':len(cases[0][0]['menu']),
                                 'no_hyperparameter_tuning':True})
    started=time.perf_counter();all_results=[]
    payloads=[(cfg,public,p,truth,cfg['seed_base']+seed,str(out)) for public,p,truth in cases for seed in range(cfg['seeds'])]
    m.write(out/'status.json',{'status':'running','completed':0,'total':len(payloads)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
        futures=[pool.submit(m.job,item) for item in payloads]
        for future in concurrent.futures.as_completed(futures):
            all_results.append(future.result())
            if len(all_results)%8==0:
                status={'status':'running','completed':len(all_results),'total':len(payloads),'elapsed_seconds':time.perf_counter()-started}
                m.write(out/'status.json',status);print(json.dumps(status),flush=True)
    rows=sorted([r for result in all_results for r in result['rows']],key=lambda r:(r['case'],r['method'],r['seed'],r['budget']))
    groups=[];aucs={};log=np.log(cfg['budgets'])
    for public,p,truth in cases:
        for method in cfg['methods']:
            rr=[r for r in rows if r['case']==public['name'] and r['method']==method]
            losses=np.asarray([r['excess_regret'] for r in rr]).reshape(cfg['seeds'],len(cfg['budgets']))
            auc=np.trapz(losses,x=log,axis=1)/(log[-1]-log[0])
            aucs[public['name'],method]=auc
            groups.append({'case':public['name'],'method':method,'mean_primary':float(auc.mean()),
                           'mean_excess_by_budget':losses.mean(0).tolist(),'sd_excess_by_budget':losses.std(0,ddof=1).tolist()})
    comparisons=[]
    from scipy.stats import t
    critical=float(t.ppf(1-.05/(2*len(cases)*3),cfg['seeds']-1))
    for public,p,truth in cases:
        for baseline in ['uniform_plugin','model_variance_plugin','value_sensitive_plugin']:
            diff=aucs[public['name'],baseline]-aucs[public['name'],'decision_sensitive_plugin']
            mean=float(diff.mean());se=float(diff.std(ddof=1)/np.sqrt(len(diff)))
            comparisons.append({'case':public['name'],'baseline':baseline,'paired_mean_gain':mean,
                                'simultaneous95_lower':mean-critical*se,'simultaneous95_upper':mean+critical*se})
    assert all(m.sha(HERE/name)==digest for name,digest in inputs.items())
    result={'status':'completed','exploratory_not_main_gate':True,'protocol':cfg,'rows':rows,'groups':groups,'comparisons':comparisons,
            'unique_generated_transitions':sum(r['unique_generated_transitions'] for r in all_results),
            'logical_transition_charges_final_arms':sum(r['logical_transition_charges_final_arms'] for r in all_results),
            'runtime_seconds':time.perf_counter()-started,'source_hashes_unchanged':True}
    m.write(out/'results.json',result)
    m.write(out/'status.json',{'status':'completed','completed':len(payloads),'total':len(payloads),'elapsed_seconds':result['runtime_seconds']})
    print(json.dumps({'groups':groups,'comparisons':comparisons,'unique_generated_transitions':result['unique_generated_transitions'],'runtime_seconds':result['runtime_seconds']},indent=2),flush=True)


if __name__=='__main__':main()
