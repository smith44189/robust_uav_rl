"""Analyze the frozen fixed-budget screen with paired simultaneous intervals."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.stats import t
import run_learning_screen as m

HERE=Path(__file__).resolve().parent


def main():
    cfg=json.loads((HERE/'protocol_learning.json').read_text(encoding='utf-8'))
    data=json.loads((HERE/'run_01/results.json').read_text(encoding='utf-8'))
    out=HERE/'analysis_01'
    out.mkdir(exist_ok=False)
    rows=data['rows']
    expected=len(cfg['cases'])*cfg['seeds']*len(cfg['methods'])*len(cfg['budgets'])
    assert len(rows)==expected
    budgets=np.asarray(cfg['budgets']);log=np.log(budgets)
    aucs={};groups=[];per_seed=[]
    for case in [c['name'] for c in cfg['cases']]:
        for method in cfg['methods']:
            rr=[r for r in rows if r['case']==case and r['method']==method]
            order=sorted(rr,key=lambda r:(r['seed'],r['budget']))
            assert len(order)==cfg['seeds']*len(budgets)
            losses=np.asarray([r['excess_regret'] for r in order]).reshape(cfg['seeds'],len(budgets))
            values=np.trapz(losses,x=log,axis=1)/(log[-1]-log[0])
            aucs[case,method]=values
            final=[r for r in order if r['budget']==budgets[-1]]
            groups.append({'case':case,'method':method,'mean_primary':float(values.mean()),
                           'sd_primary':float(values.std(ddof=1)),'mean_excess_by_budget':losses.mean(axis=0).tolist(),
                           'sd_excess_by_budget':losses.std(axis=0,ddof=1).tolist(),
                           'mean_final_counts':np.mean([r['counts'] for r in final],axis=0).tolist(),
                           'mean_final_model_evaluations':float(np.mean([r['model_evaluations_so_far'] for r in final])),
                           'mean_final_wall_seconds_shared_sampler':float(np.mean([r['wall_seconds_so_far_shared_sampler'] for r in final])),
                           'final_optimal_selection_fraction':float(np.mean([r['selected_menu_optimal'] for r in final])),
                           'final_mean_q_l1_error':float(np.mean([r['q_l1_error'] for r in final])),
                           'final_mean_maximum_endpoint_utility_error':float(np.mean([r['maximum_endpoint_utility_error'] for r in final]))})
            for seed,value in zip(range(cfg['seeds']),values):
                per_seed.append({'case':case,'method':method,'seed':cfg['seed_base']+seed,'primary':float(value)})
    baselines=['uniform_plugin','model_variance_plugin','value_sensitive_plugin']
    comparisons=[]
    family_size=len(cfg['cases'])*len(baselines)
    critical=float(t.ppf(1-.05/(2*family_size),cfg['seeds']-1))
    for case in [c['name'] for c in cfg['cases']]:
        for baseline in baselines:
            difference=aucs[case,baseline]-aucs[case,'decision_sensitive_plugin']
            mean=float(difference.mean());se=float(difference.std(ddof=1)/np.sqrt(len(difference)))
            comparisons.append({'case':case,'baseline':baseline,'candidate':'decision_sensitive_plugin',
                                'positive_means_candidate_better':True,'paired_mean_gain':mean,
                                'simultaneous95_lower':mean-critical*se,'simultaneous95_upper':mean+critical*se,
                                'candidate_meets_margin_and_lower_positive':bool(mean>=cfg['practical_margin'] and mean-critical*se>0),
                                'noninferiority_margin_lower_pass':bool(mean-critical*se>-cfg['practical_margin'])})
    successes=[]
    for case in [c['name'] for c in cfg['cases']]:
        comp=[r for r in comparisons if r['case']==case]
        if all(r['candidate_meets_margin_and_lower_positive'] for r in comp):successes.append(case)
    no_harm=all(r['noninferiority_margin_lower_pass'] for r in comparisons)
    pass_gate=len(successes)>=2 and no_harm
    # Uniform dense and endpoint arms use precisely the same observations.
    uniform={(r['case'],r['seed'],r['budget']):r for r in rows if r['method']=='uniform_plugin'}
    dense=[r for r in rows if r['method']=='dense_uniform_plugin']
    assert all(r['counts']==uniform[r['case'],r['seed'],r['budget']]['counts'] for r in dense)
    maximum_dense_policy_loss_difference=max(abs(r['true_continuum_regret']-uniform[r['case'],r['seed'],r['budget']]['true_continuum_regret']) for r in dense)
    preflight=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(HERE.glob('preflight_results*.json'))]
    summary={'status':'completed','primary':'normalized log-budget AUC of true continuum regret excess within the common125-policy menu',
             'groups':groups,'comparisons':comparisons,'critical_t':critical,'family_size':family_size,
             'performance_gate_passed':pass_gate,'qualifying_cases':successes,'noninferiority_all_cases_passed':no_harm,
             'dense_uniform_data_equal':True,'maximum_true_regret_difference_dense_vs_endpoint_uniform':maximum_dense_policy_loss_difference,
             'sample_cost':{'main_unique_generated_transitions':data['unique_generated_transitions'],
                            'main_logical_final_arm_transition_charges':data['logical_transition_charges_final_arms'],
                            'preflight_unique_generated_transitions':sum(r['additional_unique_generated_transitions'] for r in preflight),
                            'preflight_logical_final_arm_transition_charges':sum(r['additional_logical_final_arm_charges'] for r in preflight),
                            'complete_known_physical_transition_count':data['unique_generated_transitions']+sum(r['additional_unique_generated_transitions'] for r in preflight),
                            'complete_known_logical_final_arm_transition_charges':data['logical_transition_charges_final_arms']+sum(r['additional_logical_final_arm_charges'] for r in preflight)},
             'runtime_main_seconds':data['runtime_seconds'],
             'limitations':['Four hand-specified small MDPs, not external benchmark generalization.',
                            'The learning target and its benchmarks are restricted to a125-policy menu; full-occupancy reference is a separate oracle.',
                            'Fixed-budget heuristic: no valid adaptive stopping or instance-optimality guarantee.',
                            'Wall timings reuse shared sampler prefixes and are order-dependent descriptive values, not a standalone simulator-speedup experiment. Full-menu endpoint_model call counts do not include the arithmetic cost of a dense129-r evaluation.',
                            't intervals describe this paired screen; they are not finite-sample distribution-free confidence bounds.',
                            'Even performance-gate success does not establish novelty; closest PERP/KLB principles remain a separate gate.'],
             'source_hashes':{name:m.sha(HERE/name) for name in ['protocol_learning.json','run_learning_screen.py','analyze_learning_screen.py']}}
    m.write(out/'summary.json',summary)
    m.write(out/'per_seed_primary.json',per_seed)
    print(json.dumps({'performance_gate_passed':pass_gate,'qualifying_cases':successes,'no_harm':no_harm,
                      'groups':[{'case':g['case'],'method':g['method'],'mean_primary':g['mean_primary']} for g in groups],
                      'comparisons':comparisons,'sample_cost':summary['sample_cost']},indent=2),flush=True)


if __name__=='__main__':main()
