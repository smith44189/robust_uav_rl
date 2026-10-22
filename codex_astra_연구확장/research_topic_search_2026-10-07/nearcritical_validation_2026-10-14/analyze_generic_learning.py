"""Reproduce population diagnosis and plot the frozen learning screen."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from finite_learning_core import geometry,max_ray,regret_policy,policy,occupancy,utilities,minimum_utility

HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text(encoding='utf-8'))
def sha(name):return hashlib.sha256((HERE/name).read_bytes()).hexdigest()


def main():
    fixture=read('generic_models.json');result=read('run_01/results.json');cfg=result['protocol']
    refs=read('run_01/true_comparator_enclosures.json');public={c['name']:c for c in fixture['contexts']}
    population=[]
    for case in fixture['cases']:
        c=public[case['context']]
        ctx=geometry(np.array(case['transition']),np.array(c['raw_proxy']),np.array(c['reference_policy']),np.array(c['initial_distribution']),cfg['gamma'])
        rr=refs[case['case']];grid=np.array(rr['grid']);vl=np.array(rr['V_lower']);vu=np.array(rr['V_upper'])
        methods={'population_max_ray':max_ray(ctx,cfg['ell']),
                 'population_scaled_ray':max_ray(ctx,cfg['ell'],cfg['eta']*.5)}
        for fraction in [.5,1.]:
            mu,_=regret_policy(ctx,grid,vl,cfg['ell'],cfg['eta']*fraction)
            methods[f'population_constrained_fraction{fraction}']=policy(mu,ctx['S'],ctx['A'])
        for method,pi in methods.items():
            mu=occupancy(ctx['P'],pi,ctx['rho'],ctx['gamma'])
            low,_=minimum_utility(ctx,mu,cfg['ell'],cfg['high']);val=utilities(ctx,mu,grid)[0]
            gu=float(max(vu-val))+rr['angle_grid_continuum_allowance']-rr['optimum_lower']
            gl=float(max(vl-val))-rr['optimum_upper']
            population.append({'case':case['case'],'defect':case['critical_defect_target'],'method':method,
                               'actual_safe':bool(low>=-cfg['eta']-2e-8),'gap_lower':gl,'gap_upper':gu,
                               'joint_sufficient':bool(low>=-cfg['eta']-2e-8 and gu<=cfg['performance_epsilon']),
                               'definite_performance_failure':bool(gl>cfg['performance_epsilon'])})
    original=read('population_diagnostic.json')
    assert len(population)==len(original['rows'])
    max_error=0.
    for fresh,old in zip(population,original['rows']):
        for key in fresh:
            if key in ['gap_lower','gap_upper']:
                max_error=max(max_error,abs(fresh[key]-old[key]));assert abs(fresh[key]-old[key])<1e-10
            else:assert fresh[key]==old[key]
    summaries=[]
    for regime in ['small_defect','large_positive_defect']:
        for m in cfg['row_budgets']:
            for method in cfg['methods']:
                rr=[r for r in result['rows'] if r['row_budget']==m and r['method']==method and
                    ((abs(r['critical_defect_target'])<.001)==(regime=='small_defect'))]
                summaries.append({'regime':regime,'row_budget':m,'method':method,'checkpoints':len(rr),
                                  'safe':sum(r['actual_safe'] for r in rr),
                                  'joint':sum(r['joint_sufficient_success'] for r in rr),
                                  'definite_performance_failures':sum(r['proven_numerical_suboptimality'] for r in rr),
                                  'performance_unresolved':sum(not r['sufficient_performance'] and not r['proven_numerical_suboptimality'] for r in rr)})
    timing=[]
    for p in sorted((HERE/'run_01/cases').glob('*.json')):
        timing.extend(x['diagnostics'] for x in json.loads(p.read_text())['learner_inputs'])
    analysis={'status':'completed','client_date':'2026-10-14','environment_queries':0,
              'population_diagnostic_reproduced':True,'maximum_reproduction_error':max_error,
              'groups':summaries,'population_groups':[
                  {'regime':regime,'method':method,'models':len(rr),
                   'safe':sum(r['actual_safe'] for r in rr),'joint':sum(r['joint_sufficient'] for r in rr),
                   'definite_performance_failures':sum(r['definite_performance_failure'] for r in rr)}
                  for regime in ['small_defect','large_positive_defect'] for method in methods
                  for rr in [[r for r in population if r['method']==method and
                             ((abs(r['defect'])<.001)==(regime=='small_defect'))]]],
              'median_pair_of_ray_policy_seconds':float(np.median([d['ray_pair_seconds'] for d in timing])),
              'median_two_constrained_solvers_including_value_grid_seconds':float(np.median([d['constrained_regret_seconds'] for d in timing])),
              'sources':{name:sha(name) for name in ['finite_learning_core.py','numerical_certificate.py','generic_models.json',
                                                     'run_01/results.json','population_diagnostic.json','analyze_generic_learning.py']}}
    target=HERE/'generic_analysis.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(analysis,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.2))
    colors=['#2c7fb8','#31a354','#e6550d']
    chosen=['estimated_max_ray','estimated_constrained_regret','estimated_constrained_regret_full']
    labels=['Maximum ray','Constrained regret (half eta)','Constrained regret (full eta)']
    for method,label,color in zip(chosen,labels,colors):
        rr=[r for r in summaries if r['regime']=='small_defect' and r['method']==method]
        axes[0].plot([r['row_budget'] for r in rr],[100*r['joint']/r['checkpoints'] for r in rr],'-o',label=label,color=color)
    axes[0].set_xscale('log');axes[0].set_ylim(0,105)
    axes[0].set_xlabel('Observed transitions per state-action row')
    axes[0].set_ylabel('Joint sufficient success (%)')
    axes[0].set_title('Critical defect -0.0001 / 0 / +0.0001\n96 case-seed checkpoints per budget')
    axes[0].legend(fontsize=8,loc='lower right');axes[0].grid(alpha=.2)
    allmethods=['estimated_max_ray','estimated_scaled_ray','estimated_constrained_regret','estimated_constrained_regret_full']
    names=['Max ray','Scaled ray','Regret\nhalf eta','Regret\nfull eta'];idx=np.arange(4)
    rr=[next(r for r in summaries if r['regime']=='large_positive_defect' and r['row_budget']==32768 and r['method']==method) for method in allmethods]
    axes[1].bar(idx-.18,[100*r['safe']/r['checkpoints'] for r in rr],.36,label='Actual safety',color='#bdbdbd')
    axes[1].bar(idx+.18,[100*r['joint']/r['checkpoints'] for r in rr],.36,label='Safety + sufficient performance',color='#3182bd')
    axes[1].set_xticks(idx,names);axes[1].set_ylim(0,105);axes[1].set_ylabel('Checkpoints (%)')
    axes[1].set_title('Critical defect +0.01, 32768 samples per row\n32 case-seed checkpoints')
    axes[1].legend(fontsize=8,loc='upper left',bbox_to_anchor=(0,-.18),ncol=2)
    fig.suptitle('Actual deployment, full policy comparator, continuum allowance included',fontsize=12)
    fig.tight_layout();fig.savefig(HERE/'generic_learning_comparison.png',dpi=170,bbox_inches='tight')
    fig.savefig(HERE/'generic_learning_comparison.pdf',bbox_inches='tight');plt.close(fig)
    print(json.dumps({'status':'completed','population_reproduction_error':max_error,
                      'ray_pair_median_seconds':analysis['median_pair_of_ray_policy_seconds'],
                      'two_regret_solvers_median_seconds':analysis['median_two_constrained_solvers_including_value_grid_seconds']}))


if __name__=='__main__':main()
