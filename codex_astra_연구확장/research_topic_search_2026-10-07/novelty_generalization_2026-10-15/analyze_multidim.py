"""Aggregate frozen two-row observations and plot population geometry/stops."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    result=json.loads((HERE/'run_01/results.json').read_text(encoding='utf-8'))
    assert result['status']=='completed'
    cfg=result['protocol'];methods=['scenario_robust','certified_selection']
    per_case=[]
    for index,parameters in enumerate(cfg['private_parameters_sampling_evaluation_only']):
        stops=[item for item in result['stops'] if item['case_index']==index]
        groups={}
        for method in methods:
            items=[item['first_stops'][method] for item in stops]
            groups[method]={
                'runs':len(items),'certified':sum(item['certified'] for item in items),
                'censored':sum(item['censored'] for item in items),
                'own_stop_total_cost_counts':dict(sorted(Counter(str(item['output']['total_row_observation_cost']) for item in items).items(),key=lambda pair:int(pair[0]))),
                'actual_safe':sum(item['output']['actual_safe'] for item in items),
                'population_joint_sufficient_success':sum(item['output']['population_joint_sufficient_success'] for item in items),
                'charged_row_observations':sum(item['output']['total_row_observation_cost'] for item in items),
            }
        key=','.join(f'{x:g}' for x in parameters)
        per_case.append({'case_index':index,'label':chr(65+index),'parameters':parameters,
                         'methods':groups,'true_q_evaluation_only':result['true_q_evaluation_only'][key]})
    coverage=[]
    for stop in result['stops']:
        rows=[row for row in result['rows'] if row['case_index']==stop['case_index'] and row['seed']==stop['seed'] and row['method']=='certified_selection']
        misses=[row['per_row_budget'] for row in rows if not row['observed_model_confidence_covered']]
        coverage.append({'case_index':stop['case_index'],'seed':stop['seed'],'all_checkpoints_covered':not misses,'missed_checkpoint_budgets':misses})
    own_groups={}
    for method in methods:
        items=[stop['first_stops'][method] for stop in result['stops']]
        own_groups[method]={**result['method_own_first_stops'][method],
                            'actual_safe':sum(item['output']['actual_safe'] for item in items),
                            'definite_performance_failure':sum(item['output']['definite_performance_failure'] for item in items)}
    summary={'date':'2026-10-15','status':'completed','result_sha256':sha(HERE/'run_01/results.json'),
             'analysis_source_sha256':sha(__file__),'runs':len(result['stops']),
             'actual_unique_row_observations':result['actual_unique_row_observations'],
             'known_rows_observation_cost':0,'unknown_rows':2,'per_case':per_case,
             'own_first_stop_groups':own_groups,'common_final_prefix_groups':result['groups_common_physical_prefix'],
             'coverage':coverage,'all_checkpoint_coverage_runs':sum(row['all_checkpoints_covered'] for row in coverage),
             'checkpoints':len([row for row in result['rows'] if row['method']=='certified_selection']),
             'model_cells_per_checkpoint':cfg['learner']['cells_per_axis']**2,
             'selection_includes_scenario_and_stop_order_is_structural':True,
             'baseline_cost_superiority_as_new_principle_established':False,
             'publication_novelty_established_by_experiment':False,
             'new_environment_observations_in_analysis':0}
    (HERE/'analysis_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

    # Population geometry: these closed-form calculations do not generate data.
    axis=np.linspace(-.03,.03,161);t0,t1=np.meshgrid(axis,axis)
    d=(.34+.4*t0)/(.68+.4*t0-.4*t1)
    q=np.stack([(1-d)/2,(1-d)/2,d/2,d/2],axis=-1)
    raw=np.array([8.,-34.,34.,-8.])/np.sqrt(610.)
    p=np.stack([.2+t0,np.full_like(t0,.4),np.full_like(t0,.6),.8+t1],axis=-1)
    h=np.array([0.,0.,1.,1.])-.8*p-.1
    sigma=np.sqrt(np.sum(q*raw**2,axis=-1)-np.sum(q*raw,axis=-1)**2)
    critical=abs(np.sum(q*raw*h,axis=-1))/(sigma*np.sqrt(np.sum(q*h*h,axis=-1)))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(15.6,4.9),gridspec_kw={'width_ratios':[1,1,1.2]})
    for ax,field,title,cmap in [(axes[0],d,'Reference state-1 occupancy q(s=1)','viridis'),(axes[1],critical,'Model-dependent critical correlation s(P)','magma')]:
        pic=ax.pcolormesh(t0,t1,field,shading='auto',cmap=cmap,rasterized=True)
        fig.colorbar(pic,ax=ax,pad=.02,fraction=.046)
        ax.set_xlabel('Unknown transition parameter t0');ax.set_ylabel('Unknown transition parameter t1')
        ax.set_title(title,fontsize=11)
        for case in per_case:
            x,y=case['parameters'];ax.plot(x,y,'o',mfc='white',mec='black',ms=6)
            ax.annotate(case['label'],(x,y),xytext=(4,4),textcoords='offset points',color='white',fontweight='bold',fontsize=10)
    axes[1].contour(t0,t1,critical,levels=[1/np.sqrt(2)],colors=['cyan'],linewidths=1)
    axes[1].set_title('Critical correlation s(P); cyan: s = ell',fontsize=11)
    colors={'scenario_robust':'#d97706','certified_selection':'#2b6cb0'}
    for case in per_case:
        runs=[item for item in result['stops'] if item['case_index']==case['case_index']]
        for shift,method in [(-.13,'scenario_robust'),(.13,'certified_selection')]:
            for j,run in enumerate(runs):
                item=run['first_stops'][method]
                axes[2].scatter(case['case_index']+shift+(j-1.5)*.035,item['output']['total_row_observation_cost'],
                                color=colors[method],marker='o' if item['certified'] else 'x',s=42,zorder=3)
    axes[2].set_yscale('log',base=2)
    budgets=[2*m for m in cfg['per_unknown_row_budgets']]
    axes[2].set_yticks(budgets,[f'{m:,}' for m in budgets]);axes[2].set_ylim(budgets[0]/1.8,budgets[-1]*1.8)
    axes[2].set_xticks([case['case_index'] for case in per_case],[case['label'] for case in per_case])
    axes[2].set_xlabel('Evaluation case (four seeds per case)')
    axes[2].set_ylabel('Total observations at own stop or cap')
    axes[2].set_title('Distinct first certificate times; x means censored',fontsize=11)
    axes[2].grid(axis='y',alpha=.2)
    axes[2].legend(handles=[Line2D([],[],marker='o',ls='',color=colors[m],label=label) for m,label in [('scenario_robust','Scenario robust'),('certified_selection','Certified selection')]],frameon=False,fontsize=9,loc='lower left')
    fig.suptitle('Two independently unknown transition rows: changing q and safety geometry',fontsize=14,y=.99)
    fig.text(.5,.02,'Both methods use identical observed budgets here. Two scenario outputs remain uncertified at the cap.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.94])
    fig.savefig(HERE/'multidim_results.png',dpi=170);fig.savefig(HERE/'multidim_results.svg');plt.close(fig)
    print(json.dumps({'runs':summary['runs'],'actual_observations':summary['actual_unique_row_observations'],'coverage_runs':summary['all_checkpoint_coverage_runs'],'own_stops':own_groups,'common_final':summary['common_final_prefix_groups']},indent=2))


if __name__=='__main__':main()
