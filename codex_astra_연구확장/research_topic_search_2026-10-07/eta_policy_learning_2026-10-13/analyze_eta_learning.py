"""Analyze frozen data; population checks do not consume environment queries."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def main():
    source=HERE/'run_01/results.json'
    x=json.loads(source.read_text(encoding='utf8'))
    terminal=x['protocol']['checkpoints'][-1]
    summary={'actual_root_transitions':x['actual_generated_root_transitions'],
             'logical_method_charges':x['logical_shared_method_charges'],
             'planned_case_seed_runs':len(x['runwise']),
             'planned_checkpoints':len(x['rows']),
             'runwise_CI_coverage_count':sum(r['all_planned_intervals_cover'] for r in x['runwise']),
             'terminal_groups':[g for g in x['groups'] if g['n']==terminal],
             'all_budget_safety':{},'strong_baseline_comparison':{},
             'population_evaluation_is_not_an_online_stopping_rule':True,
             'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    for method in x['protocol']['methods']:
        unsafe=[{'case':r['case'],'seed':r['seed'],'n':r['n'],
                 'CI_contains_true_p':r['interval_covers_true_p_evaluation_only']}
                for r in x['rows'] for m in r['methods'] if m['method']==method
                and not m['eta_safety_satisfied_evaluation_only']]
        summary['all_budget_safety'][method]={
            'unsafe_checkpoint_count':len(unsafe),
            'runs_with_any_unsafe_checkpoint':sum(not r['all_checkpoints_safe_by_method'][method]
                                                for r in x['runwise']),
            'unsafe_details':unsafe}
    for kind in ['active_cap_half','boundary','positive']:
        cases=[c['id'] for c in x['protocol']['cases'] if c['kind']==kind]
        diffs=[];wins=ties=losses=0
        for r in x['rows']:
            if r['case'] not in cases:continue
            robust=next(m for m in r['methods'] if m['method']=='ci_minimax')
            point=next(m for m in r['methods'] if m['method']=='ci_safe_point_objective')
            diffs.append(abs(robust['u']-point['u']))
            delta=robust['true_robust_regret_evaluation_only']-point['true_robust_regret_evaluation_only']
            wins+=delta < -1e-10;losses+=delta > 1e-10;ties+=abs(delta)<=1e-10
        summary['strong_baseline_comparison'][kind]={
            'paired_checkpoints':len(diffs),'maximum_u_difference':max(diffs),
            'robust_regret_lower_count':int(wins),'robust_regret_higher_count':int(losses),
            'regret_tie_count':int(ties),
            'scope':'Pointwise true-model regret comparisons, not a significance test or universal preference.'}
    out=HERE/'analysis_01';out.mkdir(exist_ok=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(12.4,4.5),layout='constrained')
    methods=[('ci_minimax','CI minimax','#255d8e','-'),
             ('ci_safe_point_objective','CI-safe point objective','#3b8f6b','--'),
             ('point_tightening_sharp','Sharp global tightening','#c1752c','-'),
             ('point_tightening_global','Original global tightening','#888888',':')]
    for ax,eta in zip(axes,[.0005,.001,.0025]):
        for method,label,color,linestyle in methods:
            gg=sorted([g for g in x['groups'] if g['case']==f'active_cap_half_eta{eta:g}'
                       and g['method']==method],key=lambda g:g['n'])
            ax.plot([g['n'] for g in gg],[g['joint_success_count']/g['seeds'] for g in gg],
                    color=color,ls=linestyle,marker='o',ms=4,lw=2,label=label)
        ax.set_xscale('log',base=2)
        ax.set_xticks([256,4096,65536,1048576],['256','4,096','65,536','1,048,576'])
        ax.tick_params(axis='x',labelrotation=30)
        ax.set(ylim=(-.03,1.06),xlabel='Root transition observations',title=f'Allowed safety loss eta = {eta:g}')
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Safety and performance success fraction (64 seeds)')
    axes[0].legend(fontsize=7,loc='upper left')
    fig.suptitle('Active safety constraint: the two CI policies coincide\n'
                 'Performance tolerance = 0.005; bounded [0,1] true-reward model',fontsize=11)
    fig.text(.5,-.10,'All runs use the full budget. Success uses true-model evaluation only.\n'
             'One early checkpoint safety violation is retained in the full report.',ha='center',fontsize=9)
    for ext in ['png','pdf']:
        fig.savefig(out/f'active_margin_learning.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    print(json.dumps({k:summary[k] for k in ['actual_root_transitions','planned_case_seed_runs',
                                          'runwise_CI_coverage_count','strong_baseline_comparison']},indent=2))


if __name__=='__main__':main()
