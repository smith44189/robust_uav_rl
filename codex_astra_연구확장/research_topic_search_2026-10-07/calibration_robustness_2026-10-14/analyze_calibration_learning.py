"""Matched-prefix outcomes, including invalid misspecified certificate claims."""
from pathlib import Path
import collections
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def main():
    source=HERE/'run_01/results.json';r=json.loads(source.read_text(encoding='utf-8'))
    final=r['final_rows'];selected=[x for x in final if x['method']=='joint_model_certified']
    by_condition=[]
    for arm in r['protocol']['arms']:
        for phi in arm['private_phis_sampling_evaluation_only']:
            rr=[x for x in final if x['arm']==arm['name'] and x['phi_evaluation_only']==phi]
            ss=[x for x in r['stops'] if x['arm']==arm['name'] and x['phi']==phi]
            by_condition.append({'arm':arm['name'],'phi_evaluation_only':phi,
                                 'actual_stop_counts':dict(collections.Counter(str(x['final_row_budget']) for x in ss)),
                                 'actual_queries':sum(x['actual_generated_transitions'] for x in ss),
                                 'methods':[{'method':m,'runs':sum(x['method']==m for x in rr),
                                             'actual_safe':sum(x['actual_safe'] for x in rr if x['method']==m),
                                             'valid_finite_joint_certified':sum(x['valid_finite_joint_certified'] for x in rr if x['method']==m),
                                             'claimed_joint':sum(x['claimed_joint_certificate'] for x in rr if x['method']==m),
                                             'false_claim_safety_failures':sum(x['claimed_joint_certificate'] and not x['actual_safe'] for x in rr if x['method']==m),
                                             'population_joint_sufficient_success':sum(x['population_joint_sufficient_success'] for x in rr if x['method']==m),
                                             'definite_performance_failure':sum(x['definite_performance_failure'] for x in rr if x['method']==m)} for m in r['protocol']['methods']]})
    summary={'status':'completed','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
             'final_groups':r['final_groups'],'by_condition':by_condition,
             'stop_counts_by_arm':{a['name']:dict(collections.Counter(str(x['final_row_budget']) for x in r['stops'] if x['arm']==a['name'])) for a in r['protocol']['arms']},
             'selected_candidates_by_arm':{a['name']:dict(collections.Counter(x['selected_candidate_name'] for x in selected if x['arm']==a['name'])) for a in r['protocol']['arms']},
             'actual_queries_by_arm':{a['name']:sum(x['actual_generated_transitions'] for x in r['stops'] if x['arm']==a['name']) for a in r['protocol']['arms']},
             'actual_unique_transitions':r['actual_unique_transitions'],
             'observed_checkpoint_count':len([x for x in r['rows'] if x['method']=='joint_model_certified']),
             'all_observed_rectangle_coverage_failures':sum(not x['model_rectangle_observed_covered'] for x in r['rows'] if x['method']=='joint_model_certified'),
             'valid_claimed_joint_safety_failures':sum(x['valid_finite_joint_certified'] and not x['actual_safe'] for x in r['rows']),
             'full_budget_noncertification_is_not_impossibility':True,
             'no_sample_advantage_over_half_baseline_claimed':True,
             'no_joint95percent_over_all48runs':True,
             'old_phi0_method_correctly_specified_only_at_phi0':True,
             'normalized_eta':.003,'normalized_epsilon':.02,'bounded_scale':.2,
             'real_eta':.0006,'real_epsilon':.004,'additional_environment_queries':0}
    (HERE/'analysis_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    fig,axs=plt.subplots(1,3,figsize=(13.6,4.3),gridspec_kw={'width_ratios':[1.05,1,1]})
    shown=['joint_model_half','joint_model_full','joint_model_certified'];labels=['Half budget','Full budget','Certified selection']
    y=np.arange(3)
    for offset,arm,color in [(-.18,'tight','#2563eb'),(.18,'wide','#b45309')]:
        counts=[next(x['valid_finite_joint_certified'] for x in r['final_groups'] if x['arm']==arm and x['method']==m) for m in shown]
        axs[0].barh(y+offset,counts,height=.3,label=arm.title()+' prior',color=color)
        for yi,count in zip(y+offset,counts):axs[0].text(count+.45,yi,str(count),va='center',fontsize=9)
    axs[0].set(yticks=y,yticklabels=labels,xlim=(0,28),xlabel='Valid joint certificates / 24 runs',title='Same acquired prefix within each run')
    axs[0].legend(fontsize=8,loc='center right');axs[0].grid(axis='x',alpha=.18)
    for ax,arm in zip(axs[1:],['tight','wide']):
        for method,label,color,marker in [('joint_model_certified','Joint model selection','#15803d','s'),
                                           ('misspecified_certified','Force calibration = 0','#dc2626','x')]:
            rr=[x for x in final if x['arm']==arm and x['method']==method]
            ax.scatter([1000*x['phi_evaluation_only'] for x in rr],[x['actual_worst_utility'] for x in rr],
                       c=color,marker=marker,s=25,alpha=.8,label=label)
        ax.axhline(-.003,color='#475569',ls='--',lw=1)
        ax.set(xlabel='True calibration phi (units of 0.001)',ylabel='Actual worst utility (normalized)',title=arm.title()+' public prior')
        ax.grid(alpha=.18)
        if arm=='tight':ax.legend(fontsize=8,loc='lower left')
    fig.suptitle('Unknown calibration: certified safety and deliberately misspecified negative control',fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE/'calibration_results.png',dpi=180);fig.savefig(HERE/'calibration_results.svg');plt.close(fig)
    print(json.dumps({'groups':r['final_groups'],'stop_counts':summary['stop_counts_by_arm'],
                      'queries':summary['actual_queries_by_arm'],'coverage_failures':summary['all_observed_rectangle_coverage_failures']},indent=2))


if __name__=='__main__':main()
