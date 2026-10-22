"""Display frozen population fixtures and new proof-based confirmation."""
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def main():
    source=HERE/'same_origin_perturbation_demo.json'
    data=json.loads(source.read_text(encoding='utf8'))
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    colors={'normal':'#b14d36','orientation':'#285f91'}
    names={'normal':'Critical-value change','orientation':'Safe-direction change'}
    for family in colors:
        selected=sorted([r for r in data['rows'] if r['family']==family and r['parameter']<0],
                        key=lambda r:abs(r['parameter']))
        x=[r['max_row_transition_L1_error'] for r in selected]
        y=[-r['actual_fixed_ell_improvement_bounded'] for r in selected]
        axes[0].loglog(x,y,marker='o',lw=2,ms=4,color=colors[family],label=names[family])
        allrows=sorted([r for r in data['rows'] if r['family']==family],key=lambda r:r['parameter'])
        axes[1].plot([r['parameter'] for r in allrows],[r['critical_r'] for r in allrows],
                     marker='o',ms=4,lw=2,color=colors[family],label=names[family])
    axes[0].set(xlabel='Maximum transition-row L1 change',
                ylabel='Actual deployed safety loss in [0,1] reward units',
                title='A. Same policy, different order of sensitivity')
    axes[0].grid(which='both',alpha=.15);axes[0].legend(fontsize=8,loc='upper left')
    axes[1].axhline(1/np.sqrt(2),color='#555555',ls='--',lw=1.2,label='Known lower correlation')
    axes[1].set(xlabel='Transition perturbation parameter',ylabel='Critical correlation',
                title='B. Only one family preserves the critical value')
    axes[1].legend(fontsize=8,loc='upper right');axes[1].grid(alpha=.15)
    fig.suptitle('Same reference occupancy, raw proxy, nominal policy, and base MDP',fontsize=11)
    for extension in ['png','pdf']:
        fig.savefig(HERE/f'normal_and_direction_sensitivity.{extension}',dpi=180)
    plt.close(fig)

    result=json.loads((HERE/'run_01/results.json').read_text(encoding='utf8'))
    totals={}
    for eta in [1e-6,2e-6,3e-6]:
        totals[str(eta)]={}
        for method in result['protocol']['methods']:
            groups=[g for g in result['groups'] if g['eta_bounded']==eta and g['method']==method]
            totals[str(eta)][method]={'safe':sum(g['actual_safe_count'] for g in groups),
                                     'sufficient_joint':sum(g['joint_sufficient_success_count'] for g in groups),
                                     'denominator':sum(g['seeds'] for g in groups)}
    metadata={'client_date':'2026-10-14','environment_queries':0,
              'fixture_is_population_arithmetic':True,
              'confirmation_performance_is_proven_sufficient_bound_not_exact_optimal_gap':True,
              'confirmation_totals':totals,
              'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [source,HERE/'run_01/results.json',Path(__file__)]}}
    out=HERE/'analysis_summary.json';assert not out.exists()
    out.write_text(json.dumps(metadata,indent=2),encoding='utf8')
    print(json.dumps(totals,indent=2))


if __name__=='__main__':main()
