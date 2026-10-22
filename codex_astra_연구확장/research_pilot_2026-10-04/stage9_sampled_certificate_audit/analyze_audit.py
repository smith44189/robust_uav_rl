import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def main():
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    data=json.loads((HERE/'run_01/results.json').read_text())
    pairs=json.loads((HERE/'run_01/policy_pairs.json').read_text())
    records=data['records']
    out=HERE/'analysis_01'
    out.mkdir(exist_ok=True)
    levels=[]
    for n in protocol['per_row_sample_sizes']:
        rows=[r for r in records if r['n_per_row']==n]
        controls=[r for r in rows if r['attacker']=='exact_br_control']
        learned=[r for r in rows if r['attacker']=='learned']
        levels.append({'n_per_joint_row':n,'samples_per_game':12*n,'records':len(rows),
                       'control_count':len(controls),'controls_certified':sum(r['accepted'] for r in controls),
                       'control_upper_median':float(np.median([r['upper'] for r in controls])),
                       'control_upper_max':max(r['upper'] for r in controls),
                       'learned_certified':sum(r['accepted'] for r in learned),
                       'valid_upper_count':sum(r['valid_upper'] for r in rows),
                       'false_accepts':sum(r['false_accept'] for r in rows),
                       'uncorrected_empirical_underestimates':sum(r['uncorrected_empirical_optimality_bound']+1e-10<r['true_gap'] for r in rows)})
    first_counts={}
    for pair in pairs:
        if pair['attacker']!='exact_br_control':
            continue
        for replicate in range(protocol['replicates']):
            accepted=[r['n_per_row'] for r in records if r['pair']==pair['id'] and r['replicate']==replicate and r['accepted']]
            key=str(min(accepted)) if accepted else 'none'
            first_counts[key]=first_counts.get(key,0)+1
    summary={'date':'2026-10-07','records':len(records),'pairs':len(pairs),'levels':levels,
             'model_confidence_events':len(data['model_events']),
             'model_confidence_failures':sum(not e['inside_model_confidence'] for e in data['model_events']),
             'replicate_families_with_any_model_failure':sum(any(not e['inside_model_confidence'] for e in data['model_events'] if e['replicate']==rep) for rep in range(protocol['replicates'])),
             'false_acceptances_total':sum(r['false_accept'] for r in records),
             'invalid_upper_total':sum(not r['valid_upper'] for r in records),
             'max_empirical_policy_residual':max(r['empirical_policy_residual'] for r in records),
             'max_learned_true_gap':max(p['true_gap'] for p in pairs if p['attacker']=='learned'),
             'first_inspected_n_for_control_certification':first_counts,
             'practical_budget_n_le_10000_control_certifications':sum(r['accepted'] for r in records if r['attacker']=='exact_br_control' and r['n_per_row']<=10000),
             'scope':'One conservative standard certificate; no general sample lower bound; full generative coverage and directly sampled sufficient statistics.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    lines=['# Full policy pair certificate results','','Median bounds over 30 fixed replicates. Epsilon=0.05. Population residual bound shows looseness even with the true policy value. All policies were fixed before new sampling.','',
           '| Pair | True gap | Population residual bound | U n=100 | U n=1,000 | U n=10,000 | U n=100,000 | U n=1,000,000 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for pair in pairs:
        medians=[np.median([r['upper'] for r in records if r['pair']==pair['id'] and r['n_per_row']==n]) for n in protocol['per_row_sample_sizes']]
        lines.append('| '+pair['id']+' | '+f'{pair["true_gap"]:.6f} | {pair["population_residual_bound"]:.6f} | '+' | '.join(f'{m:.6f}' for m in medians)+' |')
    (out/'all_pairs.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for pair in pairs:
        if pair['attacker']!='exact_br_control':
            continue
        values=[np.median([r['upper'] for r in records if r['pair']==pair['id'] and r['n_per_row']==n]) for n in protocol['per_row_sample_sizes']]
        label=pair['game'].replace('markov_','')+' / '+pair['defender'].replace('gda_r','ratio ')
        axes[0].plot([12*n for n in protocol['per_row_sample_sizes']],values,'o-',label=label,markersize=3)
    axes[0].axhline(.05,color='black',linestyle='--',label='target gap 0.05')
    axes[0].set_xscale('log'); axes[0].set_yscale('log')
    axes[0].set_xlabel('Equivalent transition samples per game')
    axes[0].set_ylabel('Median upper bound; true gap = 0')
    axes[0].set_title('Known best-response controls')
    axes[0].grid(alpha=.2)
    percentages=[100*l['controls_certified']/l['control_count'] for l in levels]
    axes[1].bar(range(5),percentages,color='#3575a2')
    axes[1].set_xticks(range(5),['1.2k','12k','120k','1.2M','12M'])
    axes[1].set_ylim(0,110)
    for index,value in enumerate(percentages):
        axes[1].text(index,value+2,f'{value:.0f}%',ha='center')
    axes[1].set_xlabel('Equivalent transition samples per game')
    axes[1].set_ylabel('Controls certified (%)')
    axes[1].set_title('8 controls x 30 replicates at each budget')
    fig.suptitle('Standard Bellman certificate with full generative coverage')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8,bbox_to_anchor=(.5,-.01))
    fig.tight_layout(rect=[0,.17,1,.93])
    fig.savefig(out/'certificate_power.png',dpi=160,bbox_inches='tight')
    fig.savefig(out/'certificate_power.svg',bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
