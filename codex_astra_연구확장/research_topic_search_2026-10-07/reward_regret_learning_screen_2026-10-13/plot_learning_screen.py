"""Standalone scientific figures from frozen main and exploratory results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_learning_screen as m

HERE=Path(__file__).resolve().parent
COLORS={'uniform_plugin':'#4d4d4d','model_variance_plugin':'#0072B2',
        'value_sensitive_plugin':'#009E73','decision_sensitive_plugin':'#D55E00'}
LABELS={'uniform_plugin':'Uniform','model_variance_plugin':'Model variance',
        'value_sensitive_plugin':'Utility sensitivity','decision_sensitive_plugin':'Decision contrast'}
MARKERS={'uniform_plugin':'o','model_variance_plugin':'s','value_sensitive_plugin':'^','decision_sensitive_plugin':'D'}


def main():
    out=HERE/'figures_01';out.mkdir(exist_ok=False)
    inputs=['analysis_01/summary.json','diagnostic_02/results.json','timing_replay_results.json','plot_learning_screen.py']
    hashes={name:m.sha(HERE/name) for name in inputs}
    main_data=json.loads((HERE/inputs[0]).read_text(encoding='utf-8'))
    diag=json.loads((HERE/inputs[1]).read_text(encoding='utf-8'))
    timing=json.loads((HERE/inputs[2]).read_text(encoding='utf-8'))
    cfg=json.loads((HERE/'protocol_learning.json').read_text(encoding='utf-8'))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    titles=['Balanced','Weak action dynamics','Rare reference visits','Long horizon']
    cases=[c['name'] for c in cfg['cases']]
    fig,axes=plt.subplots(2,4,figsize=(14,7.5),layout='constrained')
    for row,(data,budgets,seeds,label) in enumerate([(main_data,cfg['budgets'],64,'Main:125 policies'),(diag,diag['protocol']['budgets'],32,'Diagnostic:729 policies')]):
        for col,case in enumerate(cases):
            ax=axes[row,col]
            for method in COLORS:
                group=next(g for g in data['groups'] if g['case']==case and g['method']==method)
                mean=np.asarray(group['mean_excess_by_budget']);se=np.asarray(group['sd_excess_by_budget'])/np.sqrt(seeds)
                ax.plot(budgets,mean,color=COLORS[method],marker=MARKERS[method],markersize=4,label=LABELS[method],linewidth=1.5)
                ax.fill_between(budgets,np.maximum(0,mean-1.96*se),mean+1.96*se,color=COLORS[method],alpha=.09)
            ax.set_xscale('log');ax.set_xticks(budgets,[str(b) for b in budgets]);ax.grid(alpha=.18)
            ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
            if row==0:ax.set_title(titles[col],pad=12)
            ax.set_xlabel('Sampled transitions')
            if col==0:ax.set_ylabel(label+'\nMean continuum-regret excess')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
    fig.suptitle('Common-model sampling: no consistent advantage from decision-contrast allocation\nBands: descriptive pointwise95% normal intervals; dense uniform coincides with uniform',fontsize=13)
    fig.savefig(out/'learning_comparison.png',dpi=160);fig.savefig(out/'learning_comparison.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    methods=list(COLORS);groups={g['method']:g for g in timing['groups']}
    labels=[LABELS[x].replace(' ','\n',1) for x in methods]
    calls=[groups[x]['mean_full_menu_endpoint_model_calls'] for x in methods]
    seconds=[groups[x]['median_wall_seconds'] for x in methods]
    for ax,values,ylabel in [(axes[0],calls,'Full-menu endpoint_model calls'),(axes[1],seconds,'Median wall seconds with fresh sampler')]:
        ax.bar(labels,values,color=[COLORS[x] for x in methods]);ax.set_yscale('log');ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.18)
        for j,v in enumerate(values):ax.annotate(f'{v:.3g}',(j,v),xytext=(0,3),textcoords='offset points',ha='center',fontsize=9)
    fig.suptitle('Allocation overhead in the125-policy screen\n32 sequential fresh-sampler replays per method; tiny generative simulator',fontsize=12)
    fig.savefig(out/'allocation_compute.png',dpi=160);fig.savefig(out/'allocation_compute.pdf');plt.close(fig)
    assert all(m.sha(HERE/name)==digest for name,digest in hashes.items())
    m.write(out/'plot_provenance.json',{'input_hashes':hashes,'scope':'Main64-seed and exploratory32-seed data shown separately; no new samples or fitted/tuned models','bands':'Pointwise descriptive normal95% bands, not the simultaneous paired main tests','dense_curve':'Same data and same observed regret as uniform; omitted to avoid duplicate overlay','time_scope':'Fresh independent sampler object per arm; sequential replay of already used main seeds. Not a prediction for costly or online environments.'})


if __name__=='__main__':main()
