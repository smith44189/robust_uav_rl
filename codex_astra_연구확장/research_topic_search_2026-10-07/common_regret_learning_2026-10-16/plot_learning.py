"""Standalone scientific figure; every line is one actually executed run."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
fig,axes=plt.subplots(1,2,figsize=(10.8,4.1),sharex=True,sharey=True)
colors=plt.get_cmap('tab10').colors
for ax,eta in zip(axes,data['protocol']['safety_tolerances']):
    for j,p in enumerate(data['protocol']['true_p_values']):
        runs=[r for r in data['runs'] if r['true_p']==p and r['eta']==eta]
        for k,r in enumerate(runs):
            n=[x['n'] for x in r['looks']]
            gap=[max(1e-3,x['certified_gap']) for x in r['looks']]
            ax.plot(n,gap,color=colors[j],alpha=.43,lw=1.1,label=f'p={p:.2f}' if k==0 else None)
            ax.scatter(n[-1],gap[-1],s=18,color=colors[j],
                       marker='o' if r['stopped_with_certificate'] else 'x',zorder=3)
    ax.axhline(.02,color='black',ls='--',lw=1,label='Target gap 0.02')
    ax.set(xscale='log',yscale='log',xlabel='Fresh root-transition observations',
           ylim=(8e-4,1),title=rf'Safety tolerance $\eta={eta}$')
    ax.grid(alpha=.18,which='both')
axes[0].set_ylabel('Certified upper minus lower bound')
axes[1].legend(fontsize=8,loc='upper right')
fig.suptitle('Unknown transitions: full-policy common-reward regret certificate',fontsize=12)
fig.text(.5,.015,'80 runs; dots = certified stop, crosses = budget limit. Gaps below 0.001 are displayed at 0.001.',
         ha='center',fontsize=9)
fig.tight_layout(rect=(0,.045,1,.94))
fig.savefig(ROOT/'learning_certificates.png',dpi=180)
fig.savefig(ROOT/'learning_certificates.svg')

# Readable summary for the paper companion; no pooling of censored traces.
groups=[]
for p in data['protocol']['true_p_values']:
    for eta in data['protocol']['safety_tolerances']:
        runs=[r for r in data['runs'] if r['true_p']==p and r['eta']==eta]
        finals=[r['looks'][-1] for r in runs]
        groups.append(dict(p=p,eta=eta,runs=len(runs),
            certified=sum(r['stopped_with_certificate'] for r in runs),
            observations_min=min(r['n'] for r in runs),observations_max=max(r['n'] for r in runs),
            total_observations=sum(r['n'] for r in runs),
            max_certified_gap=max(r['certified_gap'] for r in finals),
            max_actual_excess=max(r['truth_audit']['actual_excess'] for r in finals),
            max_certified_excess_among_stopped=max((r['looks'][-1]['truth_audit']['actual_excess'] for r in runs if r['stopped_with_certificate']),default=None)))
(ROOT/'group_summary.json').write_text(json.dumps(groups,indent=2),encoding='utf-8')
