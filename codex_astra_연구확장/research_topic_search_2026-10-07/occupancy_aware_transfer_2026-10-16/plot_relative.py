"""Scientific summary of the same supplied uncertainty classes; no learning curve."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
cases=data['cases']; x=np.arange(len(cases))
labels=['Balanced','Weak actions','Rare visits','Long horizon']
fig,axes=plt.subplots(1,2,figsize=(11,4.25))
old=[];new=[]
for c in cases:
    r=next(r for r in c['classes'] if r['relative_radius']==.0001)
    old.append(r['previous_additive_transfer']['common_regret_error'])
    new.append(r['relative_transfer']['common_regret_error'])
axes[0].bar(x-.18,old,.36,label='Previous additive bound',color='#c47c57')
axes[0].bar(x+.18,new,.36,label='Relative + occupancy bound',color='#377f9a')
axes[0].set(yscale='log',ylabel='Uniform regret transfer bound',
            title=r'Same public class: $\rho=10^{-4}$',xticks=x,xticklabels=labels)
axes[0].legend(fontsize=8)
colors=['#589aa4','#e1a343','#a56d92']
for j,rho in enumerate(data['protocol']['relative_transition_radii']):
    vals=[next(r for r in c['classes'] if r['relative_radius']==rho)['final']['certified_excess'] for c in cases]
    axes[1].bar(x+(j-1)*.25,vals,.25,color=colors[j],label=rf'$\rho={rho:g}$')
axes[1].axhline(.05,color='black',ls='--',lw=1,label='Target 0.05')
axes[1].set(ylabel='Same-tolerance certified excess bound',
            title=r'Actual two-tolerance solves: $\eta=0.05$',xticks=x,xticklabels=labels)
axes[1].legend(fontsize=8)
for ax in axes:
    ax.tick_params(axis='x',labelsize=9)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
fig.suptitle('Full-policy certification under continuous transition uncertainty',fontsize=12)
fig.text(.5,.015,'The transition envelopes are supplied publicly. No data-acquisition or cheaper-learning claim.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.055,1,.94))
fig.savefig(ROOT/'relative_transfer_certificates.png',dpi=180)
fig.savefig(ROOT/'relative_transfer_certificates.svg')
summary=[]
for c in cases:
    for r in c['classes']:
        f=r['final']
        summary.append(dict(case=c['name'],rho=r['relative_radius'],
            previous_transfer=r['previous_additive_transfer']['common_regret_error'],
            new_transfer=r['relative_transfer']['common_regret_error'],
            safety_transfer=r['relative_transfer']['safety_error'],
            certified_excess=f['certified_excess'],scenarios=f['cover']['scenarios'],
            met_target=r['met_target']))
(ROOT/'compact_results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
