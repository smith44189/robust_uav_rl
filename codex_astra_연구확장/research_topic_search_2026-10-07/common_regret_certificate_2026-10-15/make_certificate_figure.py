"""Same-policy, known-model upper-bound comparison; no observed learning data."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/'flow_radius_results.json').read_text(encoding='utf-8'))
names=['Bandit','Balanced','Weak dynamics','Rare visits','Long horizon']
old=[c['final']['simplex_gap'] for c in data['cases']]
new=[c['final']['gap'] for c in data['cases']]
with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False}):
    fig,ax=plt.subplots(figsize=(8.5,4.4),layout='constrained')
    y=np.arange(len(names))
    ax.barh(y+.17,old,height=.3,color='#a3a3a3',label='Simplex radius bound')
    ax.barh(y-.17,new,height=.3,color='#155e75',label='MDP flow radius bound')
    ax.axvline(.05,color='#b45309',ls='--',lw=1.5,label='Target gap = 0.05')
    ax.set(yticks=y,yticklabels=names,xlabel='Upper bound on excess common-reward regret',
           title='Tighter certificates for the same returned policies',xlim=(0,.195))
    ax.invert_yaxis()
    ax.legend(loc='upper right',frameon=False,fontsize=9)
    for pos,value in zip(y,new):
        ax.text(value+.002,pos-.17,f'{value:.4f}',va='center',fontsize=8,color='#155e75')
    fig.savefig(ROOT/'certificate_gaps.png',dpi=180)
    fig.savefig(ROOT/'certificate_gaps.svg')
