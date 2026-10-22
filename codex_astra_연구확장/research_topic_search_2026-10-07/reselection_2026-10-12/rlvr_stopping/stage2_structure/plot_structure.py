"""Static scientific diagnostic; no training or measured GPU savings."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
source=HERE/'run_score_noise_01/results.json'
data=json.loads(source.read_text(encoding='utf-8'))
out=HERE/'analysis_01';out.mkdir(exist_ok=True)
fig,axes=plt.subplots(1,3,figsize=(13.2,4.5),sharex=True,sharey=True)
for ax,c in zip(axes,[0.,1.,4.]):
    for n,color in zip([16,32,64],['#4477AA','#228833','#CC6677']):
        rows=sorted([r for r in data['rows'] if r['ddof']==0 and r['c']==c and r['n']==n],key=lambda r:r['p'])
        ax.plot([r['p'] for r in rows],[r['variance_ratio'] for r in rows],marker='o',markersize=4,color=color,label=f'n={n}')
    ax.axhline(1.,color='#555555',linestyle='--',linewidth=1,label='Disjoint groups')
    ax.set_title(f'Irrelevant score scale c={c:g}',fontsize=11)
    ax.set_xlabel('Success probability p')
    ax.set_xlim(0,1);ax.set_ylim(0,1.05);ax.grid(alpha=.18)
axes[0].set_ylabel('Subgroup variance / disjoint-group variance')
axes[2].legend(loc='lower right',fontsize=9)
fig.suptitle('Same generated-response count; preserve the fixed K=8 target',fontsize=13)
fig.text(.5,.025,'Exact scalar-policy moments, ddof=0, no normalization epsilon. No LLM training or runtime claim.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.065,1,.94))
fig.savefig(out/'subgroup_score_noise.png',dpi=180)
fig.savefig(out/'subgroup_score_noise.pdf')
(out/'plot_provenance.json').write_text(json.dumps({'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'plot_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'figure':'subgroup_score_noise','scope':'Exact moments, same n generated responses; theoretical variance diagnostic only'},indent=2),encoding='utf-8')
print(out/'subgroup_score_noise.png')
