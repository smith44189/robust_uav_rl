"""Scientific learning-curve plots from confirmation only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'confirmation_v2_01'/'results.json').read_text(encoding='utf-8'))
selection=json.loads((HERE/'selection_freeze_v2.json').read_text(encoding='utf-8'))
cfg=data['protocol'];fig,axes=plt.subplots(2,2,figsize=(11.8,8.),sharex=True,sharey=True)
for i,case in enumerate(cfg['cases']):
    for j,opt in enumerate(cfg['optimizers']):
        ax=axes[i,j];base=selection['comparators'][case['name']][opt]
        for method,label,color,style in [('u8_n32','Complete subgroups K=8','#CC6677','-'),
                                         (base,f'Frozen comparator: {base}','#4477AA','-'),
                                         ('grpo8','Disjoint groups K=8','#228833','--')]:
            rows=[r for r in data['rows'] if r['case']==case['name'] and r['optimizer']==opt and r['method']==method]
            curves=[]
            for row in rows:
                with np.load(HERE/'confirmation_v2_01'/row['artifact']) as raw:curves.append(raw['curve'].copy())
            curves=np.asarray(curves);x=curves[0,:,0];mean=curves[:,:,1].mean(0);se=curves[:,:,1].std(0,ddof=1)/np.sqrt(len(curves))
            ax.plot(x,mean,color=color,linestyle=style,label=label,linewidth=1.7)
            ax.fill_between(x,mean-1.96*se,mean+1.96*se,color=color,alpha=.12)
        ax.set_title(f'{opt.upper()}, nuisance c={case["noise_scale"]:g}',fontsize=11)
        ax.grid(alpha=.2);ax.legend(fontsize=8,loc='lower right')
        ax.set_xlim(0,32768);ax.set_ylim(.443,.503)
        if j==0:ax.set_ylabel('Exact mean success probability')
        if i==1:ax.set_xlabel('Generated synthetic responses per arm')
fig.suptitle('Shared policy learning: same response budget and update count',fontsize=13)
fig.text(.5,.025,'32 independent confirmation seeds. Bands: descriptive 95% SE intervals. Parameter projection radius=2; not LLM training.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.06,1,.95))
out=HERE/'analysis_01';fig.savefig(out/'confirmation_learning_curves.png',dpi=180);fig.savefig(out/'confirmation_learning_curves.pdf')
print(out/'confirmation_learning_curves.png')
