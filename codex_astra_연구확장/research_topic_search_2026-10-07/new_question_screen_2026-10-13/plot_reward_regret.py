"""Known-model geometry diagnostic, not policy learning or a speedup plot."""
from pathlib import Path
import json
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
source=HERE/'reward_regret_probe_results.json'
data=json.loads(source.read_text(encoding='utf-8'))
case=next(c for c in data['cases'] if c['gamma']==.8 and c['interval']==[.1,.9])
fig,axes=plt.subplots(1,2,figsize=(11.6,4.6))
curves=case['curves'];r=np.asarray(curves['r'])
axes[0].plot(r,curves['endpoint_selected_regret'],color='#CC6677',label='Endpoint minimax selection',linewidth=2)
axes[0].plot(r,curves['midpoint_policy_regret'],color='#4477AA',label='Policy tuned at middle r',linewidth=2)
axes[0].scatter([r[0],r[-1]],[curves['endpoint_selected_regret'][0],curves['endpoint_selected_regret'][-1]],color='#CC6677',s=30,zorder=3)
axes[0].set_title('Known MDP: common menu of 125 policies',fontsize=11)
axes[0].set_ylabel('Robust-value regret')
axes[0].set_xlabel('Correlation r');axes[0].legend(fontsize=9)
r=np.linspace(0,1,1001);regret=.5*r+.4*np.sqrt(1-r*r)
axes[1].plot(r,regret,color='#228833',linewidth=2,label='A dominated fixed policy')
axes[1].axhline(.5,color='#555555',linestyle='--',label='Endpoints only: 0.5')
peak=.5/np.sqrt(.5**2+.4**2);axes[1].scatter([peak],[np.sqrt(.5**2+.4**2)],color='#228833',s=30,zorder=3)
axes[1].set_title('Pointwise evaluation needs more than endpoints',fontsize=11)
axes[1].set_ylabel('Robust-value regret');axes[1].set_xlabel('Correlation r');axes[1].legend(fontsize=9)
for ax in axes:ax.grid(alpha=.2)
fig.suptitle('Endpoint optimization is a conditional reduction, not a rule for every policy',fontsize=12)
fig.text(.5,.025,'Exact known-model statistics. Same occupancy data for all r. No training, sample-efficiency or novelty claim.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.07,1,.94))
out=HERE/'analysis_01';out.mkdir(exist_ok=True)
fig.savefig(out/'reward_regret_geometry.png',dpi=180);fig.savefig(out/'reward_regret_geometry.pdf')
(out/'plot_provenance.json').write_text(json.dumps({'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'plot_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'model':'Known MDP menu / exact 3-action bandit counterexample'},indent=2),encoding='utf-8')
print(out/'reward_regret_geometry.png')
