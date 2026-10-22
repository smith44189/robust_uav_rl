"""Paired held-out-goal summaries, without selecting methods on test results."""
from pathlib import Path
import argparse
import json
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[3]/'tmp/research_pilot_mpl'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--refresh-figure',action='store_true');a=ap.parse_args()
    if a.output.exists() and not a.refresh_figure: raise FileExistsError(a.output)
    a.output.mkdir(parents=True,exist_ok=a.refresh_figure)
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    assert read(a.input/'status.json')['status']=='completed'
    jobs=[read(p) for p in sorted((a.input/'test/jobs').glob('*.json'))]
    selection=read(a.input/'selection.json')
    pairs=[('co_gain_selected','co_identity'),('co_hold','co_identity'),('co_selected','co_identity'),('co_selected','co_gain_selected'),
           ('br_gain_selected','br_identity'),('br_hold','br_identity'),('br_selected','br_identity'),('br_selected','br_gain_selected'),
           ('script_selected','co_identity'),('script_selected','br_identity'),('script_selected','co_selected'),('script_selected','br_selected'),
           ('historical_script','co_identity'),('br_identity','co_identity'),('br_selected','co_identity')]
    metrics=['discounted_J_game','discounted_J_user','J_user','discounted_J_crash','discounted_mu_energy_m2s','mu_energy_m2s','operational_failure','duration_s']
    rng=np.random.default_rng(26103000);index=rng.integers(0,32,(4000,32));comparisons=[]
    for victim in ['rarl30_s1','rddpg30_s1']:
        rows={j['method']:j for j in jobs if j['victim']==victim}
        for left,right in pairs:
            aa=sorted(rows[left]['episodes'],key=lambda r:r['seed']);bb=sorted(rows[right]['episodes'],key=lambda r:r['seed'])
            assert [r['seed'] for r in aa]==[r['seed'] for r in bb] and len(aa)==32
            changes={}
            for metric in metrics:
                delta=np.array([x[metric]-y[metric] for x,y in zip(aa,bb)],float)
                interval=np.quantile(delta[index].mean(axis=1),[.025,.975])
                changes[metric]=dict(mean=float(delta.mean()),paired_goal_bootstrap_ci95=interval.tolist(),positive_goals=int(np.sum(delta>1e-7)),negative_goals=int(np.sum(delta<-1e-7)))
            comparisons.append(dict(victim=victim,left=left,right=right,changes=changes))
    record=dict(bootstrap_replicates=4000,bootstrap_seed=26103000,interval_scope='Conditional on fixed trained checkpoints, declared wrapper families and frozen validation winners. Paired goal bootstrap; no training-seed uncertainty or multiplicity correction.',
                comparisons=comparisons,test_summary=[{k:v for k,v in j.items() if k!='episodes'} for j in jobs],selection=selection)
    if a.refresh_figure:
        assert read(a.output/'paired_analysis.json')==record, 'Figure refresh cannot change analysis results'
    else:
        (a.output/'paired_analysis.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    order=['co_gain_selected','co_hold','co_selected','br_identity','br_selected','script_selected','historical_script']
    labels=['Co-trained: gain only','Co-trained: initial hold','Co-trained: full wrapper','Independent BR: original','Independent BR: full wrapper','18-direction search','Historical script reference']
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
    for ax,victim,title in zip(axes,['rarl30_s1','rddpg30_s1'],['RARL defender (training seed 1, eta = 0)','RDDPG defender (training seed 1, eta = 2)']):
        lookup={c['left']:c['changes']['discounted_J_game'] for c in comparisons if c['victim']==victim and c['right']=='co_identity'}
        vals=np.array([lookup[m]['mean'] for m in order]);ci=np.array([lookup[m]['paired_goal_bootstrap_ci95'] for m in order])
        y=np.arange(len(order));colors=['#367c9d']*3+['#7868a5']*2+['#c28028']*2
        ax.barh(y,vals,color=colors,height=.6,alpha=.9)
        ax.errorbar(vals,y,xerr=np.stack([vals-ci[:,0],ci[:,1]-vals]),fmt='none',ecolor='#29343c',capsize=3,linewidth=1.2)
        ax.axvline(0,color='#4e5356',lw=.9);ax.set_yticks(y,labels);ax.invert_yaxis()
        ax.set_title(title,fontsize=11,pad=15);ax.set_xlabel('Change in discounted game cost\n(relative to original co-trained attacker)')
        ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
        for spine in ['top','right']:ax.spines[spine].set_visible(False)
    fig.suptitle('Simple attack changes on 32 new held-out goals',fontsize=16)
    fig.supxlabel('Higher means a stronger attack under this score. Bars: paired mean; intervals: 95% goal bootstrap.\nNo neural retraining. Equal new search queries only; historical training compute differs.',fontsize=9)
    fig.savefig(a.output/'attack_changes.png',dpi=180);fig.savefig(a.output/'attack_changes.svg');plt.close(fig)
    for c in comparisons:
        if c['left'] in ['co_selected','br_selected','script_selected'] and c['right'] in ['co_identity','br_identity','co_gain_selected','br_gain_selected']:
            x=c['changes']['discounted_J_game'];print(c['victim'],c['left'],'-',c['right'],round(x['mean'],2),[round(t,2) for t in x['paired_goal_bootstrap_ci95']])

if __name__=='__main__':main()
