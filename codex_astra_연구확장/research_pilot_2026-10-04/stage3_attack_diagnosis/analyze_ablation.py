"""Report every predeclared paired training seed; apply the frozen investment gate."""
from pathlib import Path
import argparse
import hashlib
import json
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[3]/'tmp/research_pilot_mpl'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    results=read(a.input/'results.json');protocol=read(a.input/'protocol.json')
    assert results['status']=='completed'
    gate=protocol['investment_gate']['contents']
    assert hashlib.sha256(Path(protocol['investment_gate']['path']).read_bytes()).hexdigest()==protocol['investment_gate']['sha256']
    rng=np.random.default_rng(26107000);draws=rng.integers(0,32,(4000,32));out=[]
    for summary in results['summaries']:
        victim=summary['victim'];seed_rows=[]
        for seed in protocol['training_seeds']:
            pair=read(a.input/'pairs'/f'{victim}__{seed}'/'pair_result.json')
            delta=np.array(pair['paired_goal_differences']['discounted_J_game'])
            on=pair['arms']['1']['evaluation']['summary']['discounted_J_game']
            off=pair['arms']['0']['evaluation']['summary']['discounted_J_game']
            assert len(delta)==32 and np.isclose(delta.mean(),off-on)
            seed_rows.append(dict(training_seed=seed,on=on,off=off,difference=float(delta.mean()),relative_change=float((off-on)/abs(on)),
                conditional_goal_bootstrap_ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),
                on_failure=pair['arms']['1']['evaluation']['summary']['operational_failure'],off_failure=pair['arms']['0']['evaluation']['summary']['operational_failure']))
        on=np.mean([x['on'] for x in seed_rows]);off=np.mean([x['off'] for x in seed_rows]);relative=float((off-on)/abs(on))
        positive=sum(r['difference']>0 for r in seed_rows)
        out.append(dict(victim=victim,seeds=seed_rows,on_mean=float(on),off_mean=float(off),difference=float(off-on),relative_mean_change=relative,
                        positive_paired_training_seeds=positive,magnitude_pass=relative>=gate['minimum_relative_mean_improvement'],consistency_pass=positive>=2,
                        original_BR=summary['original_BR']['discounted_J_game']))
    record=dict(gate=gate,gate_pass=all(r['magnitude_pass'] and r['consistency_pass'] for r in out),victims=out,
        interpretation='Each per-seed interval resamples only held-out goals conditional on that paired trained network. Three training seeds are shown individually; no population-level training-seed CI or effect-absence claim.',
        bootstrap_replicates=4000,bootstrap_seed=26107000)
    a.output.mkdir(parents=True)
    (a.output/'ablation_analysis.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for ax,r in zip(axes,out):
        means=[x['difference'] for x in r['seeds']]
        ax.scatter([0,1,2],means,s=75,color='#327da3',label='Individual training seed',zorder=3)
        ax.scatter([3],[r['difference']],s=100,marker='D',color='#273940',label='Mean of three seeds',zorder=3)
        ax.axhline(0,color='#606870',lw=1)
        ax.axhline(.05*abs(r['on_mean']),ls='--',color='#8d729f',label='5% practical magnitude threshold')
        ax.set_xticks([0,1,2,3],['Seed 1','Seed 2','Seed 3','Mean']);ax.set_xlim(-.5,3.5)
        ax.set_ylabel('Discounted game cost: noise OFF minus ON')
        ax.set_title(f'{r["victim"]}: mean change {100*r["relative_mean_change"]:+.2f}%')
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for s in ['top','right']:ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=8,loc='best')
    fig.suptitle('Fixed-victim target noise: paired 5,000-update warm restarts',fontsize=14)
    fig.supxlabel('32 new held-out goals per endpoint; three paired training seeds per fixed defender.\nPositive means removing victim target noise strengthens the attack. This is a local-budget diagnostic.',fontsize=9)
    fig.savefig(a.output/'ablation_changes.png',dpi=180);fig.savefig(a.output/'ablation_changes.svg');plt.close(fig)
    print(json.dumps(record,indent=2))

if __name__=='__main__':main()
