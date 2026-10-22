"""Population deployment geometry, using frozen implemented policy mapping."""
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from orientation_policy_core import axis_policy,evaluate

HERE=Path(__file__).resolve().parent


def main():
    errors=np.geomspace(1e-4,.1,101)
    positive=np.asarray([-evaluate(0.,axis_policy(e))['worst_low_improvement'] for e in errors])
    negative=np.asarray([-evaluate(0.,axis_policy(-e))['worst_low_improvement'] for e in errors])
    fig,ax=plt.subplots(figsize=(7.6,4.8),layout='constrained')
    ax.loglog(errors,positive,color='#255d8e',lw=2.5,label='Actual policy deployed in true model: +error')
    ax.loglog(errors,negative,color='#3b8f6b',lw=2,ls='--',label='Actual deployment: -error')
    ax.loglog(errors,.04*errors**2,color='#c1752c',lw=1.8,ls=':',label='Proved bound: 0.04 x error squared')
    ax.set(xlabel='Absolute error in the learned direction parameter',
           ylabel='Worst-case safety loss (bounded [0,1] reward)',
           title='Fixed critical correlation, rotating safe direction\n'
                 'The safety loss is quadratic after policy deployment')
    ax.grid(alpha=.15,which='both');ax.legend(fontsize=8,loc='upper left')
    for extension in ['png','pdf']:
        fig.savefig(HERE/f'orientation_quadratic_deployment.{extension}',dpi=180)
    plt.close(fig)
    out=HERE/'orientation_figure_provenance.json';assert not out.exists()
    out.write_text(json.dumps({'environment_queries':0,'actual_policy_flow_evaluation':True,
                              'true_theta':0.,'ray_length':.2,
                              'scope':'Population geometry, not a fitted learning-rate exponent',
                              'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in [Path(__file__),HERE/'orientation_policy_core.py']}},indent=2),encoding='utf8')


if __name__=='__main__':main()
