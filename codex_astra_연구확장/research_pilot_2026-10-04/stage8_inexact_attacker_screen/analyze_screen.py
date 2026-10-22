"""Summarize the complete frozen grid; no learned method or outcome-based selection."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
METHOD_LABELS = {'gda_r1':'GDA 1:1', 'gda_r4':'GDA 1:4', 'gda_r16':'GDA 1:16',
                 'alternating_k4':'Alternating k=4', 'eg_r1':'EG 1:1', 'eg_r4':'EG 1:4'}


def main():
    data = json.loads((HERE/'run_01/all_results.json').read_text())
    protocol = json.loads((HERE/'protocol.json').read_text())
    runs = data['runs']
    methods = list(METHOD_LABELS)
    out = HERE/'analysis_01'
    out.mkdir(exist_ok=True)
    aggregate = {}
    for scope, subset in [('all', runs), ('markov', [r for r in runs if r['game'].startswith('markov')]),
                           ('matrix', [r for r in runs if r['game'].startswith('matrix')])]:
        aggregate[scope] = {}
        for method in methods:
            chosen = [r for r in subset if r['method'] == method]
            diagnostics = [d for r in chosen for d in r['diagnostics']]
            aggregate[scope][method] = {
                'runs': len(chosen),
                'mean_preiterate_gap': float(np.mean([r['mean_preiterate_exploitability'] for r in chosen])),
                'median_preiterate_gap': float(np.median([r['mean_preiterate_exploitability'] for r in chosen])),
                'mean_final_gap': float(np.mean([r['final_exploitability'] for r in chosen])),
                'median_final_gap': float(np.median([r['final_exploitability'] for r in chosen])),
                'mean_stationary_policy_gap': float(np.mean([r['mean_stationary_policy_exploitability'] for r in chosen])),
                'diagnostic_snapshots': len(diagnostics),
                'one_step_counterfactual_lag_harm': sum(d['lag_only_harm'] for d in diagnostics),
                'counterfactual_exact_step_also_harm': sum(d['exact_br_step_harm'] for d in diagnostics),
                'runs_with_counterfactual_lag_harm': sum(any(d['lag_only_harm'] for d in r['diagnostics']) for r in chosen)}
    paired = {}
    base = {(r['game'], r['initial'], r['eta']):r for r in runs if r['method']=='gda_r1'}
    for scope in ['all','markov','matrix']:
        paired[scope] = {}
        for method in methods[1:]:
            deltas = [r['mean_preiterate_exploitability']-base[(r['game'],r['initial'],r['eta'])]['mean_preiterate_exploitability']
                      for r in runs if r['method']==method and (scope=='all' or r['game'].startswith(scope))]
            paired[scope][method] = {'better':sum(d < -1e-10 for d in deltas),
                                    'tie':sum(abs(d) <= 1e-10 for d in deltas),
                                    'worse':sum(d > 1e-10 for d in deltas),
                                    'mean_gap_difference':float(np.mean(deltas))}
    all_diagnostics = [d for r in runs for d in r['diagnostics']]
    gda_markov = [r for r in runs if r['game'].startswith('markov') and r['method'].startswith('gda')]
    witness_candidates = [(d['approx_step_risk_delta'],r,d) for r in gda_markov
                          for d in r['diagnostics'] if d['lag_only_harm'] and d['calls']<600]
    # This illustrative witness is selected AFTER outcomes; not an independent confirmatory result.
    _, witness_run, witness_diag = max(witness_candidates, key=lambda z:z[0])
    witness = {'selection':'largest counterfactual lag-only harm among Markov GDA snapshots before budget end; descriptive only',
               'run':witness_run['id'], **witness_diag}
    summary = {'runs':len(runs), 'failed':data['failed'], 'gradient_calls_total':sum(r['gradient_calls'] for r in runs),
               'training_linear_solves_total':sum(r['training_linear_solves'] for r in runs),
               'primary_metric':'mean individual robust risk over pre-update iterates minus exact minimax value',
               'aggregate':aggregate, 'paired_vs_gda_r1':paired,
               'diagnostics_total':len(all_diagnostics),
               'counterfactual_lag_harm_total':sum(d['lag_only_harm'] for d in all_diagnostics),
               'counterfactual_exact_step_harm_total':sum(d['exact_br_step_harm'] for d in all_diagnostics),
               'illustrative_witness':witness,
               'limits':['Counterfactual diagnostic uses one GDA defender proposal, not the actual EG or alternating step.',
                         'Exact BR ties use deterministic enumeration order, not all possible exact BR selections.',
                         'Checkpoints and runs are dependent; no sampling confidence or generalization inference.',
                         'Means over selected games and step sizes are descriptive, not a universal ranking.',
                         'Matrix inner gradients can be cached, so oracle counts are not practical timing claims.']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    lines = ['# Full frozen-grid results', '', 'Lower gaps are better. All values use normalized discounted return. Mean iterate = average individual worst-case loss; mean policy is a different output. No outcome-based checkpoint or step-size selection.', '',
             '| Game | Start | eta | Method | Mean iterate gap | Final gap | Mean stationary policy gap | Calls | Defender updates |',
             '|---|---|---:|---|---:|---:|---:|---:|---:|']
    for r in runs:
        lines.append(f'| {r["game"]} | {r["initial"]} | {r["eta"]} | {r["method"]} | {r["mean_preiterate_exploitability"]:.8f} | {r["final_exploitability"]:.8f} | {r["mean_stationary_policy_exploitability"]:.8f} | {r["gradient_calls"]} | {r["defender_updates"]} |')
    (out/'all_runs.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig, axs = plt.subplots(2,3,figsize=(13,7),sharex=True)
    for ax, spec in zip(axs.ravel(), protocol['games']):
        for method in methods:
            values = [np.mean([r['mean_preiterate_exploitability'] for r in runs
                               if r['game']==spec['id'] and r['method']==method and r['eta']==eta])
                      for eta in protocol['defender_step_sizes']]
            ax.plot(protocol['defender_step_sizes'],values,'o-',label=METHOD_LABELS[method],markersize=4)
        ax.set_title(spec['id'].replace('markov_',''))
        ax.set_xscale('log')
        ax.set_xticks(protocol['defender_step_sizes'],['0.02','0.1','0.5'])
        ax.set_ylim(bottom=-.005)
        ax.set_xlabel('Defender step size')
        ax.set_ylabel('Mean-iterate robust gap')
        ax.grid(alpha=.2)
    handles, labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=6,loc='lower center',bbox_to_anchor=(.5,.01))
    fig.suptitle('Complete 216-run screen: 600 joint gradient calls per run\nEach point averages two fixed starts; illustrative games, no statistical inference',y=.99)
    fig.tight_layout(rect=[0,.06,1,.93])
    fig.savefig(out/'complete_grid.png',dpi=160)
    fig.savefig(out/'complete_grid.svg')
    plt.close(fig)
    print(json.dumps({'aggregate_markov':aggregate['markov'], 'paired_markov':paired['markov'],
                      'counterfactual_lag_harm_total':summary['counterfactual_lag_harm_total'],
                      'counterfactual_exact_step_harm_total':summary['counterfactual_exact_step_harm_total'],
                      'illustrative_witness':witness},indent=2))


if __name__=='__main__':
    main()
