"""Descriptive analysis only; no checkpoint or configuration selection."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    data = json.loads((HERE/'run_02/results.json').read_text(encoding='utf-8'))
    cfg = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    assert data['status'] == 'completed'
    out = HERE/'analysis_01'
    out.mkdir(exist_ok=False)
    labels = {'erm': 'Uniform ERM', 'same_batch': 'Same sample tail', 'crossfit_twofold': 'Two-fold held-out', 'crossfit_loo': 'Leave-one-out'}
    colors = {'erm': '#596b7b', 'same_batch': '#d55e00', 'crossfit_twofold': '#0072b2', 'crossfit_loo': '#009e73'}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    curve_data = {}
    for method in cfg['methods']:
        rows = [r for r in data['runs'] if r['method'] == method]
        x = np.asarray([p['training_episodes'] for p in rows[0]['curve']])
        y = np.asarray([[p['task_lower_cvar'] for p in r['curve']] for r in rows])
        mean, se = y.mean(0), y.std(0, ddof=1)/np.sqrt(len(rows))
        axes[0].plot(x, mean, label=labels[method], color=colors[method])
        axes[0].fill_between(x, mean-se, mean+se, color=colors[method], alpha=.13)
        idx = cfg['methods'].index(method)
        final = np.asarray([r['final']['task_lower_cvar'] for r in rows])
        axes[1].scatter(np.full(len(final), idx)+np.linspace(-.13, .13, len(final)), final, color=colors[method], s=28)
        axes[1].plot([idx-.22, idx+.22], [final.mean()]*2, color=colors[method], lw=2)
        curve_data[method] = {'training_episodes': x.tolist(), 'mean_task_cvar': mean.tolist(),
                              'standard_error_across_four_seeds': se.tolist(),
                              'each_seed_curve': y.tolist()}
    axes[0].set(xlabel='Training episodes (matched)', ylabel='Estimated task lower-CVaR, alpha=.25', ylim=(0, 310))
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title('Learning curves; mean +/- 1 SE across 4 seeds')
    axes[1].axhline(cfg['horizon'], color='black', lw=.7, ls='--', label='Horizon ceiling')
    axes[1].set_xticks(range(len(cfg['methods'])), [labels[m] for m in cfg['methods']], rotation=15)
    axes[1].set(ylabel='Final estimated task lower-CVaR', ylim=(0, 310))
    axes[1].set_title('Fixed final endpoint; each dot is one training seed')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('CartPole domain randomization: no extra reward noise', fontsize=12)
    fig.tight_layout()
    fig.savefig(out/'learning_and_final.png', dpi=180)
    plt.close(fig)
    summary = {
        'source_result_sha256': hashlib.sha256((HERE/'run_02/results.json').read_bytes()).hexdigest(),
        'status': 'completed', 'scientific_protocol_unchanged': True,
        'primary_endpoint': cfg['primary_endpoint'],
        'method_summaries': data['summary'], 'paired_contrasts': data['paired_contrasts'],
        'learning_curves': curve_data,
        'final_task_cvar_min_over_all_16_runs': min(r['final']['task_lower_cvar'] for r in data['runs']),
        'final_task_cvar_max_over_all_16_runs': max(r['final']['task_lower_cvar'] for r in data['runs']),
        'live_training_steps_min': min(r['training_live_steps'] for r in data['runs']),
        'live_training_steps_max': max(r['training_live_steps'] for r in data['runs']),
        'limitations': [
            'Task lower-CVaR is estimated by 16 repeated returns per held-out task, not known exactly.',
            'Only four training seeds; intervals and curves are descriptive.',
            'Trajectory budget is matched; live environment step count differs and padding is excluded.',
            'Cross-fitting removes own-rollout dependence of selection, not all finite-inner-sample task ranking error.',
            'No additional noise or harder task range was selected after observing these results.',
            'Near-horizon performance would make this a weak test of practical superiority despite genuine learning.'
        ]
    }
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (out/'artifact_manifest.json').write_text(json.dumps({str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.iterdir() if p.is_file()}, indent=2), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ['final_task_cvar_min_over_all_16_runs', 'final_task_cvar_max_over_all_16_runs',
                                            'live_training_steps_min', 'live_training_steps_max']}, indent=2))


if __name__ == '__main__':
    main()
