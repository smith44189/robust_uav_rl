"""Summarize the fixed-policy paired-prior diagnostic; no additional solves."""
from collections import Counter
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parent


def span(xs):
    xs = list(xs)
    return dict(minimum=min(xs), maximum=max(xs), mean=sum(xs) / len(xs))


def summarize(rows, kind):
    answer = {}
    for prior in ['tight', 'wide']:
        fits = [r['fits'][prior] for r in rows]
        certificates = [f[kind + '_certificate'] for f in fits]
        scores = [f[kind + '_actual_score'] for f in fits]
        answer[prior] = dict(runs=len(rows),
            safety_certified=sum(c['safety_certified'] for c in certificates),
            joint_certified=sum(c['joint_certified'] for c in certificates),
            certificate_excess=span(c['regret_excess_upper'] for c in certificates),
            certificate_safety_margin=span(c['safety_lower'] + .003 for c in certificates),
            actual_safe=sum(s['actual_safe'] for s in scores),
            actual_population_joint_success=sum(s['population_joint_sufficient_success'] for s in scores),
            actual_definite_performance_failure=sum(s['definite_performance_failure'] for s in scores),
            actual_performance_unresolved=sum(not s['population_joint_sufficient_success']
                                             and not s['definite_performance_failure'] for s in scores),
            actual_excess_upper=span(s['regret_excess_upper'] for s in scores))
    answer['wide_to_tight_joint_outcomes'] = dict(Counter(
        f"{int(r['fits']['wide'][kind + '_certificate']['joint_certified'])}->{int(r['fits']['tight'][kind + '_certificate']['joint_certified'])}"
        for r in rows))
    answer['wide_minus_tight_excess'] = span(
        r['fits']['wide'][kind + '_certificate']['regret_excess_upper'] -
        r['fits']['tight'][kind + '_certificate']['regret_excess_upper'] for r in rows)
    return answer


def main():
    data = json.loads((ROOT / 'results.json').read_text(encoding='utf-8'))
    rows = data['pairs']
    groups = []
    for source in ['tight', 'wide']:
        for theta in [-.08, .08]:
            selected = [r for r in rows if r['source_arm'] == source and r['theta_evaluation_only'] == theta]
            assert len(selected) == 4
            groups.append(dict(source_arm=source, theta=theta, row_budget=32768,
                fixed_policy=summarize(selected, 'fixed_policy'),
                selection_within_fixed_bank=summarize(selected, 'bank_selected')))
    out = dict(status='completed', paired_streams=16, fixed_row_budget=32768,
        primary=summarize(rows, 'fixed_policy'), secondary=summarize(rows, 'bank_selected'), groups=groups,
        observed_rectangle_nested=sum(r['rectangle_nested'] for r in rows),
        rectangle_coverage=sum(r['fits'][p]['model_rectangle_covered'] for r in rows for p in ['tight', 'wide']),
        phi_retained_prior_fraction={p: span(
            (r['fits'][p]['confidence']['phi_interval'][1] - r['fits'][p]['confidence']['phi_interval'][0]) / (2 * w)
            for r in rows) for p, w in [('tight', .0003), ('wide', .006)]},
        theta_width={p: span(r['fits'][p]['confidence']['theta_interval'][1] -
                            r['fits'][p]['confidence']['theta_interval'][0] for r in rows) for p in ['tight', 'wide']},
        selected_names={p: dict(Counter(r['fits'][p]['bank_selected_candidate'] for r in rows)) for p in ['tight', 'wide']},
        maximum_original_prior_replay_error=data['maximum_original_prior_replay_error'],
        new_environment_observations=0, nominal_candidate_optimizations=0,
        LP_solutions=sum(data['LPs'].values()),
        scope='Exploratory fixed-policy and fixed-bank comparisons; 16 dependent prior pairs, not 32 independent runs.')
    (ROOT / 'summary.json').write_text(json.dumps(out, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(out, indent=2), flush=True)

    # Static scientific figure for the appendix; it contains all sixteen pairs.
    os.environ['MPLCONFIGDIR'] = str(ROOT / 'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    colors = {-.08: '#2166ac', .08: '#c65b18'}
    for ax, kind, title in zip(axes, ['fixed_policy', 'bank_selected'],
                               ['Same saved policy', 'Selection within the same saved bank']):
        for row in rows:
            color = colors[row['theta_evaluation_only']]
            marker = 'o' if row['source_arm'] == 'tight' else 's'
            vals = [row['fits'][p][kind + '_certificate']['regret_excess_upper'] for p in ['tight', 'wide']]
            assert min(vals) > 0
            ax.plot([0, 1], vals, color=color, alpha=.5, linewidth=.9)
            for x, p, y in zip([0, 1], ['tight', 'wide'], vals):
                passed = row['fits'][p][kind + '_certificate']['joint_certified']
                ax.scatter(x, y, marker=marker, color=color, facecolors=color if passed else 'white',
                           s=27, linewidth=.8, zorder=3)
        ax.axhline(.02, color='#444444', linestyle='--', linewidth=1)
        ax.set_xticks([0, 1], ['Narrow prior', 'Wide prior'])
        ax.set_yscale('log')
        ax.set_xlim(-.18, 1.18)
        ax.set_title(title, fontsize=10)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Certified excess robust-value regret (log scale)')
    legend = [Line2D([0], [0], color=colors[t], label=f'True theta = {t:+.2f}') for t in [-.08, .08]]
    legend += [Line2D([0], [0], color='#444444', linestyle='--', label='Performance tolerance 0.02')]
    fig.legend(handles=legend, loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.suptitle('Same counts, n = 32,768 per row, true phi = 0; 16 paired streams', fontsize=11)
    fig.text(.5, .105, 'Filled: joint certificate. Circles: source narrow bank. Squares: source wide bank.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=[0, .13, 1, .94])
    fig.savefig(ROOT / 'paired_prior_certificates.png', dpi=180)
    fig.savefig(ROOT / 'paired_prior_certificates.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
