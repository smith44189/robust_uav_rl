"""Describe the frozen run, including the tied simple baseline."""
from pathlib import Path
import collections
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    source = HERE / 'run_01/results.json'
    r = json.loads(source.read_text(encoding='utf-8'))
    rows = r['final_rows']
    methods = r['protocol']['methods']
    eta = r['protocol']['learner']['eta']
    eps = r['protocol']['learner']['performance_epsilon']
    per_theta = []
    for theta in r['protocol']['true_thetas_sampling_evaluation_only']:
        rr = [x for x in rows if x['true_theta_evaluation_only'] == theta]
        selected = [x for x in rr if x['method'] == 'geometry_certified']
        per_theta.append({
            'theta_evaluation_only': theta,
            'stopping_row_counts': dict(collections.Counter(str(x['final_row_budget']) for x in r['stops'] if x['theta'] == theta)),
            'selected_candidates': dict(collections.Counter(x['selected_candidate_name'] for x in selected)),
            'methods': [{
                'method': method,
                'finite_joint_certified': sum(x['finite_joint_certified'] for x in rr if x['method'] == method),
                'actual_safe': sum(x['actual_safe'] for x in rr if x['method'] == method),
                'population_joint_sufficient_success': sum(x['population_joint_sufficient_success'] for x in rr if x['method'] == method),
                'definite_performance_failure': sum(x['definite_performance_failure'] for x in rr if x['method'] == method),
            } for method in methods],
        })
    selected = [x for x in rows if x['method'] == 'geometry_certified']
    ranges = {}
    for key in ['certificate_safety_lower', 'certificate_regret_excess_upper', 'actual_worst_utility',
                'regret_excess_lower', 'regret_excess_upper']:
        ranges[key] = [min(x[key] for x in selected), max(x[key] for x in selected)]
    checkpoint_groups = []
    for budget in r['protocol']['row_budgets']:
        for method in methods:
            rr = [x for x in r['rows'] if x['row_budget'] == budget and x['method'] == method]
            checkpoint_groups.append({'row_budget': budget, 'method': method, 'observed_runs': len(rr),
                                      'finite_joint_certified': sum(x['finite_joint_certified'] for x in rr)})
    summary = {
        'status': 'completed', 'run_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'final_groups': r['final_groups'], 'per_theta': per_theta, 'selected_ranges': ranges,
        'observed_checkpoint_groups': checkpoint_groups,
        'observed_confidence_violations_at_all_checkpoints': sum(not x['model_confidence_observed_covered'] for x in r['rows'] if x['method'] == 'geometry_certified'),
        'actual_unique_transitions': r['actual_unique_transitions'],
        'full_maximum_budget_counterfactual_transitions': r['full_maximum_budget_counterfactual_transitions'],
        'counterfactual_fraction_used': r['actual_unique_transitions'] / r['full_maximum_budget_counterfactual_transitions'],
        'counterfactual_is_not_a_baseline_cost_comparison': True,
        'adaptive_selection_sample_advantage_over_half_baseline_established': False,
        'normalized_eta': eta, 'normalized_performance_epsilon': eps,
        'bounded_reward_scale': r['protocol']['bounded_reward_scale'],
        'real_reward_eta': eta * r['protocol']['bounded_reward_scale'],
        'real_reward_epsilon': eps * r['protocol']['bounded_reward_scale'],
        'old_max_ray_sufficient_regime_eta_upper': eps ** 2 / 16,
        'outside_old_sufficient_regime_factor': eta / (eps ** 2 / 16),
        'nominal_max_ray_definite_population_failure_at_theta_minus_point1':
            sum(x['definite_performance_failure'] for x in rows if x['method'] == 'nominal_max_ray' and x['true_theta_evaluation_only'] == -.1),
        'new_environment_observations_for_analysis': 0,
        'no_unconditional_results_at_unobserved_final_budget': True,
    }
    (HERE / 'analysis_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

    labels = ['Reference', 'Max ray', 'Half budget', 'Full budget', 'Certified selection']
    colors = ['#64748b', '#a16207', '#2563eb', '#dc2626', '#15803d']
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.1), gridspec_kw={'width_ratios': [1, 1.15]})
    counts = [next(x['finite_joint_certified'] for x in r['final_groups'] if x['method'] == m) for m in methods]
    ax[0].barh(labels[::-1], counts[::-1], color=colors[::-1], height=.6)
    for y, count in enumerate(counts[::-1]):
        ax[0].text(count + .65, y, f'{count}/40', va='center', fontsize=10)
    ax[0].set_xlim(0, 47)
    ax[0].set_xlabel('Runs with a finite safety + performance certificate')
    ax[0].set_title('Same acquired data: 32,768 samples per row')
    ax[0].grid(axis='x', alpha=.2)
    for method, label, color, marker in zip(methods[1:], labels[1:], colors[1:], ['x', 'o', '^', 's']):
        rr = [x for x in rows if x['method'] == method]
        ax[1].scatter([-x['certificate_safety_lower'] for x in rr],
                      [x['certificate_regret_excess_upper'] for x in rr],
                      label=label, c=color, marker=marker, s=25, alpha=.7)
    ax[1].axvline(eta, color='#475569', linestyle='--', linewidth=1)
    ax[1].axhline(eps, color='#475569', linestyle='--', linewidth=1)
    ax[1].fill_between([0, eta], 0, eps, color='#16a34a', alpha=.055)
    ax[1].set(xlim=(0, .004), ylim=(0, .05), xlabel='Certified worst safety loss (normalized)',
              ylabel='Certified excess over full eta-safe optimum', title='A joint certificate lies below both limits')
    ax[1].legend(fontsize=8, loc='upper left')
    ax[1].grid(alpha=.15)
    fig.suptitle('Finite model-confidence validation in the declared orientation family', fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / 'finite_certification_results.png', dpi=180)
    fig.savefig(HERE / 'finite_certification_results.svg')
    plt.close(fig)
    print(json.dumps({'queries': summary['actual_unique_transitions'], 'groups': r['final_groups'],
                      'selected_ranges': ranges, 'observed_CI_violations': summary['observed_confidence_violations_at_all_checkpoints']}, indent=2))


if __name__ == '__main__':
    main()
