"""Read-only aggregation of the frozen varying-q run; no new observations."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    source = HERE / 'run_01/results.json'
    result = json.loads(source.read_text(encoding='utf-8'))
    audit = json.loads((HERE / 'audit_varying_q_learning.json').read_text(encoding='utf-8'))
    assert result['status'] == 'completed' and audit['status'] == 'passed'
    final = result['final_rows']
    selected = [row for row in final if row['method'] == 'certified_selection']
    assert len(selected) == 24
    groups = []
    for method in result['protocol']['methods']:
        rows = [row for row in final if row['method'] == method]
        groups.append({
            'method': method,
            'runs': len(rows),
            'actual_safe': sum(row['actual_safe'] for row in rows),
            'finite_joint_certified': sum(row['finite_joint_certified'] for row in rows),
            'population_joint_sufficient_success': sum(row['population_joint_sufficient_success'] for row in rows),
            'definite_performance_failure': sum(row['definite_performance_failure'] for row in rows),
            'population_regret_excess_lower_range': [min(row['regret_excess_lower'] for row in rows), max(row['regret_excess_lower'] for row in rows)],
            'population_regret_excess_upper_range': [min(row['regret_excess_upper'] for row in rows), max(row['regret_excess_upper'] for row in rows)],
        })
    assert [{k: g[k] for k in audit['final_groups'][0]} for g in groups] == audit['final_groups']
    stops = []
    for t in result['protocol']['private_parameters_sampling_evaluation_only']:
        rr = [row for row in selected if row['t_evaluation_only'] == t]
        stop_counts = Counter(row['row_budget'] for row in rr)
        stops.append({
            't_evaluation_only': t,
            'runs': len(rr),
            'stop_budget_counts': {str(k): v for k, v in sorted(stop_counts.items())},
            'actual_unique_observations': sum(row['row_budget'] for row in rr),
            'selected_candidates': dict(Counter(row['selected_candidate'] for row in rr)),
            'true_q_evaluation_only': result['true_q_evaluation_only'][str(t)],
        })
    coverage_misses = [
        {k: row[k] for k in ['case_index', 't_evaluation_only', 'seed', 'row_budget', 'finite_joint_certified']}
        for row in result['rows']
        if row['method'] == 'certified_selection' and not row['observed_model_confidence_covered']
    ]
    assert sum(s['actual_unique_observations'] for s in stops) == result['actual_unique_transitions'] == audit['raw_informative_row_observations_fully_RNG_replayed']
    summary = {
        'date': '2026-10-15', 'status': 'completed',
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'analysis_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'final_groups': groups, 'stops_by_true_parameter': stops,
        'actual_unique_informative_row_observations': result['actual_unique_transitions'],
        'known_other_rows_observations': 0,
        'checkpoints': audit['checkpoints'], 'cells': audit['model_cells'],
        'all_observed_confidence_coverage_runs': audit['all_observed_CP_coverage_runs'],
        'observed_coverage_misses': coverage_misses,
        'selected_candidate_counts': dict(Counter(row['selected_candidate'] for row in selected)),
        'matched_actual_prefixes_for_all_methods': True,
        'independent_baseline_first_stop_cost_comparison': False,
        'population_success_means_true_model_numeric_upper_bound_passes': True,
        'regret_intervals_not_exact_population_optima': True,
        'baseline_also_actual_joint_success_24_of_24': True,
        'algorithm_performance_superiority_established': False,
        'new_environment_observations': 0,
    }
    (HERE / 'analysis_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.1), gridspec_kw={'width_ratios': [1.6, 1]})
    names = ['Reference', 'Max ray', 'Half budget', 'Full budget', 'Scenario robust', 'Certified selection']
    x = np.arange(len(groups))
    for shift, field, color, label in [
        (-.18, 'finite_joint_certified', '#2b6cb0', 'Finite-data joint certificate'),
        (.18, 'population_joint_sufficient_success', '#d97706', 'Posthoc joint success confirmed'),
    ]:
        values = [group[field] for group in groups]
        bars = axes[0].bar(x + shift, values, width=.35, label=label, color=color)
        axes[0].bar_label(bars, padding=3, fontsize=9)
    axes[0].set_xticks(x, names, rotation=25, ha='right')
    axes[0].set_ylim(0, 29)
    axes[0].set_yticks([0, 8, 16, 24])
    axes[0].set_ylabel('Runs out of 24')
    axes[0].set_title('Same observed prefixes; same full eta-safe comparator')
    axes[0].legend(loc='upper left', frameon=False, fontsize=9)
    axes[0].grid(axis='y', alpha=.15)
    for case_index, stop in enumerate(stops):
        rows = [row for row in selected if row['case_index'] == case_index]
        for j, row in enumerate(rows):
            axes[1].scatter(case_index + (j - 3.5) * .024, row['row_budget'], s=32, color='#2b6cb0', zorder=3)
        for budget, count in stop['stop_budget_counts'].items():
            axes[1].annotate(f'{count} run(s)', (case_index + .14, int(budget)), fontsize=9, va='center')
    axes[1].set_yscale('log', base=2)
    budgets = result['protocol']['row_budgets']
    axes[1].set_yticks(budgets, [f'{b:,}' for b in budgets])
    axes[1].set_ylim(2048, 2097152)
    axes[1].set_xlim(-.4, 2.65)
    axes[1].set_xticks([0, 1, 2], ['t = -0.025', 't = 0', 't = +0.025'])
    axes[1].set_ylabel('Actual informative-row observations at stopping')
    axes[1].set_title('First joint certificate: 24 selected-policy runs')
    axes[1].grid(axis='y', alpha=.2)
    fig.suptitle('Varying reference occupancy: eta = 0.003, epsilon = 0.02', y=.99, fontsize=13)
    fig.text(.5, .025, 'Both scenario robust and certified selection pass posthoc in 24/24 runs. Certificate counts do not establish performance superiority.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .055, 1, .95])
    fig.savefig(HERE / 'varying_q_results.png', dpi=170)
    fig.savefig(HERE / 'varying_q_results.svg')
    plt.close(fig)
    print(json.dumps({'groups': groups, 'stops': stops, 'coverage_misses': coverage_misses}, indent=2))


if __name__ == '__main__':
    main()
