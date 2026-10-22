"""Figures from proved population identities and frozen confirmation data.

No new environment samples, tuning, or claim of learned policy performance.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 180})


def boundary(p, eta_real):
    gamma = .8
    c = np.sqrt(p / (1 - gamma * (1 - p) ** 2))
    critical = np.sqrt(1 - c * c)
    low, high = np.sqrt(3 / 8), .9
    length = np.sqrt(gamma * p)
    a = low * c - np.sqrt(1 - low * low) * critical
    b = high * c - np.sqrt(1 - high * high) * critical
    # Affine reward image .5 + .2 Z; all rewards are in [0,1].
    A, B = -.2 * length * a, .2 * length * b
    if p >= .5:
        unconstrained = safe = 0.
    else:
        unconstrained = A * B / (A + B)
        safe = max(unconstrained, B - B * eta_real / A)
    return critical, unconstrained, safe


def main():
    folder = HERE / 'figures'
    folder.mkdir(exist_ok=True)
    ps = np.concatenate([np.linspace(.4, .49999, 401), [.5],
                         np.linspace(.50001, .6, 401)])
    values = np.asarray([boundary(p, 0.) for p in ps])
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1), layout='constrained')
    ax = axes[0]
    ax.axvspan(.4, .5, color='#f3d7c8', alpha=.65)
    ax.axvspan(.5, .6, color='#cfe7dc', alpha=.7)
    ax.plot(ps, values[:, 0], color='#245b8c', lw=2.5, label='Critical correlation')
    ax.axhline(np.sqrt(3/8), color='#555555', ls='--', label='Known lower correlation')
    ax.axvline(.5, color='#888888', lw=1)
    ax.text(.406, .554, 'Only the reference\nis exactly safe', va='bottom', fontsize=9)
    ax.text(.513, .652, 'Strict improvement\nis possible', va='bottom', fontsize=9)
    ax.set(xlim=(.4, .6), ylim=(.54, .69), xlabel='Unknown transition parameter p',
           ylabel='Correlation', title='A. A genuine MDP has a sharp feasibility boundary')
    ax.legend(loc='upper left', fontsize=8)
    ax = axes[1]
    left = ps < .5
    ax.plot(ps[left], values[left, 2], color='#b14835', lw=2.5, label='Exact safety')
    ax.plot(ps[~left], values[~left, 2], color='#b14835', lw=2.5)
    jump = boundary(.5 - 1e-10, 0.)[2]
    ax.scatter([.5], [jump], facecolors='white', edgecolors='#b14835', zorder=5)
    ax.scatter([.5], [0], color='#b14835', zorder=5)
    for eta, color in [(.002, '#267a9e'), (.01, '#309469')]:
        curve = [boundary(p, eta)[2] for p in ps]
        ax.plot(ps, curve, lw=2, color=color, label=f'Safety loss allowed: {eta:g}')
    ax.plot(ps, values[:, 1], color='#333333', lw=1.5, ls='--', label='No safety constraint')
    ax.axvline(.5, color='#888888', lw=1)
    ax.set(xlim=(.4, .6), ylim=(-.002, .073), xlabel='Unknown transition parameter p',
           ylabel='Optimal robust-value regret', title='B. A positive safety tolerance removes the jump')
    ax.legend(loc='upper right', fontsize=8)
    fig.suptitle('Population theorem: bounded true rewards in [0,1], all reference occupancies >= 0.16', fontsize=11)
    for extension in ['png', 'pdf']:
        fig.savefig(folder / f'boundary_and_safety_tolerance.{extension}')
    plt.close(fig)

    result = json.loads((HERE/'interval_confirmation_results.json').read_text(encoding='utf8'))
    labels = {'state_only':'State-only proxy', 'action_only':'Action-only proxy',
              'controlled_rare':'Controlled rare action', 'mixed_beta_half':'Mixed proxy'}
    colors = {'state_only':'#245b8c', 'action_only':'#309469',
              'controlled_rare':'#b16a30', 'mixed_beta_half':'#8461a5'}
    fig, ax = plt.subplots(figsize=(8.2, 4.7), layout='constrained')
    for name in labels:
        groups = sorted([g for g in result['groups'] if g['case']==name], key=lambda g:g['per_row_n'])
        x = [4*g['per_row_n'] for g in groups]
        y = [g['two_state']['certified_fraction'] for g in groups]
        ax.plot(x, y, marker='o', ms=5, color=colors[name], label=labels[name], lw=2)
    ax.set_xscale('log', base=2)
    budgets = [32, 128, 512, 2048, 8192]
    ax.set_xticks(budgets, [str(x) for x in budgets])
    ax.set(xlabel='Cumulative transition queries per case-seed run (4 rows)',
           ylabel='Fraction with a feasibility certificate (64 seeds)',
           ylim=(-.05, 1.1), title='Fresh-seed confirmation of the fixed two-state diagnostic')
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='upper left', fontsize=9)
    fig.text(.51, -.11, 'All runs generate the full budget. No selected policy is certified.\n'
             '0 observed false certificates; the mixed case remains unresolved.', ha='center', fontsize=9)
    for extension in ['png','pdf']:
        fig.savefig(folder / f'fresh_seed_feasibility_certificates.{extension}', bbox_inches='tight')
    plt.close(fig)
    inputs = [HERE/'make_research_figures.py', HERE/'interval_confirmation_results.json']
    metadata = {'environment_queries':0, 'boundary_curves':'proved population identities, not sampled estimates',
                'reward_scale':'.5 + .2 Z, with mean .5 and standard deviation .2 under q',
                'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                'final_certificate_counts':{name:next(g['two_state']['certified_count'] for g in result['groups']
                                            if g['case']==name and g['per_row_n']==2048) for name in labels}}
    (folder/'figure_provenance.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    print(json.dumps(metadata, indent=2))


if __name__=='__main__':
    main()
