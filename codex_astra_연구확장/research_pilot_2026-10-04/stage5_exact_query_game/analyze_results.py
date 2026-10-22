"""Summarize resource-admissible finite-game results and a posthoc schedule check."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis_01"


def main():
    OUT.mkdir(exist_ok=False)
    primary = json.loads((ROOT / "run_02/results.json").read_text())
    supplement = json.loads((ROOT / "mixed_schedule_run_01/results.json").read_text())
    valid = [r for r in primary if r["status"] == "completed" and not r.get("resource_limit_exceeded", False)]
    h3 = [r for r in valid if r["spec"]["horizon"] == 3]
    assert len(h3) == 36
    methods = list(h3[0]["methods"])
    names = {"full_history_optimal": "Full-history optimum", "best_fixed_schedule": "Best fixed schedule",
             "online_uniform_schedule": "Online uniform schedule", "query_only_dp": "Query-only Bayesian DP",
             "support_lookahead_1": "Support lookahead 1", "support_lookahead_2": "Support lookahead 2"}
    aggregate = {}
    for name in methods:
        gaps = [r["methods"][name]["value"] - r["methods"]["full_history_optimal"]["value"] for r in h3]
        aggregate[name] = {"equal_to_optimum_cases": sum(abs(g) < 1e-7 for g in gaps),
                           "max_absolute_excess": max(gaps), "mean_absolute_excess": float(np.mean(gaps))}
    focused = []
    for r in supplement:
        full, mix, fixed = r["full_history_optimum"], r["value"], r["best_deterministic_fixed"]
        focused.append({"case_id": r["case_id"], "full": full, "private_mixture": mix, "fixed": fixed,
                        "remaining_gap": mix - full,
                        "full_reduction_vs_fixed_percent": 100 * (fixed - full) / fixed,
                        "full_reduction_vs_mixture_percent": 100 * (mix - full) / mix,
                        "mixture_closes_deterministic_gap_fraction": (fixed - mix) / (fixed - full) if fixed - full > 1e-7 else None})
    summary = {"main_cases_attempted": len(primary), "main_cases_resource_admissible": len(valid),
               "censored_cases": [r["case_id"] for r in primary if r not in valid],
               "h3_cases": len(h3), "h3_method_summary": aggregate, "supplement_cases": focused,
               "supplement_remaining_positive_gaps": sum(r["remaining_gap"] > 1e-7 for r in focused),
               "primary_fixed_schedule_strict_gaps": [r["case_id"] for r in h3 if r["methods"]["best_fixed_schedule"]["excess_over_optimum"] > 1e-7],
               "highest_primary_relative_reduction_vs_fixed": max(100 * r["methods"]["best_fixed_schedule"]["excess_over_optimum"] / r["methods"]["best_fixed_schedule"]["value"] for r in h3),
               "interpretation": "Finite known-game numerical planning results, not learned-policy gains; supplementary schedule mixture is posthoc and only H3 C1"}
    (OUT / "analysis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    # Complete 36-case grid, preserving task-specific cost scales.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    colors = ["#37856a", "#287bb7", "#d27a2a"]
    for i, p in enumerate([.1, .25]):
        for j, task in enumerate(["uniform", "delayed"]):
            ax = axes[i, j]
            for c, color in enumerate(colors):
                rows = [next(r for r in h3 if r["task"] == task and r["spec"]["p"] == p and
                             r["spec"]["attack_budget"] == c and r["spec"]["query_budget"] == b) for b in range(3)]
                ax.plot(range(3), [r["methods"]["full_history_optimal"]["value"] for r in rows],
                        color=color, marker="o", label=f"C={c}, full-history")
                ax.plot(range(3), [r["methods"]["best_fixed_schedule"]["value"] for r in rows],
                        color=color, marker="x", ls="--", label=f"C={c}, fixed schedule")
            ax.set(title=f"p={p:g}, {task} task", xlabel="Trusted query budget B", ylabel="Worst-case expected loss",
                   xticks=[0, 1, 2])
            ax.grid(alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Horizon 3: exact game versus reoptimized fixed query schedules", fontsize=13)
    fig.tight_layout(rect=(0, .09, 1, .96))
    fig.savefig(OUT / "query_budget.png", dpi=180)
    fig.savefig(OUT / "query_budget.svg")
    plt.close(fig)
    # Distinguish adaptive decisions from merely randomizing a fixed schedule.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.3))
    for i, p in enumerate([.1, .25]):
        for j, task in enumerate(["uniform", "delayed"]):
            ax = axes[i, j]
            selected = [next(r for r in supplement if r["spec"]["p"] == p and r["task"] == task and
                             r["spec"]["query_budget"] == b) for b in (1, 2)]
            for offset, key, color, label in [(-.24, "full_history_optimum", "#287bb7", "Full-history optimum"),
                                              (0, "value", "#e29b35", "Optimal private fixed-schedule mixture"),
                                              (.24, "best_deterministic_fixed", "#8a8f98", "Best deterministic fixed schedule")]:
                ax.bar(np.arange(2) + offset, [r[key] for r in selected], width=.23, color=color, label=label)
            ax.set(title=f"p={p:g}, {task} task", xticks=[0, 1], xticklabels=["B=1", "B=2"],
                   ylabel="Worst-case expected loss")
            ax.grid(axis="y", alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1, frameon=False)
    fig.suptitle("Posthoc mechanism check: H=3, attack budget C=1", fontsize=13)
    fig.tight_layout(rect=(0, .14, 1, .96))
    fig.savefig(OUT / "schedule_mixture.png", dpi=180)
    fig.savefig(OUT / "schedule_mixture.svg")
    plt.close(fig)
    # Markdown table is generated from actual values for report cross-checking.
    lines = ["| Case | Full optimum | Private mixture | Best fixed | Full vs mixture reduction |",
             "|---|---:|---:|---:|---:|"]
    for r in focused:
        lines.append(f"| {r['case_id']} | {r['full']:.8f} | {r['private_mixture']:.8f} | {r['fixed']:.8f} | {r['full_reduction_vs_mixture_percent']:.2f}% |")
    (OUT / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
