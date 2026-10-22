"""Aggregate the completed Phase-6 matched runs and the cube ablation.

The unit of replication for the main experiment is the policy-training seed.
Episode means are first computed inside each policy seed, then averaged across
the five policy seeds.  This avoids presenting 250 evaluation episodes as 250
independently trained policies.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"
OUT = Path(__file__).with_name("completed_full_results_2026-09-14")

ARMS = ("clean_sq", "dr30_sq", "rarl30", "rddpg30")
ARM_LABELS = {
    "clean_sq": "A Clean single-Q",
    "dr30_sq": "B Uniform-DR single-Q",
    "rarl30": "C RARL (eta=0)",
    "rddpg30": "D RDDPG (eta=2)",
}
SCENARIOS = (
    "clean",
    "uniform",
    "delayed",
    "reverse",
    "horizontal",
    "vertical_up",
    "vertical_down",
    "box_half",
    "box_double",
    "box_isotropic",
)
PRIMARY = ("clean", "uniform", "delayed", "reverse")
ATTACK_PRIMARY = ("uniform", "delayed", "reverse")


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def mean(xs):
    return statistics.fmean(xs)


def sample_sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else float("nan")


def fmt(x, digits=0):
    if isinstance(x, float) and math.isnan(x):
        return "NA"
    return f"{x:,.{digits}f}"


def selected_update(row):
    return int(row["score"][3])


def scenario_mean(episodes, scenario, metric):
    values = [episode_value(e, metric) for e in episodes if e["scenario"] == scenario]
    if not values:
        raise ValueError(f"No episodes for scenario={scenario}")
    return mean(values)


def multi_scenario_mean(episodes, scenarios, metric):
    # Every scenario has the same number of evaluation episodes.
    values = [episode_value(e, metric) for e in episodes if e["scenario"] in scenarios]
    if not values:
        raise ValueError(f"No episodes for scenarios={scenarios}")
    return mean(values)


def episode_value(episode, metric):
    if metric == "operational_failure":
        return float(bool(episode["terminated"]) or not bool(episode["took_off"]))
    return float(episode[metric])


def load_legacy_runs():
    data = {}
    selections = {}
    for seed in range(1, 6):
        exp = EXPERIMENTS / f"phase6_fourarm_full_s{seed}_20260911"
        selection = load_json(exp / "evaluation_operational" / "selection.json")
        selections[seed] = {r["arm"]: r for r in selection["runs"]}
        for arm in ARMS:
            test = load_json(exp / "evaluation_operational" / "test" / f"{arm}_s{seed}.json")
            data[(seed, arm)] = test
    return data, selections


def aggregate_seed_means(data, scenarios, metric):
    result = {}
    for arm in ARMS:
        seed_values = [
            multi_scenario_mean(data[(seed, arm)]["episodes"], scenarios, metric)
            for seed in range(1, 6)
        ]
        result[arm] = {"mean": mean(seed_values), "sd": sample_sd(seed_values), "seeds": seed_values}
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, selections = load_legacy_runs()

    # A compact visual of policy-seed variability.  Lines connect the same arm
    # only to aid reading; policy seeds are independent categorical replicates.
    try:
        import matplotlib.pyplot as plt

        colors = dict(clean_sq="#4c78a8", dr30_sq="#f58518", rarl30="#54a24b", rddpg30="#e45756")
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
        panels = (
            ("J_user", 1.0, "Primary-scenario J_user", "lower is better"),
            ("mission_success", 100.0, "Mission success (%)", "higher is better"),
            ("operational_failure", 100.0, "Operational failure (%)", "lower is better"),
        )
        for ax, (metric, scale, title, subtitle) in zip(axes, panels):
            for arm in ARMS:
                ys = [scale * multi_scenario_mean(data[(s, arm)]["episodes"], PRIMARY, metric)
                      for s in range(1, 6)]
                ax.plot(range(1, 6), ys, marker="o", linewidth=1.7,
                        color=colors[arm], label=ARM_LABELS[arm])
            ax.set_title(f"{title}\n({subtitle})")
            ax.set_xlabel("policy-training seed")
            ax.set_xticks(range(1, 6))
            ax.grid(alpha=.25)
        axes[0].set_ylabel("value")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
        fig.tight_layout(rect=(0, .12, 1, 1))
        fig.savefig(OUT / "policy_seed_variability.png", dpi=180)
        plt.close(fig)
    except ImportError:
        pass

    # Long-form per-policy-seed results, useful for auditing and later plotting.
    long_rows = []
    for seed in range(1, 6):
        for arm in ARMS:
            episodes = data[(seed, arm)]["episodes"]
            for scenario in SCENARIOS:
                long_rows.append(
                    {
                        "policy_seed": seed,
                        "arm": arm,
                        "scenario": scenario,
                        "J_user": scenario_mean(episodes, scenario, "J_user"),
                        "mission_success": scenario_mean(episodes, scenario, "mission_success"),
                        "took_off": scenario_mean(episodes, scenario, "took_off"),
                        "mean_error_m": scenario_mean(episodes, scenario, "mean_error_m"),
                        "final_error_m": scenario_mean(episodes, scenario, "final_error_m"),
                    }
                )
    with (OUT / "legacy_box_seed_scenario_means.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=long_rows[0].keys())
        writer.writeheader()
        writer.writerows(long_rows)

    lines = [
        "# Completed Phase-6 matched experiment results",
        "",
        "Main experiment: five independently trained policy seeds, box `(1, 1, 0.3)`, "
        "50 held-out evaluation episodes per scenario and policy seed. Values below are "
        "means across policy-seed means; `±` is the sample standard deviation across the five policy seeds.",
        "",
        "## Selected checkpoints",
        "",
        "| Policy seed | A Clean | B Uniform DR | C RARL eta=0 | D RDDPG eta=2 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for seed in range(1, 6):
        vals = [selected_update(selections[seed][a]) // 1000 for a in ARMS]
        lines.append(f"| {seed} | {vals[0]}k | {vals[1]}k | {vals[2]}k | {vals[3]}k |")

    lines += ["", "## Primary-scenario aggregate", ""]
    for metric, label, digits in (
        ("J_user", "J_user (lower is better)", 0),
        ("mission_success", "Mission success (higher is better)", 3),
        ("took_off", "Takeoff fraction (higher is better)", 3),
        ("operational_failure", "Operational failure: termination or no takeoff (lower is better)", 3),
        ("mean_error_m", "Mean position error, m (lower is better)", 2),
    ):
        agg = aggregate_seed_means(data, PRIMARY, metric)
        lines += [f"### {label}", "", "| Arm | Mean ± SD across policy seeds | Per-seed values |", "|---|---:|---|"]
        for arm in ARMS:
            x = agg[arm]
            scale = 100 if metric in ("mission_success", "took_off", "operational_failure") else 1
            suffix = "%" if scale == 100 else ""
            lines.append(
                f"| {ARM_LABELS[arm]} | {fmt(x['mean']*scale, digits)} ± {fmt(x['sd']*scale, digits)}{suffix} | "
                + ", ".join(fmt(v * scale, digits) for v in x["seeds"])
                + " |"
            )
        lines.append("")

    lines += ["## Scenario detail: J_user / mission success", ""]
    header = "| Scenario | " + " | ".join(ARM_LABELS[a] for a in ARMS) + " |"
    lines += [header, "|---|" + "---:|" * len(ARMS)]
    for scenario in SCENARIOS:
        cells = []
        for arm in ARMS:
            js = [scenario_mean(data[(s, arm)]["episodes"], scenario, "J_user") for s in range(1, 6)]
            ms = [scenario_mean(data[(s, arm)]["episodes"], scenario, "mission_success") for s in range(1, 6)]
            cells.append(f"{fmt(mean(js),0)} / {fmt(100*mean(ms),1)}%")
        lines.append("| " + scenario + " | " + " | ".join(cells) + " |")

    lines += ["", "## Paired effect decomposition on primary scenarios", ""]
    contrasts = (("clean_sq", "dr30_sq", "B - A"), ("dr30_sq", "rarl30", "C - B"), ("rarl30", "rddpg30", "D - C"))
    lines += [
        "Negative J difference is an improvement. Mission-success difference is percentage points.",
        "",
        "| Contrast | Mean paired ΔJ (95% t-CI) | J wins / 5 seeds | Mean paired Δsuccess (95% t-CI) | Success wins / ties / losses |",
        "|---|---:|---:|---:|---:|",
    ]
    for base, new, label in contrasts:
        jd, md = [], []
        for seed in range(1, 6):
            e0, e1 = data[(seed, base)]["episodes"], data[(seed, new)]["episodes"]
            jd.append(multi_scenario_mean(e1, PRIMARY, "J_user") - multi_scenario_mean(e0, PRIMARY, "J_user"))
            md.append(100 * (multi_scenario_mean(e1, PRIMARY, "mission_success") - multi_scenario_mean(e0, PRIMARY, "mission_success")))
        jwin = sum(x < 0 for x in jd)
        swin = sum(x > 0 for x in md)
        stie = sum(abs(x) < 1e-12 for x in md)
        sloss = sum(x < 0 for x in md)
        jse = sample_sd(jd) / math.sqrt(len(jd))
        mse = sample_sd(md) / math.sqrt(len(md))
        # t(0.975, df=4); the policy seed, rather than the episode, is the replicate.
        jci = (mean(jd) - 2.776 * jse, mean(jd) + 2.776 * jse)
        mci = (mean(md) - 2.776 * mse, mean(md) + 2.776 * mse)
        lines.append(
            f"| {label} | {fmt(mean(jd),0)} [{fmt(jci[0],0)}, {fmt(jci[1],0)}] | {jwin}/5 | "
            f"{fmt(mean(md),1)} pp [{fmt(mci[0],1)}, {fmt(mci[1],1)}] | {swin}/{stie}/{sloss} |"
        )
        lines.append(f"| ↳ per seed | " + ", ".join(fmt(x,0) for x in jd) + " |  | " + ", ".join(fmt(x,1) for x in md) + " |  |")

    # Cube ablation: seed 1 only. Cross-evaluate each policy on legacy and cube boxes.
    cube_exp = EXPERIMENTS / "phase6_cube_s1_20260911"
    cube_selection = {r["arm"]: r for r in load_json(cube_exp / "evaluation_operational" / "selection.json")["runs"]}
    cube = {
        arm: load_json(cube_exp / "evaluation_operational" / "test" / f"{arm}_s1.json")
        for arm in ("dr30_sq", "rarl30", "rddpg30")
    }
    lines += [
        "",
        "## Cube `(1, 1, 1)` training ablation (policy seed 1 only)",
        "",
        "The held-out direction and target seeds are matched. Legacy-trained policies use `uniform` for "
        "the legacy box and `box_isotropic` for the cube. Cube-trained policies use `box_legacy` and `uniform`, respectively.",
        "",
        "| Arm | Selected update | Train legacy → test legacy | Train cube → test legacy | Train legacy → test cube | Train cube → test cube |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("dr30_sq", "rarl30", "rddpg30"):
        legacy_ep = data[(1, arm)]["episodes"]
        cube_ep = cube[arm]["episodes"]
        vals = (
            scenario_mean(legacy_ep, "uniform", "J_user"),
            scenario_mean(cube_ep, "box_legacy", "J_user"),
            scenario_mean(legacy_ep, "box_isotropic", "J_user"),
            scenario_mean(cube_ep, "uniform", "J_user"),
        )
        lines.append(
            f"| {ARM_LABELS[arm]} | {selected_update(cube_selection[arm])//1000}k | "
            + " | ".join(fmt(v, 0) for v in vals)
            + " |"
        )

    lines += ["", "### Cube ablation mission success", "", "| Arm | L→L | C→L | L→C | C→C |", "|---|---:|---:|---:|---:|"]
    for arm in ("dr30_sq", "rarl30", "rddpg30"):
        legacy_ep = data[(1, arm)]["episodes"]
        cube_ep = cube[arm]["episodes"]
        vals = (
            scenario_mean(legacy_ep, "uniform", "mission_success"),
            scenario_mean(cube_ep, "box_legacy", "mission_success"),
            scenario_mean(legacy_ep, "box_isotropic", "mission_success"),
            scenario_mean(cube_ep, "uniform", "mission_success"),
        )
        lines.append("| " + ARM_LABELS[arm] + " | " + " | ".join(f"{100*v:.1f}%" for v in vals) + " |")

    report = "\n".join(lines) + "\n"
    (OUT / "aggregate_report.md").write_text(report, encoding="utf-8")
    print(f"Wrote {OUT / 'aggregate_report.md'}")


if __name__ == "__main__":
    main()
