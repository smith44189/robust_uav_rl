"""Summarize frozen Stage6 results and draw figures; no game solving or fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
TOL = 1e-7


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "analysis_01")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "run_01/results.json"
    data = json.loads(source.read_text(encoding="utf8"))
    rows = []
    for case in data:
        full = case["references"]["full_history_optimal"]["value"]
        mix = case["references"]["private_fixed_mixture"]["value"]
        values = {f"{rule}__{control}": record["value"]
                  for rule, controls in case["rules"].items()
                  for control, record in controls.items()}
        simple = values["alarm__simple_certificate_control"]
        row = dict(case_id=case["case_id"], split=case["split"], spec=case["spec"],
                   full=full, private_mixture=mix, **values,
                   alarm_optimal_excess_fraction=(values["alarm__optimal_control"] - full) / full,
                   simple_gap_recovery=(mix - simple) / (mix - full) if mix-full > TOL else None)
        rows.append(row)
    counts = {}
    for split in ("all", "existing", "new_parameters"):
        group = [r for r in rows if split == "all" or r["split"] == split]
        counts[split] = dict(cases=len(group),
            alarm_with_optimal_control_matches_full=sum(abs(r["alarm__optimal_control"]-r["full"])<=TOL for r in group),
            alarm_with_simple_control_matches_full=sum(abs(r["alarm__simple_certificate_control"]-r["full"])<=TOL for r in group),
            alarm_with_simple_control_beats_private_mixture=sum(r["alarm__simple_certificate_control"] < r["private_mixture"]-TOL for r in group),
            alarm_and_stop_optimal_values_match=sum(abs(r["alarm__optimal_control"]-r["alarm_stop_certified__optimal_control"])<=TOL for r in group),
            alarm_and_stop_simple_values_match=sum(abs(r["alarm__simple_certificate_control"]-r["alarm_stop_certified__simple_certificate_control"])<=TOL for r in group))
    strongest = next(r for r in rows if r["case_id"] == "h3_p10_delayed_c1_b1")
    summary = dict(status="completed", tolerance=TOL, source_sha256=sha(source),
        analysis_source_sha256=sha(Path(__file__)), counts=counts, strongest_case=strongest,
        largest_alarm_relative_excess=max(rows, key=lambda r:r["alarm_optimal_excess_fraction"]),
        interpretation="Finite known models; no statistical confidence intervals or universal policy claim. LP control retains full history.", rows=rows)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    lines = ["| 구분 | p | 비용 가중치 | B | 전체 최적 | 고정 일정 비공개 혼합 | alarm+최적 제어 | alarm+인증 제어 | alarm+인증 무시 |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        spec = r["spec"]
        v = [r["full"], r["private_mixture"], r["alarm__optimal_control"], r["alarm__simple_certificate_control"], r["alarm__simple_drop_certificate"]]
        lines.append("| " + " | ".join(["기존" if r["split"]=="existing" else "새 조건", str(spec["p"]), str(spec["weights"]), str(spec["query_budget"])] + [f"{x:.8f}" for x in v]) + " |")
    (out / "all_cases_table.md").write_text("\n".join(lines)+"\n", encoding="utf8")

    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                         "savefig.dpi":170, "svg.fonttype":"none"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained", gridspec_kw={"width_ratios":[1.3,1]})
    ax=axes[0]
    names=["Private fixed\nschedule mixture", "Full optimum", "Alarm query +\noptimal control", "Alarm query +\ncertificate rule", "Alarm query +\nignore certificate"]
    values=[strongest[k] for k in ("private_mixture","full","alarm__optimal_control","alarm__simple_certificate_control","alarm__simple_drop_certificate")]
    colors=["#74859A","#1B756E","#368F8B","#548BC0","#B87957"]
    ax.bar(np.arange(5),values,color=colors,width=.7)
    for i,v in enumerate(values): ax.text(i,v+.004,f"{v:.6f}",ha="center",fontsize=9)
    ax.set(xticks=np.arange(5),xticklabels=names,ylim=(0,.24),ylabel="Worst-case expected loss (lower is better)",title="Largest Stage5 gap: H=3, p=0.10, C=B=1")
    ax.tick_params(axis="x",labelsize=8)
    ax.text(.02,.96,"Weights (0.2, 0.2, 1.0); control cost 0.05",transform=ax.transAxes,va="top",fontsize=9)
    ax=axes[1]
    theory=json.loads((ROOT/"theory_probe_results.json").read_text(encoding="utf8"))
    theta=np.linspace(0,1,301)
    loss=np.maximum(.0682-.0171*theta,.05965)
    ax.plot(theta,loss,lw=2.5,color="#548BC0",label="Explicit one-coin policy family")
    ax.axhline(strongest["full"],color="#1B756E",ls="--",label="Full game optimum")
    ax.axvspan(.5,1,color="#548BC0",alpha=.1)
    ax.set(xlim=(0,1),ylim=(.057,.070),xlabel="First alarm query probability theta",ylabel="Worst-case expected loss (zoomed scale)",title="Exact calculation for one policy family")
    ax.text(.57,.06035,"Every theta in [0.5, 1]\nachieves 0.05965",fontsize=9)
    ax.legend(loc="upper right",fontsize=8)
    for extension in ("png","svg"): fig.savefig(out/f"strongest_case.{extension}")
    plt.close(fig)

    params=[r for r in rows if r["split"]=="new_parameters"]
    ps=[.05,.15,.35]; ws=[.1,.2,.5]
    matrix=np.array([[100*next(r["alarm_optimal_excess_fraction"] for r in params if r["spec"]["p"]==p and r["spec"]["weights"][0]==w) for w in ws] for p in ps])
    matrix[np.abs(matrix)<1e-7]=0
    fig,ax=plt.subplots(figsize=(6.8,4.8),layout="constrained")
    im=ax.imshow(matrix,cmap="YlOrRd",vmin=0,vmax=180)
    for i in range(3):
        for j in range(3): ax.text(j,i,f"{matrix[i,j]:.1f}%",ha="center",va="center",fontsize=15,color="white" if matrix[i,j]>110 else "black")
    ax.set(xticks=range(3),xticklabels=ws,yticks=range(3),yticklabels=ps,
           xlabel="Early-stage weight w: weights (w, w, 1)",ylabel="Process flip probability p",
           title="Alarm query with optimal full-history control\nRelative loss above the full optimum; H=3, C=B=1")
    fig.colorbar(im,ax=ax,label="100 x (alarm loss - optimal loss) / optimal loss")
    for extension in ("png","svg"):fig.savefig(out/f"new_parameter_limits.{extension}")
    plt.close(fig)
    print(json.dumps({"counts":counts,"strongest_gap_recovery":strongest["simple_gap_recovery"],
                      "worst_alarm_relative_excess":summary["largest_alarm_relative_excess"]["alarm_optimal_excess_fraction"]},indent=2))


if __name__ == "__main__":
    main()
