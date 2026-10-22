"""Paired total-cost, approval and retained-performance analysis.

All proposals and censored routes are included. Conditional-on-success costs
are never the primary endpoint. Primary and stress steps remain separate.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def interval(x):
    return np.quantile(x,[.025,.975]).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",default="run_confirmation_01")
    parser.add_argument("--output",default="analysis_confirmation_01")
    args = parser.parse_args()
    run, output = HERE/args.run,HERE/args.output
    if run.resolve().parent != HERE or output.resolve().parent != HERE:
        raise ValueError("run/output must be direct children of stage3_update")
    data = json.loads((run/"results.json").read_text(encoding="utf-8"))
    output.mkdir(exist_ok=False)
    rows = data["rows"]
    rng = np.random.default_rng(261012999)
    comparisons = []
    for case,step in sorted({(r["case"],r["step"]) for r in rows}):
        rr = {method:sorted([r for r in rows if r["case"] == case and r["step"] == step and r["method"] == method],
                             key=lambda r:r["seed"]) for method in data["protocol"]["methods"]}
        screen = rr["screened_value"]
        n = len(screen)
        indices = rng.integers(0,n,size=(5000,n))
        for baseline in ["direct_value","direct_value_half"]:
            direct = rr[baseline]
            if [r["seed"] for r in screen] != [r["seed"] for r in direct]:
                raise AssertionError("paired seeds mismatch")
            cost_s,cost_d = (np.asarray([r["samples"] for r in arm]) for arm in [screen,direct])
            accepted_s,accepted_d = (np.asarray([r["accepted"] for r in arm],dtype=float) for arm in [screen,direct])
            gain_s,gain_d = (np.asarray([r["retained_gain"] for r in arm]) for arm in [screen,direct])
            cost_ci = interval(cost_s[indices].mean(axis=1)/cost_d[indices].mean(axis=1))
            acceptance_ci = interval((accepted_s-accepted_d)[indices].mean(axis=1))
            performance_ci = interval((gain_s-gain_d)[indices].mean(axis=1))
            benefit = sum(r["beneficial_proposal"] for r in screen)
            passes = bool(cost_ci[1]<1 and acceptance_ci[0]>=-.05 and performance_ci[0]>=-.00025
                          and not any(r["harmful_accepted"] for r in screen))
            comparisons.append({"case":case,"step":step,"primary_step":step == data["protocol"]["primary_step"],
                                "baseline":baseline,"runs":n,"mean_screened_cost":float(cost_s.mean()),
                                "mean_direct_cost":float(cost_d.mean()),"cost_ratio":float(cost_s.mean()/cost_d.mean()),
                                "cost_ratio_95_interval":cost_ci,"screened_acceptance":int(accepted_s.sum()),
                                "direct_acceptance":int(accepted_d.sum()),
                                "acceptance_difference":float((accepted_s-accepted_d).mean()),
                                "acceptance_difference_95_interval":acceptance_ci,
                                "mean_retained_gain_difference":float((gain_s-gain_d).mean()),
                                "mean_retained_gain_difference_95_interval":performance_ci,
                                "beneficial_proposals":benefit,"passes_cost_performance_criteria":passes,
                                "learning_efficiency_eligible":bool(benefit>=.25*n),
                                "eligible_success":bool(passes and benefit>=.25*n),
                                "paired_same_approvals":bool(np.array_equal(accepted_s,accepted_d))})
    proposal_stats = []
    for case in sorted({r["case"] for r in rows}):
        rr = [r for r in rows if r["case"] == case and r["step"] == data["protocol"]["primary_step"] and r["method"] == "direct_value"]
        proposal_stats.append({"case":case,"runs":len(rr),"negative_direction_proposals":sum(r["direction"]<0 for r in rr)})
    screen_endpoint_counts = Counter()
    # Use each job once, rather than counting the shared screen three times.
    for path in sorted((run/"cases").rglob("seed_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        screen_endpoint_counts[record["details"]["screen"]["action"]]+=1
    summary = {"protocol":data["protocol"],"groups":data["groups"],"comparisons":comparisons,
               "proposal_stats":proposal_stats,"screen_endpoint_counts":dict(screen_endpoint_counts),
               "harmful_accepted_routes":sum(r["harmful_accepted"] for r in rows),
               "finite_false_rejection_routes":sum(r["finite_false_rejection"] for r in rows),
               "local_positive_nonbeneficial_routes":sum(r["positive_local_but_nonbeneficial"] for r in rows),
               "primary_eligible_success_conditions":sum(c["eligible_success"] for c in comparisons if c["primary_step"] and c["baseline"] == "direct_value"),
               "bootstrap":{"resamples":5000,"seed":261012999,"unit":"matched seed within each fixed case and step",
                            "scope":"condition-wise intervals, not a simultaneous familywise inference guarantee"},
               "cost_accounting":{"charged_all_routes":data["charged_logical_trajectories_all_routes"],
                                  "unique_actual_generated":data["unique_generated_trajectories"],
                                  "actual_action_transitions":data["actual_generated_action_transitions"]}}
    (output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11})
    cases = sorted({c["case"] for c in comparisons})
    labels = [("방향 양립" if c.startswith("positive") else "방향 충돌")+"\n"+c.split("eps")[1] for c in cases]
    fig,axes = plt.subplots(1,2,figsize=(15,5),sharey=False,layout="constrained")
    for ax,step in zip(axes,data["protocol"]["steps"]):
        for baseline,color,offset,label in [("direct_value","#007c91",-.09,"직접 평가 (전체 오류 예산 동일)"),
                                           ("direct_value_half","#ac5600",.09,"직접 평가 (유한 변경 검사 오류 예산 동일)")]:
            cc = [next(c for c in comparisons if c["case"] == case and c["step"] == step and c["baseline"] == baseline) for case in cases]
            values = np.asarray([c["cost_ratio"] for c in cc])
            cis = np.asarray([c["cost_ratio_95_interval"] for c in cc])
            ax.errorbar(np.arange(len(cc))+offset,values,yerr=np.maximum(0,np.vstack((values-cis[:,0],cis[:,1]-values))),
                        fmt="o",capsize=4,color=color,label=label)
        ax.axhline(1,color="gray",linewidth=1)
        ax.set_xticks(np.arange(len(cases)),labels,fontsize=9)
        ax.set_xlim(-.45,len(cases)-.55)
        ax.set_title(f"{'주 실험' if step == data['protocol']['primary_step'] else '스트레스 실험'}: 변경 크기 {step:g}")
        ax.grid(axis="y",alpha=.2)
        ax.set_ylim((.98,1.27) if step == data["protocol"]["primary_step"] else (.9,6.7))
    axes[0].set_ylabel("방향 검사 후 평가 / 직접 평가: 평균 전체 비용")
    axes[0].legend(fontsize=9,loc="upper left")
    fig.suptitle(f"같은 {data['protocol']['seeds']}개 제안의 전체 비용 비교와 seed별 불확실성")
    fig.savefig(output/"total_cost_ratio.png",dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(15,5),sharey=True,layout="constrained")
    for ax,step in zip(axes,data["protocol"]["steps"]):
        for method,label,color,offset in [("direct_value","바로 후보 평가","#007c91",-.16),
                                          ("screened_value","방향 검사 후 평가","#ac5600",.16)]:
            gg = [next(g for g in data["groups"] if g["case"] == case and g["step"] == step and g["method"] == method) for case in cases]
            ax.bar(np.arange(len(cases))+offset,[g["accepted"]/g["runs"] for g in gg],width=.3,color=color,label=label)
        ax.set_xticks(np.arange(len(cases)),labels,fontsize=9)
        ax.set_ylim(0,1.16)
        ax.set_title(f"변경 크기 {step:g}")
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("전체 제안 중 실제 변경 승인 비율")
    axes[0].legend(loc="upper left",fontsize=9)
    fig.suptitle("비용과 함께 확인한 정책 변경 승인율")
    fig.savefig(output/"approval_rates.png",dpi=160)
    plt.close(fig)
    print(json.dumps({"summary":str(output/"summary.json"),"primary_eligible_success_conditions":summary["primary_eligible_success_conditions"],
                      "harmful_accepted_routes":summary["harmful_accepted_routes"]}))


if __name__ == "__main__":
    main()
