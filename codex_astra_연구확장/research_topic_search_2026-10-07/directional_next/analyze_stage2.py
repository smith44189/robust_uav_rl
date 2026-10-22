"""Paired cost analysis for frozen stage-two output; no result modification."""
import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

HERE = Path(__file__).resolve().parent


def bootstrap_ratio(a, b, rng):
    a, b = np.asarray(a), np.asarray(b)
    indices = rng.integers(0, len(a), size=(5000, len(a)))
    samples = a[indices].mean(axis=1)/b[indices].mean(axis=1)
    return float(a.mean()/b.mean()), np.quantile(samples, [.025, .975]).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="run_stage2_confirmation_01")
    parser.add_argument("--output", default="analysis_stage2_confirmation_01")
    parser.add_argument("--additional-run", default=None)
    args = parser.parse_args()
    run, output = HERE/args.run, HERE/args.output
    data = json.loads((run/"results.json").read_text(encoding="utf-8"))
    output.mkdir(exist_ok=False)
    if Path("C:/Windows/Fonts/malgun.ttf").exists():
        plt.rcParams["font.family"] = FontProperties(fname="C:/Windows/Fonts/malgun.ttf").get_name()
    plt.rcParams["axes.unicode_minus"] = False
    rng = np.random.default_rng(202610120418)
    cases = sorted({r["case"] for r in data["rows"]}, key=lambda x:(0 if x.startswith("positive") else 1, -float(x.split("eps")[-1])))
    additional = None if args.additional_run is None else json.loads((HERE/args.additional_run/"results.json").read_text(encoding="utf-8"))
    ratios, diagnostics, pruned_ratios = [], [], []
    for case in cases:
        rows = {method: sorted([r for r in data["rows"] if r["case"]==case and r["method"]==method], key=lambda r:r["seed"])
                for method in data["protocol"]["methods"]}
        a, b = rows["gaussian_pilot_schedule"], rows["uniform_pilot_schedule"]
        assert [r["seed"] for r in a] == [r["seed"] for r in b]
        ratio, interval = bootstrap_ratio([r["samples"] for r in a], [r["samples"] for r in b], rng)
        ratios.append({"case":case,"candidate_mean":float(np.mean([r["samples"] for r in a])),
                       "matched_uniform_mean":float(np.mean([r["samples"] for r in b])),
                       "cost_ratio":ratio,"paired_bootstrap_95_interval":interval,
                       "candidate_certificates":sum(bool(r["sign"]) for r in a),
                       "matched_certificates":sum(bool(r["sign"]) for r in b),"seeds":len(a),
                       "candidate_without_tail_ever":sum(bool(r["sign"]) and not r["tail_identified_ever"] for r in a),
                       "matched_without_tail_ever":sum(bool(r["sign"]) and not r["tail_identified_ever"] for r in b),
                       "candidate_P90_charged_cost":float(np.quantile([r["samples"] for r in a],.9)),
                       "matched_P90_charged_cost":float(np.quantile([r["samples"] for r in b],.9))})
        if additional is not None:
            pruned = sorted([r for r in additional["rows"] if r["case"]==case],key=lambda r:r["seed"])
            assert [r["seed"] for r in a] == [r["seed"] for r in pruned]
            ratio_p, interval_p = bootstrap_ratio([r["samples"] for r in a],[r["samples"] for r in pruned],rng)
            pruned_ratios.append({"case":case,"candidate_mean":float(np.mean([r["samples"] for r in a])),
                                  "support_pruned_mean":float(np.mean([r["samples"] for r in pruned])),
                                  "cost_ratio":ratio_p,"paired_bootstrap_95_interval":interval_p,
                                  "candidate_certificates":sum(bool(r["sign"]) for r in a),
                                  "support_pruned_certificates":sum(bool(r["sign"]) for r in pruned),
                                  "seeds":len(a),"post_confirmation_comparator":True})
        for method, rr in rows.items():
            diagnostics.append({"case":case,"method":method,"P90_charged_cost":float(np.quantile([r["samples"] for r in rr],.9)),
                                "certificates":sum(bool(r["sign"]) for r in rr),"censored":sum(r["censored"] for r in rr)})
    fallback, batch_weights, block_initial_failure = Counter(), [], []
    for file in sorted((run/"cases").glob("*/seed_*.json")):
        record = json.loads(file.read_text(encoding="utf-8"))
        allocation = record["details"]["gaussian_pilot_schedule"]["allocation"]
        fallback[str(allocation["fallback"])] += 1
        batch_weights.append(allocation["batch_allocation"])
        for row in record["rows"]:
            if row["method"]=="block_functional" and row["case"]=="positive_boundary_eps0.03" and row["seed"]==26101208:
                block_initial_failure.append({k:row[k] for k in ("case","seed","samples","counts","sign")})
    summary = {"scope":"Fixed-policy/direction cost, not finite-step improvement or training",
               "protocol":data["protocol"],"comparisons":ratios,"cost_tail_diagnostics":diagnostics,
               "groups":data["groups"],"arms":len(data["rows"]),
               "false_certificates":sum(r["false_certificate"] for r in data["rows"]),
               "observed_CI_violation_runs":sum(r["any_observed_confidence_event_violation"] for r in data["rows"]),
               "allocation_fallback_reasons":dict(fallback),"development_starvation_repair":block_initial_failure,
               "support_pruned_comparisons":pruned_ratios,
               "bootstrap":"5000 paired seed resamples, ratio of restricted mean charged costs, per-case95%interval only; no familywise or theoretical guarantee"}
    (output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    fig, ax = plt.subplots(figsize=(10.5,5.0))
    for i, record in enumerate(ratios):
        value=record["cost_ratio"];lo,hi=record["paired_bootstrap_95_interval"]
        color="#007f5f" if record["case"].startswith("positive") else "#c46600"
        ax.errorbar(i,value,yerr=[[value-lo],[hi-value]],fmt="o",color=color,capsize=4)
        ax.annotate(f'{record["candidate_certificates"]}/{record["seeds"]} : {record["matched_certificates"]}/{record["seeds"]}',
                    (i,hi),xytext=(0,9),textcoords="offset points",ha="center",fontsize=10)
    ax.axhline(1,color=".3",linewidth=1)
    ax.axhline(.75,color=".55",linewidth=.8,linestyle="--")
    ax.set_xticks(range(len(cases)),[("방향양립" if c.startswith("positive") else "방향충돌")+"\n"+c.split("eps")[-1] for c in cases])
    ax.set_ylabel("파일럿 배분 / 동일 검사 규칙의 균등 배분: 평균 비용 비율")
    ax.set_xlabel("경계 환경 조건과 평균 성능 차이")
    ax.set_title(f'{data["protocol"]["seeds"]}개 seed: 비용 비율과 paired bootstrap 95% 구간')
    ax.text(.02,.02,"표식 위 숫자: 파일럿 배분 인증 수 : 균등 배분 인증 수",transform=ax.transAxes,fontsize=10)
    ax.set_ylim(.35,max(x["paired_bootstrap_95_interval"][1] for x in ratios)+.15)
    ax.set_xlim(-.4,len(cases)-.5)
    ax.grid(axis="y",alpha=.15)
    fig.tight_layout()
    fig.savefig(output/"allocation_cost_ratio.png",dpi=180)
    plt.close(fig)
    if pruned_ratios:
        fig,ax=plt.subplots(figsize=(10.5,5.0))
        for i,record in enumerate(pruned_ratios):
            value=record["cost_ratio"];lo,hi=record["paired_bootstrap_95_interval"]
            color="#007f5f" if record["case"].startswith("positive") else "#c46600"
            ax.errorbar(i,value,yerr=[[value-lo],[hi-value]],fmt="o",color=color,capsize=4)
            ax.annotate(f'{record["candidate_certificates"]}/{record["seeds"]} : {record["support_pruned_certificates"]}/{record["seeds"]}',
                        (i,hi),xytext=(0,9),textcoords="offset points",ha="center",fontsize=10)
        ax.axhline(1,color=".3",linewidth=1);ax.axhline(.75,color=".55",linewidth=.8,linestyle="--")
        ax.set_xticks(range(len(cases)),[("방향양립" if c.startswith("positive") else "방향충돌")+"\n"+c.split("eps")[-1] for c in cases])
        ax.set_ylabel("파일럿 배분 / 보상 범위로 후보를 줄인 균등 배분: 평균 비용 비율")
        ax.set_xlabel("경계 환경 조건과 평균 성능 차이")
        ax.set_title("같은 64개 seed의 추가 기준선 검토: paired bootstrap 95% 구간")
        ax.text(.02,.02,"표식 위 숫자: 파일럿 배분 인증 수 : 후보 축소 기준선 인증 수",transform=ax.transAxes,fontsize=10)
        ax.set_ylim(.55,max(x["paired_bootstrap_95_interval"][1] for x in pruned_ratios)+.18)
        ax.set_xlim(-.4,len(cases)-.5)
        ax.grid(axis="y",alpha=.15);fig.tight_layout();fig.savefig(output/"candidate_vs_pruned_cost_ratio.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    labels={"uniform_pilot_schedule":"동일 검사 규칙의 균등 배분","gaussian_pilot_schedule":"파일럿 기반 배분","tail_identification_first":"정확 순위 식별 후 판정"}
    colors={"uniform_pilot_schedule":"#007f5f","gaussian_pilot_schedule":"#c46600","tail_identification_first":"#0077b6"}
    if additional is not None:
        labels["support_pruned_schedule"]="보상 범위로 후보를 줄인 균등 배분"
        colors["support_pruned_schedule"]="#815ac0"
    plot_groups=data["groups"]+([] if additional is None else additional["groups"])
    for ax,condition,title in zip(axes,("positive_boundary","conflicting_boundary"),("개선 방향이 양립","개선 방향이 충돌")):
        censor_notes=[]
        for method,label in labels.items():
            groups=sorted([g for g in plot_groups if g["method"]==method and g["case"].startswith(condition)],key=lambda g:float(g["case"].split("eps")[-1]))
            x=[float(g["case"].split("eps")[-1]) for g in groups];y=[g["restricted_mean_samples"] for g in groups]
            ax.plot(x,y,"o-",color=colors[method],label=label)
            for xx,yy,g in zip(x,y,groups):
                if g["censored_count"]:
                    short={"uniform_pilot_schedule":"균등","gaussian_pilot_schedule":"파일럿","support_pruned_schedule":"후보 축소","tail_identification_first":"순위 식별"}[method]
                    censor_notes.append(f'{xx:g} · {short}: {g["certificate_count"]}/{g["runs"]} 인증')
        if censor_notes:
            ax.text(.98,.98,"\n".join(censor_notes),transform=ax.transAxes,ha="right",va="top",fontsize=10)
        ax.set_xscale("log");ax.set_yscale("log");ax.set_xticks([.003,.01,.03],["0.003","0.01","0.03"])
        ax.set_title(title);ax.set_xlabel("경계 환경의 평균 성능 차이");ax.grid(alpha=.15)
    axes[0].set_ylabel("예산 내 청구 비용 평균: 미인증 실행도 포함")
    axes[0].legend(frameon=False)
    fig.tight_layout();fig.savefig(output/"restricted_mean_costs.png",dpi=180);plt.close(fig)
    print(json.dumps({"summary":str(output/"summary.json"),"comparisons":ratios},ensure_ascii=False))


if __name__=="__main__":
    main()
