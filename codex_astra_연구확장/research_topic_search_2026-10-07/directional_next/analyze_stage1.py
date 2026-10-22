"""Plot and summarize the development comparison without changing its results."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE / "run_stage1_01"
OUT = HERE / "analysis_stage1_01"


def main():
    data = json.loads((RUN / "results.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=False)
    font = Path("C:/Windows/Fonts/malgun.ttf")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    labels = {"uniform_subset_sum": "균등 표집·직접 집계", "tail_identification_first": "정확 순위 식별 후 판정",
              "portfolio_independent": "두 방법의 독립 병행"}
    colors = {"uniform_subset_sum": "#007f5f", "tail_identification_first": "#0077b6", "portfolio_independent": "#c46600"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharey=True)
    for ax, condition, title in zip(axes, ("positive_boundary", "conflicting_boundary"),
                                    ("경계 환경의 개선 방향이 양립", "경계 환경의 개선 방향이 충돌")):
        for method, label in labels.items():
            groups = sorted([g for g in data["groups"] if g["method"] == method and g["case"].startswith(condition)],
                            key=lambda g: float(g["case"].split("_eps")[-1]))
            x = np.asarray([float(g["case"].split("_eps")[-1]) for g in groups])
            y = np.asarray([g["median_charged_samples"] for g in groups])
            lower = np.asarray([g["charged_samples_IQR"][0] for g in groups])
            upper = np.asarray([g["charged_samples_IQR"][1] for g in groups])
            observed = np.asarray([g["median_stopping_cost_status"] == "observed" for g in groups])
            ax.plot(x, np.where(observed, y, np.nan), label=label, color=colors[method], marker="o")
            ax.fill_between(x, lower, upper, where=observed, color=colors[method], alpha=.13)
            ax.scatter(x[~observed], y[~observed], marker="^", s=105, facecolors="none", edgecolors=colors[method], linewidths=1.7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([.003, .01, .03], ["0.003", "0.01", "0.03"])
        ax.set_title(title)
        ax.set_xlabel("경계 환경 간 평균 성능 차이")
        ax.axhline(data["protocol"]["max_total_samples"], color=".35", linewidth=.8, linestyle="--")
        ax.grid(alpha=.15)
    axes[0].set_ylabel("청구 rollout 수: 중앙값과 사분위 범위")
    axes[0].legend(frameon=False, loc="upper right")
    axes[1].annotate("두 방법 모두 8/8 미인증\n△는 종료 비용이 아닌 예산 상한", xy=(.003, 1e6),
                     xytext=(.005, 4.6e5), arrowprops={"arrowstyle": "-", "color": ".35"})
    fig.suptitle("고정 정책의 방향 판정: 8개 개발 seed, 새 알고리즘 성능 결과가 아님")
    fig.tight_layout()
    fig.savefig(OUT / "baseline_costs.png", dpi=180)
    plt.close(fig)
    report = {"scope": "Development comparison,8seeds; no new allocation method or policy training",
              "groups": data["groups"], "arms": len(data["rows"]),
              "false_certificates": sum(r["false_certificate"] for r in data["rows"]),
              "observed_CI_violation_runs": sum(r["any_observed_confidence_event_violation"] for r in data["rows"]),
              "lookahead_starvation_cases": [{k: r[k] for k in ("case", "seed", "counts", "samples", "sign", "lower", "upper")}
                                             for r in data["rows"] if r["method"] == "lookahead_functional"
                                             and r["censored"] and r["case"] == "positive_boundary_eps0.03"],
              "costs": {k: data[k] for k in ("unique_generated_trajectories", "actual_generated_action_transitions", "charged_logical_trajectories_all_arms")}}
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"plot": str(OUT / "baseline_costs.png"), "arms": report["arms"], "false_certificates": report["false_certificates"]}))


if __name__ == "__main__":
    main()
