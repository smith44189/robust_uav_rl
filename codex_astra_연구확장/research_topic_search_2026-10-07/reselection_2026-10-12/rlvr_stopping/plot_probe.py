"""Scientific figures from exact probe results; no new simulation."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p=Path(__file__).resolve().parent
x=json.loads((p/"run_01/results.json").read_text(encoding="utf-8"))
out=p/"analysis_01"
out.mkdir(exist_ok=False)
plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11})
fig,axes=plt.subplots(1,2,figsize=(13.5,5),layout="constrained")
for method,label,color in [("first_mixed_min4","결과가 섞이면 조기 확정","#007c91"),
                           ("fixed8_abandon_homogeneous4","4개 결과가 같으면 제외","#b66100")]:
 rows=sorted([r for r in x["rows"] if r["ddof"]==0 and r["method"]==method],key=lambda r:r["p"])
 axes[0].plot([r["p"] for r in rows],[r["mean_ratio_to_fixed8"] for r in rows],"o-",label=label,color=color)
axes[0].axhline(1,color="gray",linestyle="--",label="고정 8개와 같은 기대 업데이트")
axes[0].set_xlabel("한 문제의 성공 확률")
axes[0].set_ylabel("조기 결정 / 고정 8개: 기대 업데이트")
axes[0].set_title("수집 규칙에 따라 문제별 학습 비중이 바뀜")
axes[0].legend(fontsize=9,loc="lower center")
for method,label,color in [("roulette_homogeneous_q0.25","같은 결과의 prefix: 25% 계속","#b66100"),
                           ("roulette_mixed_q0.5","섞인 결과의 prefix: 50% 계속","#007c91")]:
 rows=sorted([r for r in x["rows"] if r["ddof"]==0 and r["method"]==method],key=lambda r:r["p"])
 axes[1].plot([r["p"] for r in rows],[r["cost_variance_ratio_to_fixed8"] for r in rows],"o-",label=label,color=color)
axes[1].axhline(1,color="gray",linestyle="--")
axes[1].set_yscale("log")
axes[1].set_xlabel("한 문제의 성공 확률")
axes[1].set_ylabel("보정 / 고정 8개: 비용 × 분산")
axes[1].set_title("기존 보정은 기대값을 유지하지만 분산 비용이 있음")
axes[1].legend(fontsize=9,loc="upper left")
for ax in axes:ax.grid(alpha=.2)
fig.suptitle("단일 행동·이진 보상의 정확한 열거 결과: LLM 학습 성능 아님")
fig.savefig(out/"target_and_variance.png",dpi=160)
plt.close(fig)
print(out/"target_and_variance.png")
