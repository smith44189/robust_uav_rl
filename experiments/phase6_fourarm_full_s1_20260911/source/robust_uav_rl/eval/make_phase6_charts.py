# -*- coding: utf-8 -*-
"""Phase 6 결과 그래프 — 발표자료 슬라이드 10(dose-response)의 Phase 6 판.

수치 출처: Phase6_비대칭_적대적_강화학습_결과정리.md §4.1/§4.3/§4.4
          (원자료 w2_*.out / bre_*.out / gf_*.out 에서 재확인된 값만 사용)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

# ---- chrome & ink (dataviz reference palette, light surface) -------------------
SURFACE   = "#fcfcfb"
INK_1     = "#0b0b0b"
INK_2     = "#52514e"
MUTED     = "#898781"
GRID      = "#e1e0d9"
BASELINE  = "#c3c2b7"

# ---- categorical slots 1-4 (validated: adj CVD dE 9.1, normal dE 22.9) --------
# colour follows the entity, fixed slot order, never cycled.
C_DR    = "#2a78d6"   # slot 1  blue    — RDDPG + 균등DR  (발표자료의 "Ours" 와 동일 색)
C_TD3   = "#eb6834"   # slot 2  orange  — TD3             (발표자료의 "Standard TD3" 와 동일 색)
C_RDDPG = "#1baf7a"   # slot 3  aqua    — RDDPG
C_RARL  = "#eda100"   # slot 4  yellow  — RARL
# aqua/yellow sit below 3:1 on this surface -> relief rule: every series is
# direct-labelled at its line end, and a legend is present.

plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK_1,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})

X = np.arange(5)
XLAB = ["무공격", "드리프트\n0.05 m/s", "드리프트\n1.0 m/s", "BR\n(전용 학습)", "최악 스크립트\n(108후보)"]

# 임무총비용 (ζ=28,000 포함) · seed 평균 ± 표준오차
COST = {
    "RDDPG + 균등DR": (C_DR,    [15615, 20762, 25502, 31564, 33121], [2673, 2647, 2607, 4923, 5316], 5),
    "TD3":            (C_TD3,   [26252, 31007, 36499, 39169, 43234], [2582, 3122, 2981, 2063, 1671], 5),
    "RDDPG":          (C_RDDPG, [27100, 29820, 35241, 48880, 52476], [15188, 13766, 13855, 20392, 21937], 3),
    "RARL (η=0)":     (C_RARL,  [30843, 35504, 40964, 53085, 57637], [15919, 15257, 15179, 15728, 19622], 5),
}
# 추락률 [%]
CRASH = {
    "RDDPG + 균등DR": (C_DR,    [2.5, 4.1, 2.9, 2.0, 2.0], [1.4, 1.9, 1.2, 1.5, 1.5]),
    "TD3":            (C_TD3,   [12.0, 11.2, 12.9, 14.5, 8.5], [2.2, 2.0, 2.0, 3.8, 1.7]),
    "RDDPG":          (C_RDDPG, [1.7, 5.3, 5.1, 0.8, 0.8], [0.8, 2.7, 1.9, 0.8, 0.8]),
    "RARL (η=0)":     (C_RARL,  [2.5, 3.0, 4.7, 5.0, 3.0], [2.5, 1.7, 2.9, 5.0, 3.0]),
}
# BR 열: 중앙값 / 평균 / 최대 (최대 = 중앙값 × 최대/중앙 비)
BR = {  # name: (colour, median, mean, worst_seed, 성공률)
    "RDDPG + 균등DR": (C_DR,    34595, 31564, 34595 * 1.31, 80),
    "TD3":            (C_TD3,   39586, 39169, 39586 * 1.13, 40),
    "RDDPG":          (C_RDDPG, 36255, 48880, 88777, 40),
    "RARL (η=0)":     (C_RARL,  38581, 53085, 115876, 60),
}

ORDER = ["RDDPG + 균등DR", "TD3", "RDDPG", "RARL (η=0)"]
LW, MS = 2.0, 8.0
thousands = FuncFormatter(lambda v, _: f"{v:,.0f}")


def style_axes(ax, ylab):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASELINE)
        ax.spines[s].set_linewidth(0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.set_ylabel(ylab, fontsize=10.5, color=INK_2, labelpad=8)
    ax.tick_params(length=0, labelsize=10)


def dose_panel(ax, data, ylab, xlabels, label_fmt, ylim=None, label_dy=None):
    """Line dose-response with SE bars and selective direct end-labels."""
    # 측정 프로토콜이 다른 두 열(드리프트)을 옅게 구분
    ax.axvspan(0.5, 2.5, color="#f2f1ec", zorder=0)
    for name in ORDER:
        colour, y, err, *_ = data[name]
        ax.errorbar(X, y, yerr=err, color=colour, lw=LW, marker="o", ms=MS,
                    markeredgecolor=SURFACE, markeredgewidth=2.0,
                    capsize=4, capthick=1.2, elinewidth=1.2, zorder=3,
                    label=name)
    style_axes(ax, ylab)
    ax.set_xticks(X)
    ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_xlim(-0.45, 4.95)
    if ylim:
        ax.set_ylim(*ylim)
    # direct labels at the line ends (relief rule for the low-contrast slots)
    for name in ORDER:
        colour, y, err, *_ = data[name]
        dy = (label_dy or {}).get(name, 0)
        ax.annotate(label_fmt(name, y[-1]), xy=(4, y[-1]), xytext=(10, dy),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=10, color=colour, fontweight="bold", zorder=4)


fig = plt.figure(figsize=(16, 10.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1.38, 1.0], hspace=0.42, wspace=0.24,
                      left=0.065, right=0.845, top=0.855, bottom=0.145)

fig.text(0.065, 0.955, "공격이 강해질수록 격차가 벌어진다 — 그리고 무공격에서도 진다",
         fontsize=21, fontweight="bold", color=INK_1)
fig.text(0.065, 0.918,
         "Phase 6 · 5 m 웨이포인트 과제 · 4단 절제 × 5개 공격 환경 · 조건당 seed 5개 (RDDPG 는 발산 2개 제외로 n=3)",
         fontsize=11.5, color=INK_2)

# ---------------- A. 임무총비용 ----------------
axA = fig.add_subplot(gs[0, :])
dose_panel(axA, COST, "임무총비용  (추락 페널티 ζ=28,000 포함 · 낮을수록 좋음)", XLAB,
           lambda n, v: f"{n}\n{v:,.0f}",
           ylim=(5000, 82000),
           label_dy={"RARL (η=0)": 18, "RDDPG": 4, "TD3": -8, "RDDPG + 균등DR": -10})
axA.yaxis.set_major_formatter(thousands)
axA.set_title("A. 임무총비용 — 다섯 공격 환경 전부에서 균등 DR 이 가장 낮다",
              fontsize=13.5, fontweight="bold", color=INK_1, loc="left", pad=12)
axA.text(1.5, 7600, "측정 프로토콜이 다른 두 열", ha="center", va="center",
         fontsize=9.5, color=MUTED, style="italic")
axA.legend(loc="upper left", frameon=False, fontsize=10.5, ncol=4,
           handlelength=1.6, columnspacing=1.6, labelcolor=INK_2,
           bbox_to_anchor=(0.0, 1.005))

# ---------------- B. 추락률 ----------------
axB = fig.add_subplot(gs[1, 0])
dose_panel(axB, CRASH, "추락률 [%]", ["무공격", "드리프트\n0.05", "드리프트\n1.0", "BR", "최악\n스크립트"],
           lambda n, v: f"{v:.1f}%", ylim=(-2.5, 20),
           label_dy={"RDDPG": -7, "RARL (η=0)": 7})
axB.set_title("B. 추락률 — 이상치에 무관한 가장 단단한 결과",
              fontsize=12.5, fontweight="bold", color=INK_1, loc="left", pad=10)
axB.text(-0.35, 18.9, "TD3 가 다섯 열 전부에서 가장 높고, 다섯 중 네 열에서 두 자릿수다",
         fontsize=9.5, color=INK_2, ha="left", va="center")

# ---------------- C. BR 열의 seed 산포 ----------------
axC = fig.add_subplot(gs[1, 1])
ypos = np.arange(len(ORDER))[::-1]
for yp, name in zip(ypos, ORDER):
    colour, med, mean, worst, succ = BR[name]
    axC.plot([med, worst], [yp, yp], color=colour, lw=LW, alpha=0.30,
             solid_capstyle="round", zorder=2)
    axC.plot([med, mean], [yp, yp], color=colour, lw=LW, zorder=3)
    axC.plot(worst, yp, marker="|", ms=13, mew=2.0, color=colour, zorder=4)
    axC.plot(mean, yp, marker="o", ms=MS, color=colour, mec=SURFACE, mew=2.0, zorder=5)
    axC.plot(med, yp, marker="D", ms=7.5, color=SURFACE, mec=colour, mew=2.2, zorder=6)
    axC.text(worst + 2600, yp, f"{succ}%", va="center", ha="left",
             fontsize=10.5, color=colour, fontweight="bold")

style_axes(axC, "")
axC.grid(axis="y", visible=False)
axC.grid(axis="x", color=GRID, linewidth=0.8)
axC.set_yticks(ypos)
axC.set_yticklabels(ORDER, fontsize=10.5, color=INK_2)
axC.set_ylim(-0.75, 3.75)
axC.set_xlim(26000, 132000)
axC.xaxis.set_major_formatter(thousands)
axC.set_xlabel("BR 하 임무총비용", fontsize=10.5, color=INK_2, labelpad=8)
axC.set_title("C. BR 열을 평균으로 읽으면 안 되는 이유",
              fontsize=12.5, fontweight="bold", color=INK_1, loc="left", pad=10)
axC.text(1.012, 1.0, "성공률", transform=axC.transAxes, fontsize=9.5,
         color=MUTED, ha="left", va="bottom")

from matplotlib.lines import Line2D
axC.legend(handles=[
    Line2D([], [], marker="D", ls="none", mfc=SURFACE, mec=INK_2, mew=1.8, ms=7.5, label="중앙값"),
    Line2D([], [], marker="o", ls="none", color=INK_2, ms=8, label="평균"),
    Line2D([], [], marker="|", ls="none", color=INK_2, ms=13, mew=2.0, label="최악 seed"),
], loc="lower left", frameon=False, fontsize=9.5, ncol=3,
    handletextpad=0.4, columnspacing=1.1, labelcolor=INK_2)
axC.text(0.985, 0.955, "RARL·RDDPG 는 이상치 하나가 평균을 끌어올린다\n(최대/중앙 3.00 · 2.45) — 평균과 중앙값이 반대를 가리킨다",
         transform=axC.transAxes, fontsize=9.5, color=INK_2, ha="right", va="top")

# ---------------- footnotes ----------------
fig.text(0.065, 0.060,
         "막대 = 표준오차(SE).  무공격·BR·최악 스크립트 = 평가 seed 4000–4039 의 40 에피소드(선택 seed 와 분리).  "
         "드리프트 두 열 = seed 블록 9 에서 10방향 × 15 에피소드.",
         fontsize=9.5, color=MUTED)
fig.text(0.065, 0.033,
         "★ 다섯 열은 같은 episode 집합에서 측정되지 않았다 — 무공격→드리프트 0.05 의 상승은 프로토콜 차이이며, "
         "치명도 단조성은 드리프트 1.0 · BR · 최악 세 열에서만 성립한다.",
         fontsize=9.5, color=MUTED)
fig.text(0.065, 0.005,
         "성공률 = TD3 의 BR 중앙값(39,586)보다 나은 seed 비율, 발산 seed 도 분모에 포함.  "
         "TD3 의 40% 는 자기 중앙값이 기준이라 정의상 고정된 값이다.",
         fontsize=9.5, color=MUTED)

fig.savefig(r"C:\Minsuk\robust_uav_rl\presentation\assets\phase6_results.png", dpi=200)
print("saved composite")

# ================= 단독 헤드라인 패널 (슬라이드 직결용) =================
fig2, ax = plt.subplots(figsize=(13.2, 7.0))
fig2.subplots_adjust(left=0.085, right=0.80, top=0.80, bottom=0.175)
fig2.text(0.085, 0.935, "공격이 강해질수록 격차가 벌어진다 — 그리고 무공격에서도 진다",
          fontsize=20, fontweight="bold", color=INK_1)
fig2.text(0.085, 0.885,
          "Phase 6 · 5 m 웨이포인트 과제 · 조건당 seed 5개 (RDDPG 는 발산 2개 제외로 n=3) · 막대 = 표준오차",
          fontsize=11.5, color=INK_2)
dose_panel(ax, COST, "임무총비용  (ζ=28,000 포함 · 낮을수록 좋음)", XLAB,
           lambda n, v: f"{n}\n{v:,.0f}", ylim=(5000, 82000),
           label_dy={"RARL (η=0)": 18, "RDDPG": 4, "TD3": -8, "RDDPG + 균등DR": -10})
ax.yaxis.set_major_formatter(thousands)
ax.legend(loc="upper left", frameon=False, fontsize=10.5, ncol=4,
          handlelength=1.6, columnspacing=1.6, labelcolor=INK_2)
ax.text(1.5, 7300, "측정 프로토콜이 다른 두 열", ha="center", va="center",
        fontsize=9.5, color=MUTED, style="italic")
fig2.text(0.085, 0.072,
          "무공격·BR·최악 스크립트 = 평가 seed 4000–4039 의 40 에피소드(선택 seed 와 분리) · 드리프트 두 열 = seed 블록 9, 10방향 × 15 에피소드.",
          fontsize=9.5, color=MUTED)
fig2.text(0.085, 0.040,
          "★ 무공격→드리프트 0.05 의 상승은 프로토콜 차이이며 치명도 효과가 아니다. 단조성은 드리프트 1.0 · BR · 최악 세 열에서만 성립한다.",
          fontsize=9.5, color=MUTED)
fig2.savefig(r"C:\Minsuk\robust_uav_rl\presentation\assets\phase6_cost_dose_response.png", dpi=200)
print("saved headline panel")
