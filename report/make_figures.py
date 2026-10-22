"""개인 연구보고서용 그림과 수식 이미지를 만든다.

수치는 기존 결과 문서에서 옮긴 값이며, 새로운 실험을 수행하지 않는다.
  - 그림 2: Phase 6 결과정리 표 1 (모델별·공격 환경별 평균 임무총비용)
  - 그림 3(a): 연구후보 1차 판별 (공격 원관측 108회, RMSE 1.155 m → 0.017 m)
  - 그림 3(b): 센서조건 폐루프 판별 결과의 대표 조건 (각 칸 64회)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

CM = 1 / 2.54
DPI = 300

# 검증된 기본 팔레트(라이트 모드)
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 그림 1. 시스템 구성도
# --------------------------------------------------------------------------- #
def fig_system():
    fig = plt.figure(figsize=(16 * CM, 8.4 * CM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.4)
    ax.axis("off")

    def box(x, y, w, h, fill, edge, lines, dashed=False):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
            facecolor=fill, edgecolor=edge, linewidth=1.1,
            linestyle=(0, (4, 2)) if dashed else "solid"))
        cx, n = x + w / 2, len(lines)
        step = 0.42
        top = y + h / 2 + step * (n - 1) / 2
        for i, (txt, size, bold) in enumerate(lines):
            ax.text(cx, top - i * step, txt, ha="center", va="center",
                    fontsize=size, fontweight="bold" if bold else "normal",
                    color=INK if bold else INK2)

    def arrow(points, color=INK2, dashed=False):
        for (x0, y0), (x1, y1) in zip(points[:-2], points[1:-1]):
            ax.plot([x0, x1], [y0, y1], color=color, lw=1.1,
                    linestyle=(0, (4, 2)) if dashed else "solid",
                    solid_capstyle="butt")
        ax.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=9,
            color=color, lw=1.1, linestyle=(0, (4, 2)) if dashed else "solid",
            shrinkA=0, shrinkB=0))

    def label(x, y, txt, ha="center", color=INK2, size=7):
        ax.text(x, y, txt, ha=ha, va="center", fontsize=size, color=color)

    # 구성 요소
    box(0.3, 3.0, 3.8, 2.0, "#f3f4f6", INK2,
        [("무인기 시뮬레이터", 8.5, True), ("PyBullet 물리 환경", 7, False),
         ("실제 위치·속도·자세", 7, False)])
    box(8.6, 3.0, 4.0, 2.0, "#e6effb", BLUE,
        [("방어 정책 (Actor)", 8.5, True), ("기만된 관측 4프레임(52차원)", 7, False),
         ("→ 모터 제어 명령 출력", 7, False)])
    box(4.4, 6.1, 3.8, 1.75, "#fdebe3", ORANGE,
        [("공격 정책 (적대자)", 8.5, True), ("또는 균등 DR 공격 생성", 7, False),
         ("실제 상태를 보고 기만 결정", 7, False)])
    box(11.6, 6.1, 4.1, 1.75, "#f5f5f3", MUTED,
        [("Critic (학습 시에만 사용)", 8.5, True), ("실제 상태·관측·행동으로", 7, False),
         ("비행 비용을 평가", 7, False)], dashed=True)

    # 관측에 기만 오차를 더하는 지점
    ax.add_patch(Circle((6.3, 4.0), 0.3, facecolor="white", edgecolor=INK2, lw=1.1))
    ax.text(6.3, 4.0, "+", ha="center", va="center", fontsize=11, color=INK)

    # 실행 흐름 (실선)
    arrow([(4.1, 4.0), (6.0, 4.0)])
    label(5.05, 4.3, "실제 관측")
    arrow([(6.6, 4.0), (8.6, 4.0)])
    label(7.6, 4.3, "기만된 관측")
    arrow([(6.3, 6.1), (6.3, 4.3)])
    label(6.45, 5.4, "위치 기만 오차 μ", ha="left")
    label(6.45, 5.0, "(범위·변화율 제한)", ha="left", size=6.5)
    arrow([(10.6, 3.0), (10.6, 2.0), (2.2, 2.0), (2.2, 3.0)])
    label(6.4, 1.72, "모터 제어 명령")
    arrow([(2.2, 5.0), (2.2, 6.98), (4.4, 6.98)])
    label(3.3, 7.25, "실제 상태")

    # 학습 시에만 쓰는 흐름 (점선)
    arrow([(11.6, 6.98), (8.2, 6.98)], color=MUTED, dashed=True)
    label(9.9, 7.27, "비용 최대화 방향으로 갱신", color=INK2)
    label(9.9, 6.68, "(공격 에너지 벌점 반영)", color=INK2, size=6.5)
    arrow([(12.25, 6.1), (12.25, 5.0)], color=MUTED, dashed=True)
    label(12.4, 5.55, "비용 최소화 방향으로 갱신", ha="left", color=INK2)

    # 범례
    ax.plot([0.35, 1.05], [0.75, 0.75], color=INK2, lw=1.1)
    label(1.2, 0.75, "비행(실행) 흐름", ha="left")
    ax.plot([3.6, 4.3], [0.75, 0.75], color=MUTED, lw=1.1, linestyle=(0, (4, 2)))
    label(4.45, 0.75, "학습 시에만 사용하는 흐름", ha="left")

    save(fig, "fig1_system.png")


# --------------------------------------------------------------------------- #
# 그림 2. Phase 6 모델별·공격 환경별 평균 임무총비용
# --------------------------------------------------------------------------- #
CONDITIONS = ["공격 없음", "드리프트\n0.05 m/s", "드리프트\n1.0 m/s",
              "독립 학습\n공격자(BR)", "최악\n스크립트"]
PHASE6 = [  # (이름, 색, 값)
    ("TD3 기반 비교 모델", ORANGE, [26252, 31007, 36499, 39169, 43234]),
    ("RARL", AQUA, [30843, 35504, 40964, 53085, 57637]),
    ("RDDPG (3개 정책)", YELLOW, [27100, 29820, 35241, 48880, 52476]),
    ("RDDPG + 균등 DR", BLUE, [15615, 20762, 25502, 31564, 33121]),
]


def fig_phase6():
    fig, ax = plt.subplots(figsize=(16 * CM, 7.8 * CM))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.86, bottom=0.17)
    n = len(PHASE6)
    width = 0.19
    for i, (name, color, vals) in enumerate(PHASE6):
        xs = [k + (i - (n - 1) / 2) * (width + 0.012) for k in range(len(vals))]
        ax.bar(xs, vals, width=width, color=color, label=name, zorder=3,
               edgecolor="white", linewidth=0.6)
        if name.startswith("RDDPG + "):
            for x, v in zip(xs, vals):
                ax.text(x, v + 900, f"{v:,}", ha="center", va="bottom",
                        fontsize=6.3, color=INK, fontweight="bold")
    ax.set_xticks(range(len(CONDITIONS)))
    ax.set_xticklabels(CONDITIONS, fontsize=7.5, color=INK)
    ax.set_ylim(0, 62000)
    ax.set_yticks(range(0, 60001, 10000))
    ax.set_yticklabels([f"{v:,}" for v in range(0, 60001, 10000)], fontsize=7)
    ax.set_ylabel("평균 임무총비용 (낮을수록 우수)", fontsize=7.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
              frameon=False, fontsize=7.3, handlelength=1.1, columnspacing=1.6)
    save(fig, "fig2_phase6_cost.png")


# --------------------------------------------------------------------------- #
# 그림 3. 센서 신뢰 조건에 따른 위치 보정 결과
# --------------------------------------------------------------------------- #
SENSOR_ROWS = [
    "정상 센서 · 공격 없음",
    "정상 센서 · 점진적 기만",
    "속도 일정 편향 · 공격 없음",
    "속도 일정 편향 · 점진적 기만",
    "속도 백색잡음 · 점진적 기만",
    "초기 위치 오염 · 공격 없음",
]
SENSOR_COLS = ["원관측", "적분기", "Bias KF"]
SENSOR_VALS = [
    [100, 100, 100],
    [0, 100, 0],
    [100, 0, 100],
    [0, 0, 0],
    [0, 87.5, 0],
    [0, 0, 0],
]


def fig_sensor():
    fig = plt.figure(figsize=(16 * CM, 6.6 * CM))

    # (a) 3차원 무인기: 위치 관측 복원 오차
    ax = fig.add_axes([0.075, 0.2, 0.2, 0.62])
    names = ["기만된\n원관측", "속도 적분\n추정"]
    vals = [1.155, 0.017]
    ax.bar([0, 1], vals, width=0.58, color=[ORANGE, BLUE], zorder=3)
    for x, v in zip([0, 1], vals):
        ax.text(x, v + 0.03, f"{v:.3f} m", ha="center", va="bottom",
                fontsize=7, color=INK, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(names, fontsize=7.2, color=INK)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 1.45)
    ax.set_yticks([0, 0.4, 0.8, 1.2])
    ax.tick_params(axis="y", length=0, labelsize=6.8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("위치 관측 오차 RMSE (m)", fontsize=7)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.text(0.175, 0.93, "(a) 3차원 무인기: 위치 관측 오차", ha="center",
             fontsize=7.8, color=INK)

    # (b) 1차원 모델: 센서 조건별 목표 정지 성공률
    bx = fig.add_axes([0.6, 0.06, 0.33, 0.76])
    cmap = LinearSegmentedColormap.from_list(
        "seq_blue", ["#f4f7fb", "#cde2fb", "#6da7ec", "#256abf", "#104281"])
    bx.imshow(SENSOR_VALS, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for r, row in enumerate(SENSOR_VALS):
        for c, v in enumerate(row):
            txt = f"{v:g}%"
            bx.text(c, r, txt, ha="center", va="center", fontsize=7.2,
                    color="white" if v >= 60 else INK,
                    fontweight="bold" if v > 0 else "normal")
    bx.set_xticks(range(len(SENSOR_COLS)))
    bx.set_xticklabels(SENSOR_COLS, fontsize=7.2, color=INK)
    bx.xaxis.tick_top()
    bx.set_yticks(range(len(SENSOR_ROWS)))
    bx.set_yticklabels(SENSOR_ROWS, fontsize=7.2, color=INK)
    bx.tick_params(length=0, pad=4)
    # 칸 사이 흰 간격
    bx.set_xticks([x + 0.5 for x in range(len(SENSOR_COLS) - 1)], minor=True)
    bx.set_yticks([y + 0.5 for y in range(len(SENSOR_ROWS) - 1)], minor=True)
    bx.grid(which="minor", color="white", linewidth=2)
    bx.tick_params(which="minor", length=0)
    for side in bx.spines.values():
        side.set_visible(False)
    fig.text(0.765, 0.93, "(b) 1차원 모델: 목표 정지 성공률", ha="center",
             fontsize=7.8, color=INK)
    save(fig, "fig3_sensor.png")


# --------------------------------------------------------------------------- #
# 수식 이미지
# --------------------------------------------------------------------------- #
EQUATIONS = {
    "eq0_saddle.png":
        r"$J(\pi^{*}_{\mathrm{def}},\,\pi_{\mathrm{adv}})\ \leq\ "
        r"J(\pi^{*}_{\mathrm{def}},\,\pi^{*}_{\mathrm{adv}})\ \leq\ "
        r"J(\pi_{\mathrm{def}},\,\pi^{*}_{\mathrm{adv}})$",
    "eq1_objective.png":
        r"$\min_{\pi_{\mathrm{def}}}\ \max_{\pi_{\mathrm{adv}}}\ "
        r"\mathbb{E}\left[\sum_{t}\gamma^{t}\left(c_{\mathrm{user},t}"
        r"-\eta^{2}\Vert\mu_{t}\Vert^{2}\right)\right]$",
    "eq_hinf.png":
        r"$\Vert T\Vert_{\infty}=\sup_{w\neq0}\,\frac{\Vert y\Vert_{2}}{\Vert w\Vert_{2}}"
        r"\ \leq\ \eta\quad\Leftrightarrow\quad"
        r"\sum_{t}\left(\Vert y_{t}\Vert^{2}-\eta^{2}\Vert w_{t}\Vert^{2}\right)\leq0$"
        r"  (모든 $w$)",
    "eq2_cost.png":
        r"$c_{\mathrm{user}}=10\Vert e_{p}\Vert^{2}+\Vert e_{v}\Vert^{2}"
        r"+\Vert \mathrm{rpy}\Vert^{2}+28{,}000\cdot\mathbf{1}_{\mathrm{failure}}$",
}


# --------------------------------------------------------------------------- #
# 그림 2. 다구간 항로 시연의 흰색 격자형 궤적 그림
#   원본: experiments/phase6_stage5_application_20260916/route_demo/route_runs.json
#   발표 영상의 임무 시각 47.4초까지(조기 종료 정책은 종료까지)의 기록을 사용한다.
#   자전 벌점 대조군과 clean 비교 정책의 예시이며, 대표 성능표와 구분한다.
# --------------------------------------------------------------------------- #
def fig_route_demo():
    """White grid figure using the same stored route and flight traces as the demo."""
    import json
    import numpy as np
    from matplotlib.lines import Line2D

    source = (OUT.parent.parent / "experiments" /
              "phase6_stage5_application_20260916" / "route_demo" / "route_runs.json")
    data = json.loads(source.read_text(encoding="utf-8"))
    routes = np.asarray([r["xyz"] for r in data["route"]], dtype=float)
    start = np.asarray(data["start_position"], dtype=float)
    path = np.vstack([start, routes])
    runs = {r["policy"]: r for r in data["runs"] if r["attack"] == "fixed_corner"}
    specs = [("yaw_druni_s2", "(a) 적대적 학습 + 균등 DR\n자전 벌점 추가 정책, seed 2"),
             ("clean_sq_s1", "(b) 공격 없이 학습한 비교 정책\nseed 1")]
    time_limit = 47.4
    fig = plt.figure(figsize=(16 * CM, 9.0 * CM), facecolor="white")
    fig.subplots_adjust(left=0.01, right=0.98, bottom=0.12, top=0.88, wspace=0.03)
    for index, (policy, title) in enumerate(specs, start=1):
        r = runs[policy]
        tr = r["trajectory"]
        t = np.asarray(tr["t"], dtype=float)
        mask = t <= time_limit + 1e-8
        pos = np.asarray(tr["pos"], dtype=float)[mask]
        mu = np.asarray(tr["mu"], dtype=float)[mask]
        perceived = pos - mu
        ax = fig.add_subplot(1, 2, index, projection="3d")
        ax.set_facecolor("white")
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.pane.set_facecolor((1, 1, 1, 1))
            axis.pane.set_edgecolor("#d0d0d0")
            axis._axinfo["grid"].update(color="#d9d9d9", linewidth=0.55)
        ax.plot(*path.T, color="#b2a16e", ls=":", lw=0.9)
        ax.plot(*pos.T, color=BLUE, lw=1.25)
        ax.plot(*perceived.T, color="#c55b90", ls="--", lw=1.0)
        ax.scatter(*routes[:-1].T, marker="s", s=16, color="#d69e0c", depthshade=False)
        ax.scatter(*routes[-1], marker="^", s=35, color="#188762", depthshade=False)
        ax.scatter(*start, marker="o", s=16, facecolors="white", edgecolors="#777777")
        for j, wp in enumerate(routes):
            ax.text(*wp, "  OP" if j == len(routes)-1 else f"  {j+1}",
                    color="#188762" if j == len(routes)-1 else "#9a7511", fontsize=6.5)
        ax.scatter(*pos[-1], marker="x", s=32,
                   color="#ba392d" if r["terminated"] else BLUE, linewidth=1.4)
        ax.set_xlim(-29, 2)
        ax.set_ylim(-5, 15)
        ax.set_zlim(0, 6)
        ax.set_xticks([-25, -15, -5, 0])
        ax.set_yticks([0, 5, 10, 15])
        ax.set_zticks([0, 2, 4, 6])
        ax.set_xlabel("x (m)", fontsize=7, labelpad=0)
        ax.set_ylabel("y (m)", fontsize=7, labelpad=0)
        ax.set_zlabel("고도 (m)", fontsize=7, labelpad=0)
        ax.tick_params(labelsize=6.4, pad=0)
        ax.set_box_aspect((1.0, 0.75, 0.55))
        ax.view_init(elev=24, azim=-67)
        ax.set_title(title, fontsize=7.7, pad=7, color=INK)
    handles = [Line2D([0], [0], color=BLUE, lw=1.4, label="실제 비행 경로"),
               Line2D([0], [0], color="#c55b90", lw=1.2, ls="--", label="기만된 관측 경로"),
               Line2D([0], [0], marker="s", color="none", markerfacecolor="#d69e0c",
                      markeredgecolor="#d69e0c", markersize=4, label="경유점"),
               Line2D([0], [0], marker="^", color="none", markerfacecolor="#188762",
                      markeredgecolor="#188762", markersize=5, label="관측점")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.03),
               ncol=4, frameon=False, fontsize=7.1, handlelength=1.8, columnspacing=1.1)
    save(fig, "fig_route_demo.png")


def equations():
    for name, tex in EQUATIONS.items():
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, tex, fontsize=13, color=INK)
        fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", pad_inches=0.03,
                    facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    fig_system()
    fig_phase6()
    fig_sensor()
    fig_route_demo()
    equations()
    for p in sorted(OUT.glob("*.png")):
        print(p.name)
