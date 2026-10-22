"""
학습이 잘 됐는가 — 크리틱 / 적대자 / 사용자의 **학습 건전성**을 본다.

■ 성능 지표는 넣지 않는다
    eval_* 열(추종비용·추락률)은 "정책이 얼마나 잘하나"이지 "학습이 건전한가"가
    아니다. 게다가 학습 중 eval은 n=5로 너무 거칠어(표준오차 ±0.22) 판정에
    쓸 수 없다 — 실측으로 `s2`의 clean이 학습 중 1,072(전체 최저)인데
    500ep 평가에서는 5,887(배제 대상)이었다. **성능 판정은 500ep 매트릭스가 한다.**
    이 그림은 매 에피소드 기록되는 dense 열만 써서 학습 과정 자체를 본다.

■ 네 패널이 각각 답하는 질문
    ① 크리틱 손실  — 벨만 회귀가 수렴하나? 발산·이탈이 있나?
    ② 평균 Q       — 크리틱이 예측하는 비용 수준. ★ζ를 넘으면 자살 유인★
                     (mean_actor_loss 열이 실은 critic.q1_only(...).mean() 이다)
    ③ ‖μ̇‖         — 적대자가 살아 있나? rate 한계에 붙박이면 포화
                     (velocity 모드에서 이 열은 μ 크기가 아니라 변화율이다)
    ④ 완주율       — 학습 중 드론이 에피소드를 끝까지 나나? 붕괴 감지
                     (n_steps ≥ 600 비율. 20초 = 602 제어스텝)

■ 그리는 방식
    개별 런은 전부 같은 회색 + 파선 패턴만 다르게(식별보다 분포 파악이 목적),
    채택된 런들의 **중앙값 하나만 진한 색**으로 얹는다. 임계선은 빨간색.

■ x축 = 그래디언트 스텝 (에피소드가 아니다)
    1 스텝 = 제어 1스텝(30 Hz, 물리 8서브스텝) = 크리틱 1회 갱신
           = 액터 0.5회 갱신 (policy_freq=2)
    에피소드 길이가 3~602 스텝으로 200배 변하므로 에피소드로 예산을 잡으면
    런마다 받는 갱신 횟수가 전혀 달라진다. 근거는 파일 하단 주석 참조.

사용 예:
    python eval/train_curves.py \
      --run logs/dr_rddpg_s3 logs/dr_rddpg_s5 logs/dr_rddpg_s6 logs/dr_rddpg_s7 logs/dr_rddpg_s8 \
      --excluded logs/dr_rddpg_s1 logs/dr_rddpg_s2 logs/dr_rddpg_s4 \
      --out eval_results/train_curves.png
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# 한글 폰트: Ubuntu는 NanumGothic, Windows는 Malgun Gothic이 기본이다.
# 리스트로 주면 matplotlib이 앞에서부터 설치된 것을 골라 쓰므로 두 OS에서 같은 코드가 돈다.
matplotlib.rcParams["font.family"] = ["NanumGothic", "Malgun Gothic", "AppleGothic", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

FULL_EP = 600      # 20초 에피소드 = 602 제어스텝. 완주 판정 임계.


def load(run):
    """train_log.csv → dict(열 → array). 완주 여부 열을 파생해 붙인다."""
    rows = list(csv.DictReader(open(os.path.join(run, "train_log.csv"))))
    out = {}
    for k in rows[0]:
        v = []
        for r in rows:
            s = r[k]
            try:
                v.append(float(s) if s not in ("", None) else np.nan)
            except ValueError:
                v.append(np.nan)
        out[k] = np.asarray(v)
    out["_steps"] = np.cumsum(out["n_steps"])
    # ④용 파생: 에피소드가 끝까지 갔는가 (1/0). 이동평균이 곧 완주율.
    out["_full"] = (out["n_steps"] >= FULL_EP).astype(float)
    return out


def smooth(x, y, w):
    """NaN을 건너뛴 이동 중앙값. 에피소드 길이가 들쭉날쭉해 평균은 불안정."""
    m = ~np.isnan(y)
    x, y = x[m], y[m]
    if len(y) < 3:
        return x, y
    w = min(w, len(y) // 2 * 2 + 1)
    pad = w // 2
    yp = np.pad(y, pad, mode="edge")
    return x, np.array([np.median(yp[i:i + w]) for i in range(len(y))])


def smooth_mean(x, y, w):
    """
    비율 열(완주율)은 중앙값이 0/1로 튀므로 이동평균을 쓴다.

    ★np.convolve(..., mode="same")을 쓰면 안 된다 (2026-08-20 버그)★
      배열 밖을 0으로 채우므로 양 끝 w//2 점이 0쪽으로 끌려간다. 입력이 전부
      1.0인 시계열을 창 401로 넣으면 맨 끝이 0.501로 나온다(창의 절반이 0).
      이 때문에 "완주율이 190만 스텝 이후 0.43으로 급락"이라는 가짜 현상을
      읽었다 — 실제 마지막 10% 완주율은 72~80%다.
      median 쪽(smooth)은 np.pad(mode="edge")를 쓰므로 같은 문제가 없다.
    """
    m = ~np.isnan(y)
    x, y = x[m], y[m]
    w = min(w, len(y) // 2 * 2 + 1)
    pad = w // 2
    return x, np.convolve(np.pad(y, pad, mode="edge"),
                          np.ones(w) / w, mode="valid")


#      (열,               제목,                              로그축, 주체,   창,  임계, 임계라벨, 평활)
# ★--lang en 이면 발표용 영문 라벨을 쓴다.
#   특히 mean_mu_norm 은 "스푸핑 크기"가 아니라 **변화율(rate)** 이다 — 라벨을
#   틀리게 쓰면 그림이 사실을 잘못 전달한다 (발표자료 p.10에서 실제로 그랬다).
PANELS_EN = [
    ("mean_critic_loss", "Critic loss (Bellman MSE)",           True,  "CRITIC", 201, None, None, "med"),
    ("mean_actor_loss",  "Mean Q — predicted cost",             False, "CRITIC", 201, 1000.0,
     "ζ = 1000   suicide threshold", "med"),
    ("mean_mu_norm",     "‖dμ/dt‖ — adversary spoof RATE",      False, "ADVERSARY", 201, 1.0,
     "rate limit 1.0 m/s", "med"),
    ("_full",            "Episode completion rate (602 steps)", False, "UAV", 401, 1.0,
     "1.0 = always completes", "mean"),
]
LBL_EN = dict(x="gradient steps", med="median of {n} accepted runs",
              ind="individual runs ({n})", thr="threshold",
              sup="Training health — critic / adversary / UAV")


PANELS = [
    ("mean_critic_loss", "Critic Loss (MSE)",        True,  "크리틱", 201, None, None, "med"),
    ("mean_actor_loss",  "평균 Q — 예측비용",       False, "크리틱", 201, 1000.0,
     "ζ = 1000   자살 임계", "med"),
    # ★라벨 정정 (2026-08-28): mean_mu_norm 은 "크기"가 아니라 **실효 변화율**
    #   ‖dμ/dt‖ 다 (train_phase2 가 info["mu_dot"] 을 기록한다). 영문판은 처음부터
    #   맞았고 한글판만 틀려 있었다.
    #   ⚠ 해석 주의 — 이 곡선을 "적대자 수렴"의 근거로 쓰지 말 것.
    #     적대자는 스텝의 99~100%에서 rate 한계를 넘는 속도를 "요청"한다. 실효값이
    #     1.0 아래로 내려간 스텝은 예외 없이 μ 가 박스 면(대개 z, 0.3)에 닿아
    #     _integrate_mu 의 clip 이 성분을 먹은 경우다. 즉 곡선의 하강은 전략적
    #     감속이 아니라 기하학적 절삭이며, 실제로 추적하는 것은 "피해자가 얼마나
    #     오래 사는가"(에피소드가 길수록 벽에 붙어 있는 시간이 늘어난다)다.
    #     같은 602스텝 완주 에피소드끼리만 비교하면 오히려 상승한다
    #     (dr_rddpg_s3: 0.316 → 0.527). 완주율 패널이 같은 것을 더 직접 보여준다.
    ("mean_mu_norm",     "‖dμ/dt‖ — 스푸핑 변화율(실효)",   False, "적대자", 201, 1.0,
     "rate 한계 1.0 m/s", "med"),
    ("_full",            "완주율 — 총스텝(602)을 채운 에피소드 비율", False, "사용자", 401, 1.0,
     "1.0 = 완주", "mean"),
]

DASHES = [(1, 0), (4, 2), (1, 1.5), (6, 2, 1, 2), (3, 1, 1, 1),
          (8, 3), (2, 2), (5, 1, 1, 1)]


def main(args):
    keep = args.run
    exc = [r for r in args.excluded if r not in keep]
    runs = keep + exc
    data = {r: load(r) for r in runs}

    print("■ 측정: eval/train_curves.py")
    print(f"  채택      {len(keep)}개 — " + ", ".join(os.path.basename(r) for r in keep))
    if exc:
        print(f"  배제      {len(exc)}개 — " + ", ".join(os.path.basename(r) for r in exc))
    print("  출처      logs/<런>/train_log.csv (학습 중 기록, 사후 롤아웃 없음)")
    print("  x축       그래디언트 스텝 = 제어스텝 누적 (에피소드가 아님)")
    print("  선        회색 파선 = 개별 런 / 진한 파랑 = ★채택 런 중앙값★ / 빨강 = 임계")
    print("  ★제외★   eval_* 성능 열은 넣지 않았다 (n=5로 거칠고, 학습 건전성이 아님)")
    print()
    print(f"  {'런':16s}{'에피소드':>9}{'총스텝':>11}{'평균길이':>9}{'중앙길이':>9}{'완주율':>9}")
    for r in runs:
        n = data[r]["n_steps"]
        print(f"  {os.path.basename(r):16s}{len(n):>9,}{n.sum():>11,.0f}"
              f"{n.mean():>9.0f}{np.median(n):>9.0f}"
              f"{(n >= FULL_EP).mean()*100:>8.1f}%" + ("" if r in keep else "  (배제)"))
    print()

    # 중앙값용 공통 스텝 격자 (런마다 에피소드 수가 달라 보간이 필요하다)
    grid = np.linspace(0, min(data[r]["_steps"][-1] for r in runs), 500)

    panels = PANELS_EN if args.lang == "en" else PANELS
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (col, title, logy, who, win, thr, thr_lab, mode) in zip(axes.ravel(), panels):
        sm = smooth_mean if mode == "mean" else smooth
        curves = []
        for i, r in enumerate(runs):
            x, y = sm(data[r]["_steps"], data[r][col], win)
            ax.plot(x, y, color="0.62", lw=0.9, alpha=.75,
                    dashes=DASHES[i % len(DASHES)], zorder=2)
            if r in keep:
                curves.append(np.interp(grid, x, y))
        ax.plot(grid, np.median(np.vstack(curves), axis=0),
                color="tab:blue", lw=2.8, zorder=4)
        if thr is not None:
            ax.axhline(thr, color="red", ls="--", lw=1.8, zorder=3)
            ax.text(0.015, thr, f" {thr_lab}", color="red", fontsize=13,
                    fontweight="bold", va="bottom", ha="left",
                    transform=ax.get_yaxis_transform(), zorder=5)
        if logy:
            ax.set_yscale("log")
        ax.set_title(f"[{who}] {title}", fontsize=13, fontweight="bold")
        ax.set_xlabel(LBL_EN["x"] if args.lang == "en" else "그래디언트 스텝", fontsize=11)
        ax.grid(alpha=.3); ax.tick_params(labelsize=10)
    if args.lang == "en":
        lab = [LBL_EN["med"].format(n=len(keep)), LBL_EN["ind"].format(n=len(runs)),
               LBL_EN["thr"]]
        sup = LBL_EN["sup"]
    else:
        lab = [f"채택 {len(keep)}런 중앙값", f"개별 {len(runs)}런", "임계"]
        sup = "학습 건전성 진단 — 크리틱 / 적대자 / 사용자"
    axes[0][0].legend(handles=[
        Line2D([], [], color="tab:blue", lw=2.8, label=lab[0]),
        Line2D([], [], color="0.62", lw=0.9, ls="--", label=lab[1]),
        Line2D([], [], color="red", lw=1.8, ls="--", label=lab[2]),
    ], fontsize=10, loc="best")
    fig.suptitle(sup, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"저장 → {args.out}\n")

    print("■ 마지막 10% 에피소드 구간")
    hdr = (f"  {'런':16s}{'크리틱손실':>13}{'평균Q':>10}{'‖μ̇‖':>9}{'완주율':>9}")
    print(hdr); print('  ' + '-' * 58)
    for r in runs:
        d = data[r]
        k = int(len(d["episode"]) * 0.9)
        f = lambda c: d[c][k:][~np.isnan(d[c][k:])]
        print(f"  {os.path.basename(r):16s}{np.median(f('mean_critic_loss')):>13.1f}"
              f"{np.median(f('mean_actor_loss')):>10.1f}"
              f"{np.median(f('mean_mu_norm')):>9.3f}"
              f"{np.mean(f('_full'))*100:>8.1f}%")


# ────────────────────────────────────────────────────────────────────────────
# ■ 왜 예산을 "에피소드"가 아니라 "스텝"으로 주는가 (x축의 의미)
#
#   1 스텝 = 제어 1스텝 = 1/30 초의 시뮬레이션 비행 (물리는 240 Hz로 8서브스텝)
#          = 크리틱 1회 갱신 + 액터 0.5회 갱신 (policy_freq=2)
#   따라서 x축은 **신경망이 몇 번 갱신됐는가**이고 동시에 경험한 비행 시간이다.
#   2,000,000 스텝 = 2백만 갱신 = 66,667초 ≈ 18.5시간의 비행.
#
#   ★에피소드로 예산을 잡으면 안 되는 이유 (실측)
#     학습 중 에피소드 길이가 3~602 스텝으로 **200배** 변한다. 중앙 길이가
#     3~42 스텝(절반 이상이 0.1~1.4초 만에 추락)이고 완주율은 13~34%뿐이다
#     — 탐험 노이즈가 켜진 상태에서는 정상이다.
#     그런데 이 분포가 런마다 다르다:
#         dr_rddpg_s6   8,583 에피소드 → 평균 233 스텝
#         dr_rddpg_s5  19,244 에피소드 → 평균 104 스텝
#     같은 2M 스텝인데 에피소드 수가 2.2배 차이다. 거꾸로 에피소드로 예산을
#     잡았다면 s5는 s6의 45%만 갱신받는다.
#     실제로 그 함정에 빠졌다: 20초 런이 회복에 필요한 205K 스텝의 40%인
#     72~86K만 밟고 에피소드 상한에 걸려 종료됐다 (2026-08-12).
#
#   ★부수 효과 — 체크포인트 후보 수가 공평해진다
#     저장도 스텝 기준(save_freq=50,000)이라 모든 런이 41개 후보를 갖는다.
#     에피소드 기준 저장에서는 47 vs 17 vs 5개로 갈렸고, 붕괴가 길었던 런이
#     후보를 더 많이 받아 모델 선택에서 유리해지는 편향이 있었다.
#
#   ⇒ max_steps 가 실질 예산이고, max_episodes(=300,000)는 무한루프 방지 상한이다.
# ────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="+", required=True, help="채택된 런 (중앙값에 포함)")
    p.add_argument("--excluded", nargs="*", default=[],
                   help="배제된 런 — 회색 파선으로만 표시, 중앙값에서 제외")
    p.add_argument("--out", default="eval_results/train_curves.png")
    p.add_argument("--lang", default="ko", choices=["ko", "en"],
                   help="en = 발표용 영문 라벨")
    main(p.parse_args())
