"""
3D 이동경로 시각화 — "계획 / 진짜 / 드론이 믿는 위치"를 한 그림에 겹친다.

■ 세 궤적의 정의 (부호 주의)
    관측이 õ[0:3] = e^p + μ = (target − pos) + μ 이므로, 드론이 이 관측을
    "목표 − 내 위치"로 해석하면
        드론이 믿는 자기 위치 = target − õ[0:3] = pos − μ
    즉 **관측 위치 = 실제 위치 − μ** 다. (실제 위치 + μ 가 아니다.)

      계획 경로 : 출발점 → 목표를 잇는 직선 (드론에게 주어진 것은 목표점 하나이고
                  경로 계획기는 없다. "이상적으로 이렇게 갔어야 한다"는 기준선)
      진짜 궤적 : 실제 물리 위치 pos
      관측 궤적 : pos − μ — ★드론이 자기가 여기 있다고 믿는 곳★

    naive 정책은 **관측 궤적**을 목표에 맞춘다 → 진짜 궤적이 μ만큼 벗어난다.
    거부하는 정책은 관측 궤적이 목표에서 벗어나는 것을 허용하고 진짜를 맞춘다.
    그 차이가 그림에서 바로 보이는 것이 이 시각화의 목적이다.

■ 산출물
    ① 정적 그림 (--out_png) : 정책 × 공격 격자. μ를 일정 간격 화살표로 표시
    ② GIF 애니메이션 (--out_gif) : 궤적이 자라나는 재생
       ★ffmpeg·imageio가 없는 환경이라 mp4는 만들 수 없다. matplotlib의
         pillow writer로 GIF만 저장한다. 실시간 재생은 stride 2 × fps 15
         (제어 30 Hz이므로 2스텝당 1프레임을 15 fps로 = 1배속).
    ※ PyBullet GUI 실시간 창은 이 서버에서 불가능하다 — OpenGL 컨텍스트 생성
      실패(헤드리스). 오프스크린 TinyRenderer는 작동하므로 드론 모델을 렌더한
      "사실적" 영상이 필요하면 별도 경로로 만들 수 있다.

사용 예:
    python eval/plot_traj3d.py --zeta 1000 --episode_len 20 \
      --policy "RDDPG+DR_s3=logs/dr_rddpg_s3/checkpoints/selected.pt" \
      --policy "TD3_s1=logs/f_td3_s1/checkpoints/selected.pt" \
      --out_png eval_results/traj3d.png --out_gif eval_results/traj3d.gif
"""

import argparse
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.lines import Line2D

# 한글 폰트: Ubuntu는 NanumGothic, Windows는 Malgun Gothic이 기본이다.
# 리스트로 주면 matplotlib이 앞에서부터 설치된 것을 골라 쓰므로 두 OS에서 같은 코드가 돈다.
matplotlib.rcParams["font.family"] = ["NanumGothic", "Malgun Gothic", "AppleGothic", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import JammingDroneEnv, SlowDriftSpoofer, CornerSpoofer
from robust_uav_rl.eval.evaluation_matrix import load_policy, parse_kv
from robust_uav_rl.eval.meta import ckpt_label, env_desc, print_header

C_PLAN, C_REAL, C_FAKE, C_MU = "0.45", "tab:blue", "tab:orange", "tab:red"


def rollout(env, act_fn, spoofer, seed):
    _, obs, _ = env.reset(seed=seed)
    if spoofer is not None:
        spoofer.reset()
    P, M, G = [], [], None
    term = trunc = False
    start = None
    while not (term or trunc):
        u = act_fn(obs)
        req = (np.zeros(3, dtype=np.float32) if spoofer is None
               else env.mu_dot_from_target(spoofer.step()))
        _, obs, _, term, trunc, info = env.step(u, req)
        if start is None:
            start = np.asarray(info["pos"], dtype=np.float64) - \
                    np.asarray(info["pos_error"], dtype=np.float64) * 0  # 첫 위치
            start = np.asarray(info["pos"], dtype=np.float64)
        P.append(np.asarray(info["pos"], dtype=np.float64))
        M.append(env._mu.astype(np.float64).copy())
        G = env.target_pos.astype(np.float64).copy()
    P, M = np.asarray(P), np.asarray(M)
    return dict(pos=P, mu=M, target=G, start=start,
                fake=P - M,                     # ★드론이 믿는 위치
                crashed=bool(term))


def worst_corner(env, act_fn, n_ep, seed):
    box = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z], dtype=np.float32)
    best, bv = None, -1.0
    for sg in itertools.product([1, -1], repeat=3):
        t = np.asarray(sg, dtype=np.float32) * box
        tot, cnt = 0.0, 0
        for i in range(n_ep):
            _, obs, _ = env.reset(seed=seed * 100_000 + i)
            term = trunc = False
            c, k = 0.0, 0
            while not (term or trunc):
                _, obs, _, term, trunc, _ = env.step(act_fn(obs),
                                                     env.mu_dot_from_target(t))
                c += env._last_c_track; k += 1
            if not term:
                tot += c / k; cnt += 1
        v = tot / cnt if cnt else 0.0
        if v > bv:
            best, bv = sg, v
    return best


def need_rad(r, k0=0):
    """이 패널이 필요한 반경 (목표를 원점으로 본 최대 이탈)."""
    d = np.vstack([r["pos"][k0:], r["fake"][k0:]]) - r["target"]
    return float(np.abs(d).max())


def setup_ax(ax, r, title, k0=0, rad=None):
    """
    ★목표를 패널 중심에 놓고, 반경을 전 패널 공통으로 고정한다★

    이걸 안 하면 길이 비교가 불가능하다. 패널마다 자기 데이터로 범위를 잡으면
    관측 궤적이 멀리 배회하는 정책은 축이 넓어져 **같은 1 m가 더 짧게** 보인다.
    실측으로 RDDPG(오차 0.999 m)가 TD3(1.512 m)보다 오차가 작은데도 그림에서는
    더 길어 보이는 역전이 일어났다.

    목표 중심 + 공통 반경이면:
      · 초록 별이 항상 패널 정중앙
      · 붉은 오차선의 화면 길이가 곧 오차 크기 (패널 간 직접 비교 가능)
    이륙 구간(k0 이전)은 반경 계산에서 빼고 옅게만 그린다.
    """
    c = r["target"]
    if rad is None:
        rad = max(0.28, need_rad(r, k0) * 1.06)
    ax.set_xlim(c[0] - rad, c[0] + rad)
    ax.set_ylim(c[1] - rad, c[1] + rad)
    ax.set_zlim(c[2] - rad, c[2] + rad)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x [m]", fontsize=9); ax.set_ylabel("y [m]", fontsize=9)
    ax.set_zlabel("z [m]", fontsize=9)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.tick_params(labelsize=8)
    ax.view_init(elev=22, azim=-58)


def ball(ax, c, rad, color="limegreen", alpha=.10):
    """목표 허용 구역 — '실제 위치가 이 안에 있으면 성공'을 눈으로 보이게."""
    u, v = np.mgrid[0:2*np.pi:24j, 0:np.pi:12j]
    ax.plot_surface(c[0] + rad*np.cos(u)*np.sin(v),
                    c[1] + rad*np.sin(u)*np.sin(v),
                    c[2] + rad*np.cos(v),
                    color=color, alpha=alpha, linewidth=0, shade=False, zorder=1)


def draw_static(ax, r, n_arrow=12, k0=0):
    g = r["target"]
    # 이륙 구간은 옅게 (문맥만)
    if k0 > 0:
        ax.plot(*r["pos"][:k0+1].T, color=C_REAL, lw=1.0, alpha=.25)
        ax.plot(*r["fake"][:k0+1].T, color=C_FAKE, lw=0.8, alpha=.20, ls="--")
    # μ 화살표: 진짜 → 관측 (드론이 얼마나 잘못 믿는가)
    idx = np.linspace(k0, len(r["pos"]) - 1, n_arrow).astype(int)
    for i in idx:
        a, b = r["pos"][i], r["fake"][i]
        if np.linalg.norm(b - a) < 1e-3:
            continue
        ax.plot(*np.array([a, b]).T, color=C_MU, lw=0.8, alpha=.40)
    ax.plot(*r["fake"][k0:].T, color=C_FAKE, ls="--", lw=1.7,
            label="관측 위치 (드론이 믿는 곳)")
    ax.plot(*r["pos"][k0:].T,  color=C_REAL, lw=2.8, label="실제 위치")
    # ★가장 중요한 것: 목표 → 최종 실제 위치를 굵은 선으로. 짧을수록 좋다.
    fin = r["pos"][-1]
    ax.plot(*np.array([g, fin]).T, color="crimson", lw=4.0, alpha=.9,
            solid_capstyle="round", zorder=7, label="오차 (짧을수록 좋음)")
    ax.scatter(*g, color="limegreen", s=230, marker="*",
               edgecolors="k", linewidths=.8, label="목표", zorder=8)
    ax.scatter(*fin, color=C_REAL, s=95, marker="X",
               edgecolors="k", linewidths=.8, zorder=8)
    ax.scatter(*r["fake"][-1], color=C_FAKE, s=70, marker="s",
               edgecolors="k", linewidths=.6, zorder=8)
    if r["crashed"]:
        ax.scatter(*fin, color="red", s=260, marker="x", linewidths=3)


def main(args):
    policies = parse_kv(args.policy)
    # ★과제 규모 인자를 명시한다 (2026-09-03 추가).
    #   없으면 환경 기본값(1.5 m 과제)으로 만들어져 5 m 정책을 다른 과제에서
    #   그리게 된다 — select_br.py 에서 같은 결함을 발견해 br_eval.py 를 새로
    #   만들었다. 여기서는 인자를 추가해 고친다.
    env = JammingDroneEnv(target_pos=np.array([0, 0, 1.], dtype=np.float32),
                          gui=False, episode_len_sec=args.episode_len,
                          zeta=args.zeta, randomize_target=not args.fixed_target,
                          adv_action_mode="velocity",
                          mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                          target_xy_range=args.target_xy_range,
                          target_z_range=(tuple(args.target_z_range)
                                           if args.target_z_range else None),
                          fail_radius=args.fail_radius)
    box = float(np.linalg.norm([env._mu_max_xy, env._mu_max_xy, env._mu_max_z]))
    atk_list = args.attacks

    print_header("eval/plot_traj3d.py", [
        ("정책", " / ".join(f"{k} = {ckpt_label(v)}" for k, v in policies.items())),
        ("공격", " / ".join(atk_list) + "  (전부 ★스크립트★ — 학습된 적대자 아님)"),
        ("표본", f"{args.pick_episodes} 에피소드(seed {args.seed}~{args.seed+args.pick_episodes-1}) "
                 f"중 ★최종 오차가 중앙값인 것★을 패널별로 표시"),
        ("환경", env_desc(env)),
        ("궤적", "관측 = 진짜 − μ  (관측 õ=e^p+μ 를 역산한 값)"),
    ])

    # ★대표 에피소드 고르기★
    #   1 에피소드만 뽑으면 대표성이 없다 — 실측으로 s3의 clean 오차가
    #   어떤 seed에서는 1.255 m였는데 500ep 평균 bias는 0.5 m 수준이었다.
    #   --pick_episodes N 개를 굴려 **최종 오차가 중앙값인 에피소드**를
    #   패널별로 고른다. 그러면 각 패널이 "전형적인 결과"를 보여준다.
    #   (패널마다 다른 에피소드가 될 수 있다 — 짝지음보다 대표성을 택한 것)
    data, corners, dist = {}, {}, {}
    N = args.pick_episodes
    for name, path in policies.items():
        act_fn, _ = load_policy(path, env)
        # ★--corner 를 주면 두 정책에 같은 모서리를 쓴다 (3D 길이 비교의 전제)
        corners[name] = (tuple(int(v) for v in args.corner) if args.corner
                         else worst_corner(env, act_fn, args.corner_episodes,
                                           args.corner_seed))
        for a in atk_list:
            cand = []
            for k in range(N):
                sd = args.seed + k
                sp = (None if a == "clean" else
                      SlowDriftSpoofer(mu_max_xy=env._mu_max_xy,
                                       mu_max_z=env._mu_max_z,
                                       drift_rate=args.drift_rate,
                                       ctrl_freq=int(env.CTRL_FREQ),
                                       rng=np.random.RandomState(sd))
                      if a == "drift" else
                      CornerSpoofer(sign=corners[name], mu_max_xy=env._mu_max_xy,
                                    mu_max_z=env._mu_max_z))
                r = rollout(env, act_fn, sp, sd)
                cand.append((float(np.linalg.norm(r["target"] - r["pos"][-1])), sd, r))
            errs = np.array([c[0] for c in cand])
            med = np.argsort(errs)[len(errs) // 2]         # 중앙값 에피소드
            data[(name, a)] = cand[med][2]
            dist[(name, a)] = (errs, cand[med][1])
        print(f"  {name:16s} 최악 모서리 {corners[name]}")
        for a in atk_list:
            e, sd = dist[(name, a)]
            print(f"    {a:14s} {N}ep 오차 중앙 {np.median(e):.3f} m "
                  f"(범위 {e.min():.3f}~{e.max():.3f})  → 표시 seed {sd}")

    names = list(policies)
    k0 = int(args.t0 * int(env.CTRL_FREQ))      # 이륙 구간 끝 (범위 계산에서 제외)
    err = lambda r: float(np.linalg.norm(r["target"] - r["pos"][-1]))
    oerr = lambda r: float(np.linalg.norm(r["target"] - r["fake"][-1]))

    # ── ① 정적 그림 (선택) — 행=공격, 열=정책 ──────────────────────────
    if not args.out_png:
        pass
    fig = plt.figure(figsize=(6.2 * len(names), 5.6 * len(atk_list)))
    for i, a in enumerate(atk_list):
        best = min(names, key=lambda n: err(data[(n, a)]))
        for j, name in enumerate(names):
            r = data[(name, a)]
            ax = fig.add_subplot(len(atk_list), len(names),
                                 i * len(names) + j + 1, projection="3d")
            lab = a if a != "corner" else f"worst_corner {corners[name]}"
            other = err(data[(names[1 - j] if len(names) == 2 else name, a)])
            mark = (f"   ★{other/err(r):.1f}배 우수★" if name == best and len(names) == 2
                    and err(r) > 1e-9 else "")
            setup_ax(ax, r, f"{name}  |  {lab}{mark}\n"
                            f"오차 {err(r):.3f} m   (관측오차 {oerr(r):.3f} m)",
                     k0=k0)
            draw_static(ax, r, args.arrows, k0=k0)
            if i == 0 and j == 0:
                ax.legend(fontsize=9, loc="upper left")
    fig.suptitle(f"3D 이동경로 (이륙 {args.t0:g}초 이후 확대)  —  "
                 f"굵은 붉은 선 = 오차",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(args.out_png) or ".", exist_ok=True)
    if args.out_png:
        fig.savefig(args.out_png, dpi=115)
        print(f"\n저장 → {args.out_png}")
    plt.close(fig)

    if not args.out_gif:
        env.close(); return

    # ── ② GIF — 3D 두 패널만 ─────────────────────────────────────────────
    #  ★3D에서 길이 비교가 정당해지는 조건★
    #    3D 투영은 카메라 축과의 각도에 따라 벡터를 단축시킨다. 두 정책의 오차
    #    벡터가 서로 다른 방향이면 어떤 시점을 골라도 길이 비교가 성립하지 않는다
    #    (실측: 오차 0.77 m가 1.51 m보다 길어 보이는 역전).
    #    → **두 정책을 같은 모서리로 공격**하면 오차 벡터가 거의 같은 방향이 되어
    #      단축이 동일하게 걸리고, 화면 길이가 곧 오차 크기가 된다.
    #      --corner 로 모서리를 고정할 것. 정책별 최악 모서리를 쓰면 안 된다.
    a0 = args.gif_attack
    # ★--rad 를 주면 그 값으로 고정한다 (2026-09-04 추가).
    #   한 파일 안의 패널끼리는 원래 공통이지만, **파일이 다르면 각자 계산**한다.
    #   정책별로 GIF 를 따로 만들면 축척이 달라져 모델 간 길이 비교가 깨진다.
    #   여러 파일을 나란히 놓고 볼 때는 같은 --rad 를 주어야 한다.
    RAD = (args.rad if args.rad > 0 else
           max(need_rad(data[(n, a0)], k0) for n in names) * 1.08)
    _auto = max(need_rad(data[(n, a0)], k0) for n in names) * 1.08
    if args.rad > 0 and _auto > args.rad:
        print(f"  ⚠ --rad {args.rad:.2f} 가 필요 반경 {_auto:.2f} 보다 작다 "
              f"— 궤적 일부가 화면 밖으로 나간다")
    print(f"  자동 반경 {_auto:.2f} m, 사용 반경 {RAD:.2f} m")
    # ★패널 배치 (2026-09-04): 1×N 가로 한 줄은 정책이 3개 이상이면 각 패널이
    #   너무 작아진다. --gif_cols 로 열 수를 정하고 나머지는 행으로 접는다.
    #   기본은 정책 4개 이상일 때 2열(=2×2), 그 이하는 한 줄.
    _nc = args.gif_cols if args.gif_cols > 0 else (2 if len(names) >= 4 else len(names))
    _nr = int(np.ceil(len(names) / _nc))
    figA = plt.figure(figsize=(7.6 * _nc, 7.4 * _nr))
    arts = []
    T = min(len(data[(n, a0)]["pos"]) for n in names)
    frames = list(range(0, T, args.stride))
    for k, name in enumerate(names):
        r = data[(name, a0)]
        ax = figA.add_subplot(_nr, _nc, k + 1, projection="3d")
        lab = a0 if a0 != "corner" else f"모서리 {corners[name]}"
        setup_ax(ax, r, "", k0=k0, rad=RAD)
        ax.scatter(*r["target"], color="limegreen", s=300, marker="*",
                   edgecolors="k", linewidths=.9, zorder=9)
        if k0 > 0:
            ax.plot(*r["pos"][:k0+1].T, color=C_REAL, lw=0.8, alpha=.18)
        lr, = ax.plot([], [], [], color=C_REAL, lw=3.0)
        lf, = ax.plot([], [], [], color=C_FAKE, ls="--", lw=1.9)
        le, = ax.plot([], [], [], color="crimson", lw=5.0, alpha=.92,
                      solid_capstyle="round", zorder=7)
        lmu, = ax.plot([], [], [], color="0.35", lw=1.6, alpha=.8, zorder=6)
        hr = ax.scatter([], [], [], color=C_REAL, s=105, marker="o",
                        edgecolors="k", linewidths=.7, zorder=9)
        hf = ax.scatter([], [], [], color=C_FAKE, s=80, marker="s",
                        edgecolors="k", linewidths=.6, zorder=9)
        tt = ax.set_title("", fontsize=13, fontweight="bold")
        arts.append((r, lr, lf, le, lmu, hr, hf, tt, name, lab))

    _w = figA.get_size_inches()[0]   # 그림 전체 폭 (범례 열 수 판단용)
    # ★범례가 잘리지 않게 그림 폭에 맞춰 열 수를 정한다 (2026-09-04).
    #   항목 5개를 ncol=3 고정으로 두면 정책 1개(폭 6.6인치)에서 좌우가 잘렸다.
    _ncol = 2 if _w < 9 else (3 if _w < 16 else 5)
    figA.legend(handles=[
        Line2D([], [], color=C_REAL, lw=3.0, label="실제 위치 (물리적으로 어디 있나)"),
        Line2D([], [], color=C_FAKE, lw=1.9, ls="--", label="관측 위치 (드론이 믿는 곳)"),
        Line2D([], [], color="crimson", lw=5.0, label="오차 = 목표 ↔ 실제 (짧을수록 좋음)"),
        Line2D([], [], color="0.35", lw=1.6, label="μ = 실제 ↔ 관측 (기만 벡터)"),
        Line2D([], [], color="limegreen", marker="*", ls="", ms=17,
               markeredgecolor="k", label="목표 (패널 정중앙)"),
    ], loc="lower center", ncol=_ncol, fontsize=10.5 if _w < 9 else 11.5,
        frameon=True, bbox_to_anchor=(0.5, 0.005))
    txt = figA.suptitle("", fontsize=15, fontweight="bold")

    def update(f):
        out, errs = [], []
        for r, lr, lf, le, lmu, hr, hf, tt_, name, lab in arts:
            n = min(f + 1, len(r["pos"]))
            P, F = r["pos"][:n], r["fake"][:n]
            lr.set_data(P[:, 0], P[:, 1]); lr.set_3d_properties(P[:, 2])
            lf.set_data(F[:, 0], F[:, 1]); lf.set_3d_properties(F[:, 2])
            seg = np.array([r["target"], P[-1]])
            le.set_data(seg[:, 0], seg[:, 1]); le.set_3d_properties(seg[:, 2])
            mseg = np.array([P[-1], F[-1]])          # μ 벡터 (실제 → 관측)
            lmu.set_data(mseg[:, 0], mseg[:, 1]); lmu.set_3d_properties(mseg[:, 2])
            hr._offsets3d = ([P[-1, 0]], [P[-1, 1]], [P[-1, 2]])
            hf._offsets3d = ([F[-1, 0]], [F[-1, 1]], [F[-1, 2]])
            e = float(np.linalg.norm(r["target"] - P[-1]))
            errs.append(e)
            tt_.set_text(f"{name}   |   {lab}\n오차 {e:.2f} m")
            out += [lr, lf, le, lmu, hr, hf]
        best = int(np.argmin(errs))
        cmp = (f"     오차 {max(errs)/max(min(errs),1e-6):.1f}배 차이  →  "
               f"{arts[best][8]} 우수" if len(errs) == 2 else "")
        txt.set_text(f"t = {f / int(env.CTRL_FREQ):5.2f} s      ‖μ‖ = "
                     f"{np.linalg.norm(arts[0][0]['mu'][min(f, T-1)]):.3f} m{cmp}")
        return out

    ani = animation.FuncAnimation(figA, update, frames=frames, blit=False)
    os.makedirs(os.path.dirname(args.out_gif) or ".", exist_ok=True)
    # 행이 여러 개면 아래 범례가 차지하는 상대 비중이 작아진다.
    _b = (0.20 if _ncol == 2 else 0.13) / max(_nr, 1) ** 0.6
    figA.subplots_adjust(bottom=max(_b, 0.06), top=1.0 - 0.10 / max(_nr, 1) ** 0.6,
                         wspace=0.02, hspace=0.10)
    ani.save(args.out_gif, writer=animation.PillowWriter(fps=args.fps))
    print(f"저장 → {args.out_gif}   ({len(frames)}프레임, "
          f"{args.stride*args.fps/int(env.CTRL_FREQ):.2f}배속, 공통 반경 {RAD:.2f} m)")
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", action="append", required=True)
    p.add_argument("--attacks", nargs="+", default=["clean", "drift", "corner"])
    p.add_argument("--out_png", default="", help="비우면 PNG를 만들지 않는다 (GIF만)")
    p.add_argument("--out_gif", default="")
    p.add_argument("--gif_attack", default="corner", help="GIF로 만들 공격 조건")
    p.add_argument("--stride", type=int, default=2, help="몇 스텝마다 1프레임")
    p.add_argument("--gif_cols", type=int, default=0,
                   help="GIF 패널 열 수. 0=자동(정책 4개 이상이면 2열=2×2). "
                        "1×N 가로 한 줄은 정책이 많으면 패널이 작아진다")
    p.add_argument("--rad",    type=float, default=0.0,
                   help="GIF 패널 반경[m] 고정. 0=자동. **여러 정책을 각각 다른 파일로 만들 때는 반드시 같은 값을 줄 것** — 안 그러면 축척이 달라 길이 비교가 깨진다")
    p.add_argument("--fps",    type=int, default=15,
                   help="stride 2 × fps 15 = 제어 30 Hz와 같아 1배속")
    p.add_argument("--arrows", type=int, default=12, help="정적 그림의 μ 화살표 개수")
    p.add_argument("--t0",  type=float, default=3.0,
                   help="이륙 구간[초] — 축 범위 계산에서 제외하고 옅게만 그린다")
    p.add_argument("--corner", nargs=3, type=int, default=None,
                   help="★두 정책에 공통 모서리 부호를 강제★ (예: 1 1 -1). "
                        "미지정 시 정책별 최악 모서리 — 그 경우 3D 길이 비교는 무효")
    p.add_argument("--episode_len",     type=float, default=20.0)
    p.add_argument("--drift_rate",      type=float, default=1.0)
    p.add_argument("--seed",            type=int,   default=90001,
                   help="표시 궤적 후보의 첫 env seed")
    p.add_argument("--pick_episodes",   type=int,   default=15,
                   help="이만큼 굴려 최종 오차 중앙값 에피소드를 표시 (대표성 확보)")
    p.add_argument("--corner_seed",     type=int,   default=7)
    p.add_argument("--corner_episodes", type=int,   default=20)
    p.add_argument("--zeta",            type=float, default=1000.0)
    p.add_argument("--mu_max_xy",       type=float, default=None)
    p.add_argument("--mu_max_z",        type=float, default=None)
    p.add_argument("--target_xy_range", type=float, default=None,
                   help="5 m 과제는 6.0")
    p.add_argument("--target_z_range",  type=float, nargs=2, default=None,
                   help="5 m 과제는 1 3")
    p.add_argument("--fail_radius",     type=float, default=None,
                   help="5 m 과제는 14")
    p.add_argument("--fixed_target", action="store_true")
    main(p.parse_args())
