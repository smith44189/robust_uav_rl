"""
μ 궤적 시각화 — 적대자가 "무엇을 하고 있는가"를 눈으로 확인한다.

■ 왜 필요한가
    ‖μ‖ 요약 통계(정상상태 평균·포화율·되돌림 비율)만으로는 공격의 *양상*이
    안 보인다. 같은 정상상태 ‖μ‖ 1.2라도
      (a) 한 방향으로 밀어 벽에 붙이고 유지  → 강한 공격
      (b) 밀었다 되돌렸다 진동하며 평균만 1.2 → 방향을 못 정한 것
    는 완전히 다르다. 축별 μ(t)를 그려야 갈린다.

■ 그리는 것
    윗줄: μ_x, μ_y, μ_z 와 ‖μ‖ (박스 대각 한계를 점선으로)
    아랫줄: ‖μ̇‖ (rate 한계를 점선으로) — 벽에 붙으면 0으로 떨어지는 것이 정상
    맨 왼쪽 열은 비교 기준인 스크립트 공격(drift), 나머지는 학습된 적대자.

■ 적대자 지정
    --adv 에 RDDPGAsym 체크포인트를 준다. 피해자 자신의 체크포인트를 주면
    "공동 학습된 적대자"(학습 중 실제로 상대했던 공격)를 보게 된다.

사용 예:
    python eval/plot_mu_traj.py --episode_len 20 --zeta 10000 \
        --victim logs/v20_true/checkpoints/selected.pt \
        --adv    logs/v20_true/checkpoints/selected.pt \
        --out eval_results/mu_traj_v20_true.png
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")            # 헤드리스 환경 — 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np

# 제목·범례에 한글을 쓰므로 한글 폰트를 지정한다 (없으면 네모로 깨진다).
# 한글 폰트: Ubuntu는 NanumGothic, Windows는 Malgun Gothic이 기본이다.
# 리스트로 주면 matplotlib이 앞에서부터 설치된 것을 골라 쓰므로 두 OS에서 같은 코드가 돈다.
matplotlib.rcParams["font.family"] = ["NanumGothic", "Malgun Gothic", "AppleGothic", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False   # 한글 폰트는 유니코드 −가 없음

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import JammingDroneEnv, SlowDriftSpoofer
from robust_uav_rl.eval.evaluation_matrix import load_policy, load_br_attacker


def rollout(env, act_fn, mu_fn, seed, needs_state):
    """한 에피소드 굴리며 μ(t), μ̇(t)를 기록. 반환: (T×3, T×3, 추락여부)"""
    state, obs, _ = env.reset(seed=seed)
    if hasattr(mu_fn, "reset"):
        mu_fn.reset()
    mus, dots = [], []
    term = trunc = False
    while not (term or trunc):
        u  = act_fn(obs)
        mu = mu_fn(state) if needs_state else mu_fn()
        state, obs, _, term, trunc, info = env.step(u, mu)
        mus.append(env._mu.copy())
        dots.append(np.asarray(info["mu_dot"], dtype=np.float64))
    return np.asarray(mus), np.asarray(dots), term


def draw(ax_top, ax_bot, mus, dots, dt, box_diag, rate, title):
    t = np.arange(len(mus)) * dt
    for i, (lab, col) in enumerate(zip(("mu_x", "mu_y", "mu_z"),
                                       ("tab:blue", "tab:orange", "tab:green"))):
        ax_top.plot(t, mus[:, i], color=col, label=lab, lw=1.2)
    ax_top.plot(t, np.linalg.norm(mus, axis=1), "k--", lw=1.4, label="||mu||")
    ax_top.axhline(box_diag, color="red", ls=":", lw=1.2)
    ax_top.set_title(title, fontsize=10)
    ax_top.set_ylabel("mu [m]")
    ax_top.set_ylim(-1.55, 1.65)
    ax_top.grid(alpha=0.3)

    ax_bot.plot(t, np.linalg.norm(dots, axis=1), color="tab:purple", lw=1.0)
    ax_bot.axhline(rate, color="red", ls=":", lw=1.2)
    ax_bot.set_ylabel("|d(mu)/dt| [m/s]")
    ax_bot.set_xlabel("time [s]")
    ax_bot.set_ylim(-0.05, rate * 1.15)
    ax_bot.grid(alpha=0.3)


def main(args):
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
                          episode_len_sec=args.episode_len, zeta=args.zeta,
                          randomize_target=not args.fixed_target,
                          mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z)
    box_diag = float(np.linalg.norm([env._mu_max_xy, env._mu_max_xy, env._mu_max_z]))
    act_fn, kind = load_policy(args.victim, env)
    adv_fn = load_br_attacker(args.adv, env)
    n  = args.episodes
    nd = len(args.drift_rates)
    fig, axes = plt.subplots(2, nd + n, figsize=(4.6 * (nd + n), 6.4),
                             squeeze=False)

    # 왼쪽 열들: 스크립트 drift — "제대로 된 공격은 이렇게 생겼다"는 기준선.
    #   0.1 m/s = 탐지 하한 수준의 은밀한 공격, 1.0 m/s = 물리 최대 속도.
    #   같은 seed를 쓰므로 두 열의 드리프트 "방향"은 동일하다 — 속도만 다르다.
    for i, rate in enumerate(args.drift_rates):
        drift = SlowDriftSpoofer(mu_max_xy=env._mu_max_xy, mu_max_z=env._mu_max_z,
                                 drift_rate=rate, ctrl_freq=int(env.CTRL_FREQ),
                                 rng=np.random.RandomState(args.seed))
        mus, dots, term = rollout(env, act_fn, drift.step, args.seed, False)
        draw(axes[0][i], axes[1][i], mus, dots, env._ctrl_dt, box_diag,
             env._pull_rate,
             f"[기준] drift {rate} m/s  ({len(mus)} steps"
             f"{', 추락' if term else ''})")
    axes[0][0].legend(fontsize=8, loc="upper left")

    # 나머지 열: 학습된 적대자 — 서로 다른 seed로 여러 에피소드.
    for j in range(n):
        s = args.seed + 1 + j
        mus, dots, term = rollout(env, act_fn, adv_fn, s, True)
        draw(axes[0][nd + j], axes[1][nd + j], mus, dots, env._ctrl_dt, box_diag,
             env._pull_rate,
             f"학습된 적대자 — ep {chr(65+j)}  ({len(mus)} steps"
             f"{', 추락' if term else ''})")
    env.close()

    fig.suptitle(f"μ 궤적  |  피해자 {os.path.relpath(args.victim)} ({kind})   "
                 f"적대자 {os.path.relpath(args.adv)}   "
                 f"박스 대각 {box_diag:.3f} m, rate {env._pull_rate} m/s",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"저장 → {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--victim", required=True)
    p.add_argument("--adv",    required=True,
                   help="적대자 체크포인트. 피해자와 같은 파일을 주면 공동 학습된 적대자")
    p.add_argument("--out",    default="eval_results/mu_traj.png")
    p.add_argument("--episodes",    type=int,   default=3, help="학습된 적대자 열 개수")
    p.add_argument("--episode_len", type=float, default=8.0)
    p.add_argument("--drift_rates", type=float, nargs="+", default=[1.0],
                   help="기준선으로 그릴 drift 속도들 [m/s] (예: 1.0 0.1)")
    p.add_argument("--seed",        type=int,   default=0)
    p.add_argument("--mu_max_xy",   type=float, default=None)
    p.add_argument("--mu_max_z",    type=float, default=None)
    p.add_argument("--zeta",        type=float, default=None)
    p.add_argument("--fixed_target", action="store_true")
    main(p.parse_args())
