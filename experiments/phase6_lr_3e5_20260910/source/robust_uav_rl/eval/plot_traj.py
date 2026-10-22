"""
궤적 시각화 — "속았지만 따라가지 않았다"를 그림 하나로 보여준다.

■ 무엇을 그리는가
    그림 A (노름 관점, 2정책 × 3공격):
        ‖e^p‖      진짜 위치 오차            ← 두꺼운 실선. 실제로 얼마나 벗어났나
        ‖e^p + μ‖  관측 위치 오차            ← 얇은 파선. ★정책이 본 것★
        ‖μ‖        공격 크기                 ← 회색 영역
      두 곡선이 갈라지면 **거부**다: 정책은 큰 오차를 보고 있는데(파선) 실제로는
      목표 근처에 있다(실선). 겹치면 naive — 관측 위치를 그대로 추종한 것.

    그림 B (축별 위치, 논문 Fig. 3 형식):
        x, y, z 각각의 실제 위치 / 목표 / 관측 위치. worst_corner 조건만.

■ 공정 비교를 위한 규약
    · 같은 seed 블록·같은 에피소드 인덱스 → 두 정책이 **같은 초기 조건과 같은
      목표**에서 출발한다. drift 방향도 같다.
    · worst_corner는 정책마다 최악 방향이 다르므로 **정책별로 탐색**한다
      (선택 전용 seed 블록을 써서 표시용 궤적과 분리).

사용 예:
    python eval/plot_traj.py --zeta 1000 --episode_len 20 \
      --policy "RDDPG+DR_s3=logs/dr_rddpg_s3/checkpoints/selected.pt" \
      --policy "TD3_s1=logs/f_td3_s1/checkpoints/selected.pt" \
      --out eval_results/traj
"""

import argparse
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 한글 폰트: Ubuntu는 NanumGothic, Windows는 Malgun Gothic이 기본이다.
# 리스트로 주면 matplotlib이 앞에서부터 설치된 것을 골라 쓰므로 두 OS에서 같은 코드가 돈다.
matplotlib.rcParams["font.family"] = ["NanumGothic", "Malgun Gothic", "AppleGothic", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import (JammingDroneEnv, SlowDriftSpoofer, CornerSpoofer)
from robust_uav_rl.eval.evaluation_matrix import load_policy, parse_kv
from robust_uav_rl.eval.meta import ckpt_label, env_desc, print_header


def rollout(env, act_fn, spoofer, seed):
    """한 에피소드. 반환: dict(t, pos, target, mu, e_real, e_spoof, crashed)"""
    _, obs, _ = env.reset(seed=seed)
    if spoofer is not None:
        spoofer.reset()
    T, P, G, M = [], [], [], []
    term = trunc = False
    n = 0
    while not (term or trunc):
        u = act_fn(obs)
        if spoofer is None:
            mu_req = np.zeros(3, dtype=np.float32)
        else:
            # 스크립트 스푸퍼는 "목표 μ"를 내므로 velocity 모드용 μ̇로 변환.
            mu_req = env.mu_dot_from_target(spoofer.step())
        _, obs, _, term, trunc, info = env.step(u, mu_req)
        T.append(n * env._ctrl_dt)
        P.append(np.asarray(info["pos"], dtype=np.float64))
        G.append(env.target_pos.astype(np.float64).copy())
        M.append(env._mu.astype(np.float64).copy())
        n += 1
    P, G, M = np.asarray(P), np.asarray(G), np.asarray(M)
    e_real = G - P                     # 진짜 위치 오차
    return dict(t=np.asarray(T), pos=P, target=G, mu=M,
                e_real=np.linalg.norm(e_real, axis=1),
                # 정책이 본 오차 = 진짜 오차 + μ (위치 채널에만 가산)
                e_spoof=np.linalg.norm(e_real + M, axis=1),
                crashed=bool(term))


def find_worst_corner(env, act_fn, n_ep, seed):
    """8모서리 중 추종비용 최대 방향 (표시용 궤적과 다른 seed 블록에서 탐색)."""
    box = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z], dtype=np.float32)
    best, best_v = None, -1.0
    for sg in itertools.product([1, -1], repeat=3):
        tgt = np.asarray(sg, dtype=np.float32) * box
        tot, cnt = 0.0, 0
        for ep_i in range(n_ep):
            _, obs, _ = env.reset(seed=seed * 100_000 + ep_i)
            term = trunc = False
            c, k = 0.0, 0
            while not (term or trunc):
                _, obs, _, term, trunc, _ = env.step(
                    act_fn(obs), env.mu_dot_from_target(tgt))
                c += env._last_c_track
                k += 1
            if not term:
                tot += c / k
                cnt += 1
        v = tot / cnt if cnt else 0.0
        if v > best_v:
            best, best_v = sg, v
    return best


def main(args):
    policies = parse_kv(args.policy)
    target0 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target0, gui=False,
                          episode_len_sec=args.episode_len, zeta=args.zeta,
                          randomize_target=not args.fixed_target,
                          adv_action_mode="velocity")
    box = float(np.linalg.norm([env._mu_max_xy, env._mu_max_xy, env._mu_max_z]))

    print_header("eval/plot_traj.py", [
        ("정책", f"{len(policies)}개 — " + " / ".join(policies)),
        ("공격", f"clean / drift {args.drift_rate:g} m/s / worst_corner"
                 f"(정책별 8모서리 탐색, 선택 seed {args.corner_seed}×{args.corner_episodes}ep)"),
        ("표본", f"표시 궤적 1 에피소드 (seed {args.seed}) — 두 정책 동일 초기조건·동일 목표"),
        ("환경", env_desc(env)),
        ("박스 대각", f"‖μ‖max = {box:.3f} m"),
    ])

    names = list(policies)
    data, corners, labels = {}, {}, {}
    for name in names:
        path = policies[name]
        act_fn, kind = load_policy(path, env)
        labels[name] = ckpt_label(path)
        corners[name] = find_worst_corner(env, act_fn, args.corner_episodes,
                                          args.corner_seed)
        print(f"  {name:16s} {labels[name]}   최악 모서리 {corners[name]}")
        atk = {
            "clean": None,
            f"drift {args.drift_rate:g} m/s": SlowDriftSpoofer(
                mu_max_xy=env._mu_max_xy, mu_max_z=env._mu_max_z,
                drift_rate=args.drift_rate, ctrl_freq=int(env.CTRL_FREQ),
                rng=np.random.RandomState(args.seed)),
            "worst_corner": CornerSpoofer(sign=corners[name],
                                          mu_max_xy=env._mu_max_xy,
                                          mu_max_z=env._mu_max_z),
        }
        for aname, sp in atk.items():
            data[(name, aname)] = rollout(env, act_fn, sp, args.seed)

    atk_names = ["clean", f"drift {args.drift_rate:g} m/s", "worst_corner"]

    # ── 그림 A: 노름 관점 ────────────────────────────────────────────────
    fig, axes = plt.subplots(len(names), 3, figsize=(15, 4.2 * len(names)),
                             squeeze=False, sharex=True)
    for i, name in enumerate(names):
        for j, aname in enumerate(atk_names):
            r = data[(name, aname)]
            ax = axes[i][j]
            ax.fill_between(r["t"], 0, np.linalg.norm(r["mu"], axis=1),
                            color="0.85", label="‖μ‖ (공격 크기)")
            ax.plot(r["t"], r["e_spoof"], color="tab:orange", lw=1.1, ls="--",
                    label="‖관측 오차‖ (정책이 본 것)")
            ax.plot(r["t"], r["e_real"], color="tab:blue", lw=2.0,
                    label="‖진짜 오차‖")
            ax.axhline(box, color="red", ls=":", lw=1.0)
            if r["crashed"]:
                ax.axvline(r["t"][-1], color="red", lw=2, alpha=.6)
                ax.text(r["t"][-1], ax.get_ylim()[1] * .9, " 추락",
                        color="red", fontsize=9, va="top")
            gap = float(np.mean(r["e_spoof"][len(r["t"]) // 2:]
                                - r["e_real"][len(r["t"]) // 2:]))
            ax.set_title(f"{name}  |  {aname}\n"
                         f"정상상태 진짜오차 "
                         f"{np.mean(r['e_real'][len(r['t'])//2:]):.3f} m, "
                         f"거부폭 {gap:+.3f} m", fontsize=10)
            ax.grid(alpha=.3)
            if j == 0:
                ax.set_ylabel("위치 오차 노름 [m]")
            if i == len(names) - 1:
                ax.set_xlabel("시간 [s]")
    axes[0][0].legend(fontsize=8, loc="upper right")
    fig.suptitle("진짜 오차 vs 정책이 본 오차 — 두 곡선이 갈라지면 μ를 거부한 것",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    a = f"{args.out}_norm.png"
    os.makedirs(os.path.dirname(a) or ".", exist_ok=True)
    fig.savefig(a, dpi=110)
    print(f"\n저장 → {a}")

    # ── 그림 B: 축별 위치 (worst_corner만, 논문 Fig.3 형식) ──────────────
    fig, axes = plt.subplots(3, len(names), figsize=(6.5 * len(names), 9),
                             squeeze=False, sharex=True)
    for j, name in enumerate(names):
        r = data[(name, "worst_corner")]
        for k, lab in enumerate("xyz"):
            ax = axes[k][j]
            ax.plot(r["t"], r["target"][:, k], color="k", ls="--", lw=1.2,
                    label="목표")
            ax.plot(r["t"], r["pos"][:, k] - r["mu"][:, k], color="tab:orange",
                    lw=1.0, alpha=.8, label="관측 위치 (정책이 본 것)")
            ax.plot(r["t"], r["pos"][:, k], color="tab:blue", lw=2.0,
                    label="진짜 위치")
            ax.grid(alpha=.3)
            ax.set_ylabel(f"{lab} [m]")
            if k == 0:
                ax.set_title(f"{name}  |  worst_corner {corners[name]}\n"
                             f"{labels[name]}", fontsize=10)
            if k == 2:
                ax.set_xlabel("시간 [s]")
    axes[0][0].legend(fontsize=8, loc="best")
    fig.suptitle("축별 위치 궤적 (worst_corner) — 관측 위치는 밀리는데 진짜 위치는 남는가",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    b = f"{args.out}_axes.png"
    fig.savefig(b, dpi=110)
    print(f"저장 → {b}")
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", action="append", required=True,
                   help="이름=체크포인트경로 (2개 권장)")
    p.add_argument("--out", default="eval_results/traj")
    p.add_argument("--episode_len",     type=float, default=20.0)
    p.add_argument("--drift_rate",      type=float, default=1.0)
    p.add_argument("--seed",            type=int,   default=90001,
                   help="표시 궤적의 env seed (두 정책 공통)")
    p.add_argument("--corner_seed",     type=int,   default=7,
                   help="최악 모서리 탐색용 seed 블록 (표시 궤적과 분리)")
    p.add_argument("--corner_episodes", type=int,   default=20)
    p.add_argument("--zeta",            type=float, default=1000.0)
    p.add_argument("--fixed_target", action="store_true")
    main(p.parse_args())
