"""
두 가지를 확인한다.

■ 확인 ① — 공격별 ‖μ(t)‖ 프로파일: "적은 언제 최대에 도달하는가"
    `SlowDriftSpoofer`를 읽으면 각 축이 **독립적으로** 박스에 클립된다:
        μ ← clip(μ + d·(rate/f), ±box)      d = 구면 균등 무작위 단위벡터
    따라서 d_i ≠ 0 인 모든 축이 결국 ±box_i 에 도달한다 →
    ★drift도 충분히 오래 두면 반드시 "어떤 모서리"에 안착한다★.
    축 i의 포화 시각 = box_i / (|d_i|·rate) 이고, 가장 작은 |d_i|가 전체 도달 시각을
    지배한다. 즉 drift와 worst_corner의 차이는 **최종 크기가 아니라**
      (a) 어느 모서리인가 — 무작위 vs 적대적으로 선택된 최악
      (b) 언제 도달하는가 — 축별로 엇갈린 도착 vs 최단 경로
    이 둘뿐이다. 이름이 "slow drift"라 오해하기 쉬우므로 실측으로 확인한다.

■ 확인 ② — clean에서 진짜 오차가 시간에 따라 표류하는가
    traj_norm.png 좌상단에서 RDDPG+DR_s3의 clean 진짜 오차가 0.2 m → 1.2 m로
    단조 상승했다(1 에피소드). clean 열세(2.93 vs 1.06)가 "정착 위치가 나쁘다"가
    아니라 **"시간이 갈수록 표류한다"**일 수 있다. 여러 에피소드로 재현되는지 본다.
    구분 지표: 전반 평균 vs 후반 평균. 표류면 후반이 크고, 단순 정착 오차면 같다.

사용 예:
    python eval/clean_drift.py --episodes 20 --zeta 1000 --episode_len 20 \
      --policy "RDDPG+DR_s3=logs/dr_rddpg_s3/checkpoints/selected.pt" \
      --policy "TD3_s1=logs/f_td3_s1/checkpoints/selected.pt" \
      --out eval_results/clean_drift.png
"""

import argparse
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

from robust_uav_rl.envs import JammingDroneEnv, SlowDriftSpoofer, CornerSpoofer
from robust_uav_rl.eval.evaluation_matrix import load_policy, parse_kv
from robust_uav_rl.eval.meta import ckpt_label, env_desc, print_header
from robust_uav_rl.train_phase2 import (add_env_sensor_args,  # noqa: E402
                                        env_sensor_kwargs)


def run(env, act_fn, spoofer, seed_block, n_ep):
    """반환: (오차 시계열 리스트, μ노름 시계열 리스트, 추락수)"""
    errs, mus, crash = [], [], 0
    for ep_i in range(n_ep):
        _, obs, _ = env.reset(seed=seed_block * 100_000 + ep_i)
        if spoofer is not None:
            spoofer.reset()
        e, m = [], []
        term = trunc = False
        while not (term or trunc):
            req = (np.zeros(3, dtype=np.float32) if spoofer is None
                   else env.mu_dot_from_target(spoofer.step()))
            _, obs, _, term, trunc, info = env.step(act_fn(obs), req)
            e.append(float(np.linalg.norm(info["pos_error"])))
            m.append(float(np.linalg.norm(env._mu)))
        errs.append(np.asarray(e)); mus.append(np.asarray(m))
        crash += int(term)
    return errs, mus, crash


def pad(series):
    """길이가 다른 시계열을 NaN 패딩해 (n, T) 배열로."""
    T = max(len(s) for s in series)
    A = np.full((len(series), T), np.nan)
    for i, s in enumerate(series):
        A[i, :len(s)] = s
    return A


def main(args):
    policies = parse_kv(args.policy)
    env = JammingDroneEnv(target_pos=np.array([0, 0, 1.], dtype=np.float32),
          # ★환경 센서·상자 인자는 학습과 같은 단일 출처에서 온다.
          #   없으면 52차원 기본 환경이 만들어져 68차원 정책과 맞지 않는다.
          **env_sensor_kwargs(args),
                          gui=False, episode_len_sec=args.episode_len,
                          zeta=args.zeta, randomize_target=True,
                          adv_action_mode="velocity")
    box = float(np.linalg.norm([env._mu_max_xy, env._mu_max_xy, env._mu_max_z]))
    ATK = [("clean", None),
           ("drift_covert 0.1", ("drift", 0.1)),
           ("drift 1.0", ("drift", 1.0)),
           ("worst_corner", ("corner", None))]

    print_header("eval/clean_drift.py", [
        ("정책", " / ".join(f"{k} = {ckpt_label(v)}" for k, v in policies.items())),
        ("공격", " / ".join(a for a, _ in ATK)),
        ("표본", f"{args.episodes} 에피소드 × seed 블록 {args.seed} (조건·정책 공통)"),
        ("환경", env_desc(env)),
        ("박스 대각", f"‖μ‖max = {box:.3f} m"),
    ])

    res = {}
    for name, path in policies.items():
        act_fn, _ = load_policy(path, env)
        for aname, spec in ATK:
            if spec is None:
                sp = None
            elif spec[0] == "drift":
                sp = SlowDriftSpoofer(mu_max_xy=env._mu_max_xy,
                                      mu_max_z=env._mu_max_z, drift_rate=spec[1],
                                      ctrl_freq=int(env.CTRL_FREQ),
                                      rng=np.random.RandomState(args.seed))
            else:
                sp = CornerSpoofer(mu_max_xy=env._mu_max_xy,
                                   mu_max_z=env._mu_max_z,
                                   rng=np.random.RandomState(args.seed))
            res[(name, aname)] = run(env, act_fn, sp, args.seed, args.episodes)

    # ── 확인 ①: ‖μ(t)‖ 도달 시각 ─────────────────────────────────────────
    print("■ 확인 ① — 적이 최대에 도달하는 시각 (‖μ‖가 박스 대각의 90%=1.302 도달)")
    print(f"  {'공격':18s}{'정상상태 ‖μ‖':>13}{'90% 도달 중앙값':>16}{'20초내 도달률':>14}"
          f"{'완주':>11}")
    name0 = list(policies)[0]
    for aname, _ in ATK:
        if aname == "clean":
            continue
        M = pad(res[(name0, aname)][1])
        # ★추락 에피소드는 후반이 전부 NaN이라 행 평균이 nan이 된다 → nanmean으로
        #   집계하고, 완주한 에피소드 수를 함께 낸다.
        with np.errstate(all="ignore"):
            ss = np.nanmean(M[:, M.shape[1] // 2:], axis=1)
        nfull = int(np.sum(~np.isnan(ss)))
        hit = []
        for row in M:
            idx = np.where(row >= 0.9 * box)[0]
            hit.append(idx[0] * env._ctrl_dt if len(idx) else np.nan)
        hit = np.asarray(hit)
        frac = float(np.mean(~np.isnan(hit))) * 100
        med = np.nanmedian(hit) if frac > 0 else float("nan")
        print(f"  {aname:18s}{np.nanmean(ss):>13.3f}{med:>15.2f}s{frac:>13.0f}%"
              f"{nfull:>10}/{len(ss)}")

    # ── 확인 ②: clean 표류 ───────────────────────────────────────────────
    print("\n■ 확인 ② — clean에서 진짜 오차가 표류하는가 (전반 vs 후반 평균)")
    print(f"  {'정책':16s}{'전반 0~10초':>12}{'후반 10~20초':>13}{'비':>7}{'최종 2초':>10}{'추락':>7}")
    for name in policies:
        E = pad(res[(name, "clean")][0])
        h = E.shape[1] // 2
        a, b = np.nanmean(E[:, :h]), np.nanmean(E[:, h:])
        last = np.nanmean(E[:, -60:])
        print(f"  {name:16s}{a:>12.3f}{b:>13.3f}{b/a:>7.2f}{last:>10.3f}"
              f"{res[(name,'clean')][2]:>6}건")

    # ── 그림 ─────────────────────────────────────────────────────────────
    names = list(policies)
    fig, axes = plt.subplots(2, len(names), figsize=(6.5 * len(names), 8),
                             squeeze=False, sharex=True)
    for j, name in enumerate(names):
        E = pad(res[(name, "clean")][0])
        t = np.arange(E.shape[1]) * env._ctrl_dt
        ax = axes[0][j]
        for row in E:
            ax.plot(t, row, color="tab:blue", alpha=.18, lw=.8)
        ax.plot(t, np.nanmedian(E, axis=0), color="tab:blue", lw=2.5, label="중앙값")
        ax.set_title(f"{name}  |  clean ({args.episodes}에피소드)\n"
                     f"전반 {np.nanmean(E[:, :E.shape[1]//2]):.3f} → "
                     f"후반 {np.nanmean(E[:, E.shape[1]//2:]):.3f} m", fontsize=10)
        ax.set_ylabel("‖진짜 위치오차‖ [m]"); ax.grid(alpha=.3); ax.legend(fontsize=8)
        ax = axes[1][j]
        for aname, _ in ATK:
            if aname == "clean":
                continue
            M = pad(res[(name, aname)][1])
            tm = np.arange(M.shape[1]) * env._ctrl_dt
            ax.plot(tm, np.nanmedian(M, axis=0), lw=1.8, label=aname)
        ax.axhline(box, color="red", ls=":", lw=1.2)
        ax.text(0.3, box * 1.01, f"박스 대각 {box:.3f}", color="red", fontsize=8)
        ax.set_ylabel("‖μ‖ 중앙값 [m]"); ax.set_xlabel("시간 [s]")
        ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("clean 표류 확인(위) / 공격별 ‖μ‖ 도달 속도(아래)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"\n저장 → {args.out}")
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", action="append", required=True)
    p.add_argument("--out", default="eval_results/clean_drift.png")
    p.add_argument("--episodes",    type=int,   default=20)
    p.add_argument("--episode_len", type=float, default=20.0)
    p.add_argument("--seed",        type=int,   default=9)
    p.add_argument("--zeta",        type=float, default=1000.0)
    add_env_sensor_args(p)
    main(p.parse_args())
