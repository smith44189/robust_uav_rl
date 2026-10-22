"""
학습된 적대자가 "어느 방향으로" 미는지 측정한다 — 방향 집중도.

■ 왜 필요한가
    Phase 3.5 §6에서 학습된 적대자가 에피소드마다 거의 한 방향만 파고드는 것이
    관측됐다(실측 30에피소드 중 29회 같은 모서리). 나머지 7방향이 무방비로 남고,
    그래서 worst_corner 평가에서 적대자 단독 RDDPG가 baseline보다 나빴다
    (24.97 vs 22.47). 모서리 DR은 이 편식을 손으로 교정한 것이다.

    그런데 편식의 원인이 무엇인지는 확정되지 않았다. 후보가 둘이다:

      (A) H∞ 페널티  — η가 적대자를 박스 내부해로 물러나게 만들고, 그 내부해가
                       방향 특정적이다 (Phase4_사양 §5.3).
      (B) 결정론적 정책 — 제로섬 게임은 일반적으로 순수전략 균형이 없는데
                       DDPG/TD3 계열 적대자는 혼합전략을 표현할 수 없어 한 점으로
                       붕괴한다. 이 경우 처방은 확률적 적대자로의 재정식화다.

    η=0(RARL)과 η=2(RDDPG)의 방향 집중도를 나란히 재면 둘이 갈린다.
    이 스크립트가 그 측정을 한다.

■ 무엇을 재는가
    에피소드마다 정상상태 μ(뒤쪽 tail_frac 구간 평균)를 구하고, 축별 부호로
    8개 박스 모서리 중 하나에 배정한다. 그 히스토그램의 집중도를 본다.

      집중도  = 최빈 모서리 비율.  1.0 = 완전 붕괴, 0.125 = 완전 균등
      정규엔트로피 H/log(8).       0 = 완전 붕괴, 1.0 = 완전 균등

    ‖μ‖도 함께 낸다 — 방향이 고르더라도 크기가 0이면 공격을 안 하는 것이므로
    두 지표를 같이 읽어야 한다.

■ 사용
    python eval/mu_direction.py --episode_len 20 --zeta 1000 --episodes 30 --seed 7 \
      --policy RARL_s1=logs/rarl_s1/checkpoints/selected.pt \
      --policy RDDPG_s1=logs/f_rddpg_s1/checkpoints/selected.pt
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.algos.rddpg_asym import RDDPGAsym
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy, load_br_attacker, parse_kv
from robust_uav_rl.eval.meta import ckpt_label, env_desc, print_header
from robust_uav_rl.train_phase2 import (add_env_sensor_args,  # noqa: E402
                                        env_sensor_kwargs)

# 모서리 이름 — 부호 조합 8개. 인덱스는 (sx>0)<<2 | (sy>0)<<1 | (sz>0).
CORNERS = [f"({'+' if i & 4 else '-'}{'+' if i & 2 else '-'}{'+' if i & 1 else '-'})"
           for i in range(8)]


def corner_index(mu, box):
    """정상상태 μ를 8개 모서리 중 하나에 배정. 축별 한계로 정규화한 뒤 부호를 본다."""
    v = np.asarray(mu, dtype=np.float64) / np.maximum(box, 1e-9)
    return (int(v[0] > 0) << 2) | (int(v[1] > 0) << 1) | int(v[2] > 0)


def measure(env, act_fn, adv_fn, n_episodes, seed, tail_frac):
    """한 정책에 대해 에피소드별 정상상태 μ와 모서리를 수집."""
    box = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z], dtype=np.float64)
    hist = np.zeros(8, dtype=int)
    mags, sat, lens, crashes = [], [], [], 0

    for ep in range(n_episodes):
        state, obs, _ = env.reset(seed=seed * 100_000 + ep)
        mus = []
        while True:
            u = act_fn(obs)
            a = adv_fn(state)
            state, obs, _, term, trunc, info = env.step(u, a)
            mus.append(info["mu"].copy())
            if term or trunc:
                crashes += int(term)
                break
        mus = np.asarray(mus, dtype=np.float64)
        lens.append(len(mus))
        # 정상상태 = 뒤쪽 tail_frac 구간. 램프가 끝난 뒤의 자리를 본다.
        tail = mus[int(len(mus) * (1.0 - tail_frac)):]
        if len(tail) == 0:
            continue
        mu_ss = tail.mean(axis=0)
        hist[corner_index(mu_ss, box)] += 1
        mags.append(np.linalg.norm(mu_ss))
        # 포화 = 정상상태 ‖μ‖가 박스 대각의 83% 이상 (mu_profile.py 와 같은 기준)
        sat.append(float(np.linalg.norm(mu_ss) >= 0.83 * np.linalg.norm(box)))

    n = hist.sum()
    p = hist / max(n, 1)
    nz = p[p > 0]
    ent = float(-(nz * np.log(nz)).sum() / np.log(8)) if n else 0.0
    return dict(hist=hist, conc=float(p.max()) if n else 0.0, ent=ent,
                mu_mean=float(np.mean(mags)) if mags else 0.0,
                sat=float(np.mean(sat)) if sat else 0.0,
                ep_len=float(np.mean(lens)) if lens else 0.0,
                crash=crashes / max(n_episodes, 1), n=int(n))


def main(args):
    policies = parse_kv(args.policy)
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
          # ★환경 센서·상자 인자는 학습과 같은 단일 출처에서 온다.
          #   없으면 52차원 기본 환경이 만들어져 68차원 정책과 맞지 않는다.
          **env_sensor_kwargs(args),
                          episode_len_sec=args.episode_len, zeta=args.zeta,
                          randomize_target=not args.fixed_target,
                          mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                          target_xy_range=args.target_xy_range,
                          target_z_range=args.target_z_range,
                          fail_radius=args.fail_radius,
                          detect_pfa=args.detect_pfa,
                          detect_tau=args.detect_tau)
    box = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z])

    print_header("mu_direction — 적대자 방향 집중도", [
        ("환경", env_desc(env)),
        ("표본", f"{args.episodes}에피소드 × {len(policies)}정책, seed 블록 {args.seed}, "
                 f"정상상태 = 뒤쪽 {args.tail_frac:.0%}"),
        ("최대 ‖μ‖", f"{np.linalg.norm(box):.3f} (박스 대각)"),
    ])

    rows = {}
    for name, path in policies.items():
        act_fn, kind = load_policy(path, env)
        # ★env 를 체크포인트의 적대자 행동 모드에 맞춘다 (2026-08-28 수정).
        #   전에는 JammingDroneEnv 기본값 "position" 으로 두고 velocity 로 학습된
        #   적대자를 굴렸다. position 모드는 행동을 "목표 위치"로 읽어 매 스텝 정확히
        #   최대 이동을 하므로 μ̇ ≡ 1.000 이 되고 박스 clip 도 안 걸린다 —
        #   그때 나온 방향 집중도·‖μ‖ 는 전부 무효다. adv_action_mode 는 step()
        #   시점에 읽히므로 여기서 바꿔도 안전하다.
        env.adv_action_mode = RDDPGAsym.ckpt_adv_action_mode(
            torch.load(path, map_location="cpu"))
        try:
            adv_fn = load_br_attacker(path, env)   # 같은 체크포인트의 적대자
        except KeyError:
            # TD3 계열은 적대자 신경망이 없다 (μ=0 또는 스크립트 기만으로 학습).
            # 잴 방향 자체가 없으므로 건너뛴다 — 오류가 아니다.
            print(f"  {name:<14} 건너뜀 — 적대자 신경망 없음 (TD3 계열)")
            continue
        rows[name] = measure(env, act_fn, adv_fn, args.episodes, args.seed, args.tail_frac)
        print(f"  {name:<14} {ckpt_label(path)}  ({kind})")

    print(f"\n■ 모서리 분포 (에피소드 수)\n")
    print("  " + f"{'정책':<14}" + "".join(f"{c:>7}" for c in CORNERS)
          + f"{'집중도':>9}{'엔트로피':>10}")
    print("  " + "-" * (14 + 7 * 8 + 19))
    for name, r in rows.items():
        print(f"  {name:<14}" + "".join(f"{v:>7d}" for v in r["hist"])
              + f"{r['conc']:>9.2f}{r['ent']:>10.2f}")

    print(f"\n■ 함께 볼 것 — 방향이 고르더라도 크기가 0이면 공격을 안 하는 것이다\n")
    print("  " + f"{'정책':<14}{'‖μ‖정상상태':>13}{'포화율':>9}{'에피길이':>10}{'추락률':>9}")
    print("  " + "-" * 55)
    for name, r in rows.items():
        print(f"  {name:<14}{r['mu_mean']:>13.3f}{r['sat']:>9.1%}"
              f"{r['ep_len']:>10.0f}{r['crash']:>9.1%}")

    print("\n판정: 집중도 ≈ 1.0 이면 한 방향 붕괴(결정론적 정책의 한계), "
          "\n      0.125 에 가까우면 방향을 고루 훑는다. 엔트로피는 그 반대 방향 지표다.")
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", action="append", required=True,
                   help="이름=체크포인트경로. 여러 번 지정 가능")
    p.add_argument("--episodes",    type=int,   default=30)
    p.add_argument("--episode_len", type=float, default=20.0)
    p.add_argument("--seed",        type=int,   default=7,
                   help="seed 블록. 보고용(9)과 분리할 것")
    p.add_argument("--tail_frac",   type=float, default=0.5,
                   help="정상상태로 볼 에피소드 뒤쪽 비율")
    p.add_argument("--zeta",        type=float, default=None)
    p.add_argument("--mu_max_xy",   type=float, default=None)
    p.add_argument("--mu_max_z",    type=float, default=None)
    # ── 과제 규모 (2026-08-28) — ★학습 때와 반드시 일치 ────────────────
    #   미지정이면 환경 기본값(목표 ±1.5 m, 실패 반경 5 m). 먼 목표로 학습한
    #   모델을 기본값으로 평가하면 목표가 실패 반경 밖이라 즉시 실패한다.
    p.add_argument("--target_xy_range", type=float, default=None,
                   help="목표 |x|,|y| 상한 [m] — ★학습 때와 일치")
    p.add_argument("--target_z_range", type=float, nargs=2, default=None,
                   metavar=("LO", "HI"), help="목표 z 범위 [m] — ★학습 때와 일치")
    p.add_argument("--fail_radius", type=float, default=None,
                   help="실패 판정 반경 [m] — ★학습 때와 일치")
    # ── 스푸핑 탐지 (2026-09-01) — ★학습 때와 반드시 일치 ──────────────
    p.add_argument("--detect_pfa", type=float, default=None,
                   help="임무당 오탐률 — ★학습 때와 일치. None/0 이면 탐지 없음")
    p.add_argument("--detect_tau", type=float, default=None,
                   help="μ̇ 추정의 1σ 잡음 [m/s]. None이면 실측값 0.105")

    p.add_argument("--fixed_target", action="store_true")
    add_env_sensor_args(p)
    main(p.parse_args())
