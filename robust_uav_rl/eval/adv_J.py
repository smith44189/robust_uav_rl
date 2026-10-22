"""
학습된 적대자의 목적함수 J를 직접 측정한다 — "적대자가 최적화에 실패했는가"의 판정.

■ 왜 필요한가 (2026-08-19)
    mu_sweep.py는 μ를 5개 크기 × 1방향 × 고정 램프의 "격자"에서만 굴린다.
    그 격자에서 η=2일 때 적대자 최적은 s1 0.361 / s3 0.000으로 나오는데,
    실제 학습된 적대자의 정상상태 ‖μ‖는 1.366 / 0.697이다. 크게 어긋난다.
    해석이 두 갈래로 갈리고, 함의가 정반대다:

      (A) 적대자가 최적화에 실패했다
          → 격자의 max J ≥ 학습된 적대자의 J
          → "H∞가 작동한다"의 근거가 약해진다 (이론적 최적점에 못 감)
          → 처방: 적대자 학습 개선 (교대 갱신, lr, 탐험)

      (B) 격자에 없는 더 좋은 전략을 찾았다
          → 학습된 적대자의 J > 격자의 max J
          → 격자가 worst-case를 과소평가한 것이고, η는 정상 작동
          → 처방: 평가 격자를 넓혀야 한다 (방향 적응·램프 스케줄)

    J는 부등식 하나로 갈린다. 격자의 max J는 "적대자가 낼 수 있는 J의 하한"이므로
    학습된 적대자가 그것을 넘으면 (B), 못 넘으면 (A)다.

■ 측정
    피해자 π와 공동학습된 적대자 ν를 같은 체크포인트에서 꺼내 맞붙이고,
        du = Σ γᵗ c_user      (ζ 포함, η 무관)
        dm = Σ γᵗ ‖μₜ‖²       (η 무관)
        J(η) = du − η²·dm
    을 누적한다. mu_sweep.py와 완전히 같은 회계이므로 직접 비교 가능하다.
    ★탐험 노이즈는 끈다 (결정론적 정책의 성능을 재는 것이므로).

■ 비교 대상 (--grid_max)
    mu_sweep.py 출력에서 읽은 격자 max J를 넘겨주면 판정까지 출력한다.

사용 예:
    python eval/adv_J.py --zeta 1000 --episode_len 20 --episodes 40 --seed 9 \
        --eta 2.0 --eta_sweep 0.5 1.0 1.5 2.0 3.0 4.0 \
        --policy RDDPG_DR_s1=logs/dr_rddpg_s1/checkpoints/selected.pt \
        --policy RDDPG_DR_s3=logs/dr_rddpg_s3/checkpoints/selected.pt
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import (
    load_policy, load_br_attacker, parse_kv)
from robust_uav_rl.eval.meta import ckpt_label, env_desc, print_header
from robust_uav_rl.train_phase2 import (add_env_sensor_args,  # noqa: E402
                                        env_sensor_kwargs)


def measure(env, act_fn, adv_fn, n_episodes, seed, gamma, tail_frac):
    """
    피해자 vs 학습된 적대자 한 판. mu_sweep.py와 같은 회계로 J 성분을 누적한다.
    반환: dict(du, dm, mu_ss, mu_max, crash, ep_cost, ...)
    """
    dus, dms, ep_costs = [], [], []
    mu_ss, biases, crashes, nsurv = [], [], 0, 0
    for ep_i in range(n_episodes):
        state, obs, _ = env.reset(seed=seed * 100_000 + ep_i)
        term = trunc = False
        du = dm = ec = 0.0
        n = 0
        mus, errs = [], []
        while not (term or trunc):
            u  = act_fn(obs)
            # ★적대자는 진짜 상태 x를 본다 (god-view). velocity 모드면 현재 μ도.
            mu = adv_fn(state)
            state, obs, _, term, trunc, info = env.step(u, mu)
            applied = np.asarray(info["mu"], dtype=np.float64)
            du += (gamma ** n) * env._last_c_user
            dm += (gamma ** n) * float(np.dot(applied, applied))
            ec += env._last_c_user
            mus.append(float(np.linalg.norm(applied)))
            errs.append(float(np.linalg.norm(info["pos_error"])))
            n += 1
        dus.append(du); dms.append(dm); ep_costs.append(ec)
        if term:
            crashes += 1
        else:
            nsurv += 1
            k = max(1, int(len(mus) * (1.0 - tail_frac)))
            mu_ss.append(float(np.mean(mus[k:])))
            biases.append(float(np.mean(errs[k:])))
    return {
        "du": float(np.mean(dus)), "dm": float(np.mean(dms)),
        "du_std": float(np.std(dus, ddof=1)) if len(dus) > 1 else 0.0,
        "mu_ss": float(np.mean(mu_ss)) if mu_ss else float("nan"),
        "bias": float(np.mean(biases)) if biases else float("nan"),
        "crash": crashes / n_episodes, "nsurv": nsurv,
        "ep_cost": float(np.mean(ep_costs)),
        "_du": dus, "_dm": dms,
    }


def main(args):
    policies = parse_kv(args.policy)
    grid = parse_kv(args.grid_max) if args.grid_max else {}
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
          # ★환경 센서·상자 인자는 학습과 같은 단일 출처에서 온다.
          #   없으면 52차원 기본 환경이 만들어져 68차원 정책과 맞지 않는다.
          **env_sensor_kwargs(args),
                          episode_len_sec=args.episode_len, zeta=args.zeta,
                          randomize_target=not args.fixed_target,
                          mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                          adv_action_mode="velocity")
    box = float(np.linalg.norm([env._mu_max_xy, env._mu_max_xy, env._mu_max_z]))
    print_header("eval/adv_J.py", [
        ("정책 수", f"{len(policies)}개 — 피해자와 적대자를 같은 파일에서 꺼냄"),
        ("표본", f"{args.episodes} 에피소드 × seed 블록 {args.seed}"),
        ("환경", env_desc(env, eta=args.eta, gamma=args.gamma)),
        ("박스 대각", f"‖μ‖max = {box:.3f} m"),
    ])

    etas = [float(x) for x in args.eta_sweep]
    out = {}
    for name, path in policies.items():
        act_fn, kind = load_policy(path, env)
        adv_fn = load_br_attacker(path, env)      # 같은 체크포인트의 공동학습 적대자
        r = measure(env, act_fn, adv_fn, args.episodes, args.seed,
                    args.gamma, args.tail_frac)
        out[name] = r
        J = r["du"] - (args.eta ** 2) * r["dm"]
        print(f"=== {name} ({kind}) ===")
        print(f"  피해자   {ckpt_label(path)}")
        print(f"  공격자   {ckpt_label(path, '공동학습 쌍 — 같은 체크포인트')}")
        print(f"  정상상태 ‖μ‖ = {r['mu_ss']:.3f} ({r['mu_ss']/box*100:.0f}% of box)   "
              f"bias = {r['bias']:.3f}   추락 {r['crash']*100:.1f}%   "
              f"총비용 {r['ep_cost']:.0f}")
        print(f"  Σγᵗc_user = {r['du']:.0f} ±{r['du_std']:.0f}   "
              f"Σγᵗ‖μ‖² = {r['dm']:.1f}   ★J(η={args.eta:g}) = {J:.0f}")
        if name in grid:
            g = float(grid[name])
            verd = ("(B) 격자에 없는 더 좋은 전략 — η 정상, 격자가 과소평가"
                    if J > g else
                    "(A) 격자의 최선에 미달 — 적대자 최적화 실패 의심")
            print(f"  격자 max J = {g:.0f}  →  학습 {J:.0f} "
                  f"{'>' if J > g else '≤'} 격자 {g:.0f}   ⇒ {verd}")
        if etas:
            print(f"  η별 J: " + "  ".join(
                f"η={e:g}:{r['du'] - e**2*r['dm']:.0f}" for e in etas))
        print()
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", action="append", required=True,
                   help="이름=체크포인트경로 (피해자와 적대자를 같은 파일에서 꺼낸다)")
    p.add_argument("--grid_max", action="append", default=None,
                   help="이름=격자maxJ — mu_sweep 출력의 J* 를 넘기면 판정까지 출력")
    p.add_argument("--episodes",    type=int,   default=40)
    p.add_argument("--episode_len", type=float, default=20.0)
    p.add_argument("--seed",        type=int,   default=9)
    p.add_argument("--gamma",       type=float, default=0.99)
    p.add_argument("--tail_frac",   type=float, default=0.5,
                   help="정상상태 ‖μ‖·bias 판정 구간 (J와 무관 — J는 전체 할인)")
    p.add_argument("--eta",         type=float, default=2.0,
                   help="★학습에 쓴 값(2.0)★. J는 사후 계산이므로 env에는 넘기지 않는다")
    p.add_argument("--eta_sweep",   nargs="*", default=["0.5","1.0","1.5","2.0","3.0","4.0"])
    p.add_argument("--mu_max_xy",   type=float, default=None)
    p.add_argument("--mu_max_z",    type=float, default=None)
    p.add_argument("--zeta",        type=float, default=None)
    p.add_argument("--fixed_target", action="store_true")
    add_env_sensor_args(p)
    main(p.parse_args())
