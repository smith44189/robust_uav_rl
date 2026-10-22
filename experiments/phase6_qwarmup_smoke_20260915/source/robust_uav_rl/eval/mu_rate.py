"""적대자가 실제로 고른 **속도** v* 를 잰다 — η_d 손잡이의 검증용.

■ 왜 별도 스크립트가 필요한가
    학습 로그의 mean_mu_norm 은 velocity 모드에서 ‖μ̇‖ 의 에피소드 평균인데,
    **램프-주차형 공격에서는 v 와 무관하게 상수가 된다**:
        평균 = v·(B/v)/T = B/T = 0.0723   (v=1.0 이든 0.1 이든 동일)
    총 이동거리가 상자 대각 B 로 고정돼 있기 때문이다. 따라서 그 열만 보고
    "속도가 줄었다/늘었다" 를 판정하면 안 된다. (2026-08-28 에 같은 종류의
    착오로 결론 다섯 개가 뒤집힌 전례가 있다 — Phase5 문서 참조.)

■ 그래서 무엇을 재는가
    ① t_contact  첫 상자 접촉 시각. 램프 구간의 길이다.
    ② v_ramp     상자에 닿기 **전** 스텝들의 ‖μ̇‖ 중앙값 = 진짜 v*
    ③ p_wall     상자 경계에 붙어 있는 스텝 비율
    ④ p_max      ‖μ̇‖ ≥ 0.95·pull_rate 인 스텝 비율 (포화 정도)
    ⑤ mean‖μ‖   시간평균 기만 크기 (÷B 로 정규화)
    ⑥ mean‖μ̇‖  참고용 — 위 함정을 눈으로 확인하기 위해 같이 찍는다
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, r"c:\Minsuk\robust_uav_rl")
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import (load_br_attacker,
                                                  load_policy)


def measure(ckpt, args):
    env = JammingDroneEnv(
        target_pos=np.array([0, 0, 1.0], dtype=np.float32), gui=False,
        episode_len_sec=args.episode_len, randomize_target=True,
        adv_action_mode="velocity", eta=args.eta, eta_dot=args.eta_dot,
        zeta=args.zeta, mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
        target_xy_range=args.target_xy_range,
        target_z_range=tuple(args.target_z_range), fail_radius=args.fail_radius)
    act, _ = load_policy(ckpt, env)          # 관측 õ → 사용자 행동 u
    adv = load_br_attacker(ckpt, env)        # 진짜 상태 x → μ̇  (모드 일치 검사 포함)
    box = np.array([args.mu_max_xy, args.mu_max_xy, args.mu_max_z])
    B = float(np.linalg.norm(box))
    dt = env._ctrl_dt

    tc, vr, pw, pm, mmu, mmd, crash = [], [], [], [], [], [], 0
    for ep in range(args.episodes):
        state, obs, _ = env.reset(seed=args.seed * 10_000 + ep)
        mds, mus, wall = [], [], []
        first, k = None, 0
        while True:
            state, obs, _, term, trunc, info = env.step(act(obs), adv(state))
            md = float(np.linalg.norm(info["mu_dot"]))
            mu = np.asarray(info["mu"], dtype=np.float64)
            on_wall = bool(np.any(np.abs(mu) >= box - 1e-4))
            if first is None and on_wall:
                first = (k + 1) * dt
            mds.append(md); mus.append(float(np.linalg.norm(mu)))
            wall.append(on_wall); k += 1
            if term or trunc:
                break
        crash += int(term)
        mds = np.array(mds); mus = np.array(mus); wall = np.array(wall)
        pre = mds[~wall]
        tc.append(first if first is not None else np.nan)
        vr.append(np.median(pre) if len(pre) >= 3 else np.nan)
        pw.append(wall.mean())
        pm.append((mds >= 0.95 * env._pull_rate).mean())
        mmu.append(mus.mean() / B); mmd.append(mds.mean())
    env.close()
    f = lambda a: float(np.nanmean(a))
    return dict(t_contact=f(tc), v_ramp=f(vr), p_wall=f(pw), p_max=f(pm),
                mean_mu=f(mmu), mean_md=f(mmd),
                crash=crash / max(args.episodes, 1),
                n_nocontact=int(np.sum(np.isnan(tc))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", action="append", required=True,
                   help="NAME=경로")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--episode_len", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--eta", type=float, default=2.0)
    p.add_argument("--eta_dot", type=float, default=0.0)
    p.add_argument("--zeta", type=float, default=28000.0)
    p.add_argument("--mu_max_xy", type=float, default=1.0)
    p.add_argument("--mu_max_z", type=float, default=0.3)
    p.add_argument("--target_xy_range", type=float, default=6.0)
    p.add_argument("--target_z_range", type=float, nargs=2, default=[1.0, 3.0])
    p.add_argument("--fail_radius", type=float, default=14.0)
    a = p.parse_args()

    B = float(np.linalg.norm([a.mu_max_xy, a.mu_max_xy, a.mu_max_z]))
    print(f"\n■ 적대자 속도 진단  (상자 대각 B={B:.3f} m, "
          f"에피 {a.episodes}회 × {a.episode_len:g}초)\n")
    print(f"  {'정책':<30}{'v_ramp':>9}{'접촉시각':>10}{'벽비율':>9}"
          f"{'포화율':>9}{'평균‖μ‖/B':>11}{'추락':>8}{'평균‖μ̇‖':>10}")
    print("  " + "-" * 88)
    for spec in a.policy:
        name, _, ck = spec.rpartition("=")   # 이름에 "=" 가 들어갈 수 있다 (η=2 등)
        try:
            r = measure(ck, a)
        except Exception as e:                       # noqa: BLE001
            print(f"  {name:<30} 실패: {type(e).__name__}: {e}")
            continue
        nc = f"  (미접촉 {r['n_nocontact']})" if r["n_nocontact"] else ""
        print(f"  {name:<30}{r['v_ramp']:>9.3f}{r['t_contact']:>9.2f}초"
              f"{r['p_wall']:>9.2f}{r['p_max']:>9.2f}"
              f"{r['mean_mu']:>11.2f}{r['crash']*100:>7.0f}%"
              f"{r['mean_md']:>10.4f}{nc}")
    print("\n  v_ramp = 상자에 닿기 전 ‖μ̇‖ 중앙값 = 적대자가 고른 속도 v*")
    print("  ※ 맨 오른쪽 평균‖μ̇‖ 는 램프-주차형에서 v 와 무관하게 B/T=0.072 로"
          " 수렴한다 — 판정에 쓰지 말 것.")


if __name__ == "__main__":
    main()
