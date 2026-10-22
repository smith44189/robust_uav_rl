"""P_FA 설계 지도 — 어느 오탐 예산이 적대자에게 쓸 만한 내부 최적점을 주는가.

■ 무엇을 고르는 문제인가
    탐지 문턱은 τ(실측 1σ 잡음) 와 에피소드 길이에서 산수로 따라오고,
    **우리가 고르는 것은 "임무 한 번에 헛경보 몇 %를 허용할 것인가"(P_FA) 하나다.**
        P_FA → 스텝당 오탐 h0 = 1−(1−P_FA)^(1/N) → 문턱 c = Q⁻¹(h0) → cτ [m/s]
    (envs/jamming_drone_env.py: detect_gate / detect_hazard)

■ 왜 이 지도가 필요한가
    지금 적대자는 크기를 전혀 조절하지 못한다 — 5 seed 전부 요청 ‖μ̇‖ 중앙 1.73,
    1.0 미만이 0%. 원인은 구조적이다:
        J_adv = (α k² − η²)‖μ‖²   ← 두 항이 같은 차수라 계수 부호만 남는다
    탐지는 "들키면 공격이 끊긴다"로 **피해 쪽을 포화시켜** 이 대칭을 깬다.
    빠르게 밀면 초당 피해는 크지만 금방 끊기고, 느리면 오래 가지만 약하다
    → 중간에 봉우리가 생긴다. 그 봉우리가 **어디에 놓이는지**를 P_FA 가 정한다.

■ 판정
    각 P_FA 에 대해 스크립트 드리프트 속도를 훑어 적대자 목적함수
        J_adv = Σc_user − η²Σ‖μ‖²
    를 최대화하는 v* 를 찾고 아래를 본다.
      ① 내부성   v* 가 격자 양 끝이 아님
      ② 공격가치 J(v*) ≥ min_gain × J(무공격)
      ③ 실현성   v* 에서 탐지율이 100% 가 아님 (끊기기 전에 뭔가는 해야 한다)
    통과한 P_FA 중 v* 가 τ 의 0.5~3배 대역에 오는 것을 고른다.

■ 정확성
    탐지를 사후 계산으로 근사하지 않고 **환경에 실제로 켜서** 롤아웃한다.
    탐지 후에는 μ=0 이 되고 에피소드가 계속되므로, 근사식으로는 그 구간의
    비용을 제대로 셀 수 없다.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy, parse_kv
from robust_uav_rl.eval.meta import ckpt_label, print_header


def rollout(env, act_fn, rate, n_episodes, seed):
    """일정 속도 rate 로 한 방향 드리프트. 반환 dict."""
    rng = np.random.RandomState(seed)
    sum_c, sum_m2, mus, lens, crash, det = 0.0, 0.0, [], [], 0, 0
    det_t = []
    for ep in range(n_episodes):
        state, obs, _ = env.reset(seed=seed * 100_000 + ep)
        d = rng.normal(size=3)
        d = (d / (np.linalg.norm(d) + 1e-12) * rate).astype(np.float32)
        mm, n, hit = [], 0, None
        while True:
            # 스크립트 스푸퍼는 μ̇ 를 직접 내므로 velocity 모드에 그대로 넘긴다.
            state, obs, _, term, trunc, info = env.step(act_fn(obs), d)
            m = np.asarray(info["mu"], dtype=np.float64)
            sum_c += env._last_c_user
            sum_m2 += float(m @ m)
            mm.append(float(np.linalg.norm(m)))
            n += 1
            if info["detected"] and hit is None:
                hit = n
            if term or trunc:
                break
        mus.append(np.mean(mm)); lens.append(n); crash += int(term)
        if hit is not None:
            det += 1; det_t.append(hit / env.CTRL_FREQ)
    k = n_episodes
    return dict(c=sum_c / k, m2=sum_m2 / k, mu=float(np.mean(mus)),
                crash=crash / k, ln=float(np.mean(lens)),
                det=det / k, det_t=(float(np.mean(det_t)) if det_t else float("nan")))


def main(args):
    policies = parse_kv(args.policy)
    tau = args.tau
    n_steps = int(args.episode_len * 30)
    print_header("pfa_map — 오탐 예산 P_FA 설계 지도", [
        ("환경", f"목표 ±{args.target_xy_range} m, z {tuple(args.target_z_range)}, "
                 f"실패반경 {args.fail_radius} m, ζ={args.zeta:g}, "
                 f"상자 [{args.mu_max_xy:g},{args.mu_max_xy:g},{args.mu_max_z:g}]"),
        ("탐지", f"τ={tau} m/s (실측 1σ) │ 에피소드 {n_steps} 스텝"),
        ("격자", f"속도 {args.rates} m/s × P_FA {args.pfas}"),
        ("표본", f"{args.episodes}에피소드, seed 블록 {args.seed}, η={args.eta}"),
    ])

    print(f"\n■ P_FA 별 문턱\n")
    print(f"     {'P_FA':>8}{'h0 (스텝당)':>14}{'게이트 c':>10}{'문턱 cτ [m/s]':>15}")
    print("     " + "-" * 48)
    for p in args.pfas:
        if p <= 0:
            print(f"     {'없음':>8}{'—':>14}{'∞':>10}{'—':>15}")
            continue
        c = JammingDroneEnv.detect_gate(p, n_steps)
        h0 = 1 - (1 - p) ** (1.0 / n_steps)
        print(f"     {p:>8.3f}{h0:>14.2e}{c:>10.2f}{c*tau:>15.3f}")

    for name, path in policies.items():
        print(f"\n\n  ══ {name}   {ckpt_label(path)}")
        cells = {}
        for pfa in args.pfas:
            env = JammingDroneEnv(
                target_pos=np.array([0, 0, 1.], dtype=np.float32), gui=False,
                episode_len_sec=args.episode_len, zeta=args.zeta,
                randomize_target=True, adv_action_mode="velocity", eta=args.eta,
                mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                target_xy_range=args.target_xy_range,
                target_z_range=args.target_z_range, fail_radius=args.fail_radius,
                detect_pfa=(None if pfa <= 0 else pfa), detect_tau=tau)
            act = load_policy(path, env)[0]
            for r in [0.0] + list(args.rates):
                cells[(pfa, r)] = rollout(env, act, r, args.episodes, args.seed)
            env.close()

        for pfa in args.pfas:
            base = cells[(pfa, 0.0)]
            lbl = "탐지 없음" if pfa <= 0 else f"P_FA={pfa:.3f}"
            gate = ("—" if pfa <= 0 else
                    f"{JammingDroneEnv.detect_gate(pfa, n_steps)*tau:.3f} m/s")
            print(f"\n     ── {lbl}   문턱 {gate}   "
                  f"[무공격 Σc_user={base['c']:,.0f}]")
            print(f"        {'속도':>7}{'Σc_user':>11}{'J_adv':>11}{'‖μ‖':>7}"
                  f"{'탐지율':>8}{'탐지시각':>10}{'추락':>7}")
            best, bv = None, -1e18
            for r in args.rates:
                d = cells[(pfa, r)]
                J = d["c"] - args.eta ** 2 * d["m2"]
                if J > bv:
                    best, bv = r, J
                dt = "—" if np.isnan(d["det_t"]) else f"{d['det_t']:.2f}초"
                print(f"        {r:>7.3f}{d['c']:>11,.0f}{J:>11,.0f}"
                      f"{d['mu']:>7.2f}{d['det']:>8.0%}{dt:>10}{d['crash']:>7.0%}")
            J0 = base["c"] - args.eta ** 2 * base["m2"]
            db = cells[(pfa, best)]
            ratio = bv / J0 if J0 > 0 else float("inf")
            interior = best not in (min(args.rates), max(args.rates))
            worth = ratio >= args.min_gain
            feasible = db["det"] < 0.99
            ok = interior and worth and feasible
            why = ("합격" if ok else " / ".join(
                ([] if interior else ["격자 끝"])
                + ([] if worth else [f"이득부족({ratio:.2f}배)"])
                + ([] if feasible else ["탐지 100%"])))
            print(f"        → 최적 v*={best:.3f} m/s (τ의 {best/tau:.1f}배)  "
                  f"J비율 {ratio:.2f}  {'✔ ' if ok else '✘ '}{why}")

    print(f"\n\n  판정 — ① v* 가 격자 끝이 아님  ② J비율 ≥ {args.min_gain}"
          f"  ③ 탐지율 < 99%")
    print("  통과한 P_FA 중 v* 가 τ 의 0.5~3배 대역에 오는 것을 고른다.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", action="append", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--episode_len", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--zeta", type=float, default=28000.0)
    p.add_argument("--eta", type=float, default=2.0)
    p.add_argument("--tau", type=float, default=0.105)
    p.add_argument("--rates", type=float, nargs="+",
                   default=[0.02, 0.05, 0.105, 0.2, 0.3, 0.5, 1.0])
    p.add_argument("--pfas", type=float, nargs="+",
                   default=[0.0, 0.10, 0.01, 0.001])
    p.add_argument("--min_gain", type=float, default=1.2)
    p.add_argument("--mu_max_xy", type=float, default=1.0)
    p.add_argument("--mu_max_z", type=float, default=0.3)
    p.add_argument("--target_xy_range", type=float, default=6.0)
    p.add_argument("--target_z_range", type=float, nargs=2, default=[1.0, 3.0])
    p.add_argument("--fail_radius", type=float, default=14.0)
    main(p.parse_args())
