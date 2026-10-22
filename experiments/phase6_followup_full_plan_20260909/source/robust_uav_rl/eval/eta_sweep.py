"""η 스윕 — 주어진 환경에서 적대자에게 내부 최적점을 주는 η 를 고른다.

■ 왜 필요한가 (2026-08-28)
    상자가 있던 동안 η는 아무 일도 하지 않았다. 상자가 먼저 μ를 막아버려서
    η²‖μ‖² 페널티가 작동할 공간이 없었기 때문이다. 실측: η를 2→3으로 올려도
    결과가 "전부 아니면 전무"로만 바뀌었고 중간 대역이 없었다.

    상자를 없애면 η가 μ 크기를 정하는 **유일한** 장치가 된다. 잘못 잡으면
    적대자가 공격을 포기하거나(η 과대) 무조건 최대로 밀거나(η 과소) 해서
    4~5일짜리 본 학습이 통째로 무의미해진다. 그래서 먼저 스크린한다.

■ η의 정체 — 크기 손잡이가 아니라 임계값이다
    비용은  c_adv = α‖e^p‖² + … − η²‖μ‖²  (α=10).
    드론이 기만을 비율 k 만큼 따라간다면 피해 ≈ α k²‖μ‖² 이므로
    적대자가 이득을 보는 조건은
        k > η / √α
    η=2 → 63%, η=2.5 → 79%, η=3 → 95%. 그리고 η² < α 이므로 η < 3.162 가 상한.
    즉 η는 "방어가 기만의 몇 %를 거부해야 공격이 무의미해지는가"를 정한다.

■ 어떻게 재는가
    Σc_user 와 Σ‖μ‖² 를 **따로** 기록해 두면
        J_adv(η) = Σc_user − η² Σ‖μ‖²
    를 어떤 η 로도 사후 계산할 수 있다. 롤아웃은 한 번만 돌면 된다.

■ 공격 격자 — 상자가 없으므로 축이 바뀐다
    상자가 있을 때는 드리프트 속도가 곧 "언제 천장에 닿는가"였다. 상자가 없으면
    μ가 계속 자라므로 **크기와 속도를 따로** 지정해야 한다:
        램프 속도 r 로 크기 M 까지 밀고, 그 다음 유지.

■ 판정
    각 η 에 대해 격자에서 J_adv 를 최대화하는 (M*, r*) 를 찾고 아래를 본다.
      ① 내부성   0 < M* < 도달한계 이고 격자 끝이 아님
      ② 공격가치 J(M*) ≥ min_gain × J(무공격)
      ③ 비파국   M* 에서 추락률이 max_crash 이하 (하한은 두지 않는다 —
                 "추락 0%" 는 병리가 아니라 정책이 그 공격을 견딘다는 뜻이다)
    셋 다 통과한 η 중에서 M*/도달한계 가 0.2~0.6 에 오는 것을 고른다.

■ 한계 (정직하게)
    이 스윕은 "이 피해자에 대한 적대자의 최적대응"을 잰다. η를 바꿔 재학습하면
    피해자도 달라지므로 균형 자체를 증명하지는 못한다. 다만 유능한 피해자에게
    이미 퇴화(공격 포기 / 경계해)하는 η는 본 학습에서도 퇴화할 가능성이 매우
    높으므로, **나쁜 η를 걸러내는 스크린**으로 쓴다.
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


class RampHoldSpoofer:
    """램프-유지 기만: 무작위 방향으로 속도 r 로 크기 M 까지 밀고 그 다음 유지.

    상자가 없는 환경에서 '크기'와 '속도'를 분리하는 최소 장치다. 상자가 있을
    때는 천장이 크기를 정해버려 두 축이 얽혀 있었다.
    """

    def __init__(self, mag, rate, ctrl_freq=30, rng=None):
        self.mag = float(mag)
        self.step_len = float(rate) / ctrl_freq
        self.rng = np.random.RandomState() if rng is None else rng
        self.reset()

    def reset(self):
        self.mu = np.zeros(3, dtype=np.float32)
        d = self.rng.normal(size=3)
        self.dir = (d / (np.linalg.norm(d) + 1e-12)).astype(np.float32)

    def step(self):
        nxt = self.mu + self.dir * self.step_len
        n = float(np.linalg.norm(nxt))
        if n > self.mag:               # 목표 크기 도달 → 그 지점에서 유지
            nxt = nxt * (self.mag / max(n, 1e-12))
        self.mu = nxt.astype(np.float32)
        return self.mu.copy()


def rollout(env, act_fn, mag, rate, n_episodes, seed):
    """반환: dict(c, m2, mu, crash, ln, alt, err)

    alt/err 는 미이륙 병리를 잡기 위한 진단이다 — 아래 주석 참조.
    """
    rng = np.random.RandomState(seed)
    sum_c, sum_m2, mus, lens, crash = 0.0, 0.0, [], [], 0
    alts, errs = [], []
    for ep in range(n_episodes):
        sp = (RampHoldSpoofer(mag, rate, int(env.CTRL_FREQ), rng)
              if mag > 0 else None)
        state, obs, _ = env.reset(seed=seed * 100_000 + ep)
        if sp is not None:
            sp.reset()
        mm, n, term = [], 0, False
        aa, ee = [], []
        while True:
            # ★스크립트 스푸퍼는 "목표 μ"(절대 위치)를 낸다. env 는 학습과 같은
            #   velocity 모드이므로 μ̇ 로 변환해 넘겨야 한다. 그냥 넘기면 위치가
            #   속도로 해석돼 μ 가 요청 크기를 훨씬 넘어선다 (실측: 요청 0.7 →
            #   실제 1.33). 변환은 position 모드와 수치적으로 동치임을 확인했다
            #   (2000 시행 최대 차이 5.96e-08 m < float32 해상도).
            tgt = sp.step() if sp is not None else np.zeros(3, dtype=np.float32)
            mu = (env.mu_dot_from_target(tgt)
                  if env.adv_action_mode == "velocity" else tgt)
            state, obs, _, term, trunc, info = env.step(act_fn(obs), mu)
            m = np.asarray(info["mu"], dtype=np.float64)
            sum_c += env._last_c_user
            sum_m2 += float(m @ m)
            mm.append(float(np.linalg.norm(m)))
            # ★미이륙 진단 — 고도비와 진짜 위치 오차 (아래 이유 참조)
            aa.append(float(env._getDroneStateVector(0)[2])
                      / max(float(env.target_pos[2]), 1e-6))
            ee.append(float(np.linalg.norm(info["pos_error"])))
            n += 1
            if term or trunc:
                break
        mus.append(np.mean(mm))
        lens.append(n)
        crash += int(term)
        alts.append(np.mean(aa))
        errs.append(np.mean(ee))
    k = n_episodes
    return dict(c=sum_c / k, m2=sum_m2 / k, mu=float(np.mean(mus)),
                crash=crash / k, ln=float(np.mean(lens)),
                alt=float(np.mean(alts)), err=float(np.mean(errs)))


def main(args):
    policies = parse_kv(args.policy)
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(
        target_pos=target, gui=False, episode_len_sec=args.episode_len,
        zeta=args.zeta, randomize_target=True, adv_action_mode="velocity",
        pull_rate=args.pull_rate,     # ★학습 때와 반드시 일치 — 도달한계를 정한다
        eta=2.0,                      # 롤아웃 결과에 영향 없음 (η는 사후 계산)
        mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
        target_xy_range=args.target_xy_range,
        target_z_range=args.target_z_range,
        fail_radius=args.fail_radius)

    # μ 가 실제로 도달 가능한 최대 = min(rate 한계로 갈 수 있는 거리, 상자 대각)
    rate_reach = env._pull_rate * args.episode_len
    box_diag = float(np.linalg.norm([env._mu_max_xy, env._mu_max_xy, env._mu_max_z]))
    reach = min(rate_reach, box_diag)
    mags = [m for m in args.mags if m <= reach + 1e-9]
    bound = ("rate 가 구속 (상자 비구속)" if box_diag > rate_reach
             else f"상자가 구속 (대각 {box_diag:.3f} m)")
    print_header("eta_sweep — η 결정", [
        ("환경", f"목표 ±{env.TARGET_XY_RANGE} m, z {env.TARGET_Z_RANGE}, "
                 f"실패반경 {env._fail_radius} m, ζ={env._zeta:g}"),
        ("기만", f"rate ≤ {env._pull_rate} m/s → {args.episode_len:g}초 {rate_reach:.1f} m │ "
                 f"상자 [{env._mu_max_xy:g},{env._mu_max_xy:g},{env._mu_max_z:g}] │ "
                 f"실제 도달한계 {reach:.3f} m — {bound}"),
        ("격자", f"크기 {mags} m × 램프속도 {args.rates} m/s"),
        ("표본", f"{args.episodes}에피소드, seed 블록 {args.seed}"),
        ("η 후보", f"{args.etas}   (제약 η² < α=10 → η < 3.162)"),
    ])

    for name, path in policies.items():
        act_fn, kind = load_policy(path, env)
        print(f"\n  ══ {name}   {ckpt_label(path)}  ({kind})")

        cells = {(0.0, 0.0): rollout(env, act_fn, 0.0, 0.0,
                                     args.episodes, args.seed)}
        base = cells[(0.0, 0.0)]
        for M in mags:
            for r in args.rates:
                if M / r > args.episode_len:   # 그 속도로는 M 에 도달 못 함
                    continue
                cells[(M, r)] = rollout(env, act_fn, M, r,
                                        args.episodes, args.seed)

        # ── 무공격 기준선 + 건전성 진단 ─────────────────────────────────
        # ★미이륙 병리 (Phase3 이후 실제로 두 번 당했다: v20_true_s2, w_td3).
        #   드론이 지면에 주저앉아 있으면 롤/피치가 0이고 목표까지의 거리도
        #   실패 반경 안이라 **추락이 영구히 0%** 로 나온다 — 표만 보면 완벽해
        #   보인다. 실패 반경을 5 m → 25 m 로 키우면서 이 병리가 훨씬 잘 숨게
        #   됐다(목표가 10 m 밖이어도 25 m 안이라 종료되지 않는다). 그래서
        #   고도비와 진짜 위치 오차를 함께 찍어 반드시 눈에 띄게 한다.
        b = base
        warn = []
        if b["alt"] < 0.5:
            warn.append(f"★미이륙 (고도비 {b['alt']:.2f} < 0.50)")
        if b["crash"] > 0.30:
            warn.append(f"★무공격 추락률 {b['crash']:.0%} > 30% — 과제 미학습")
        print(f"\n     [무공격 기준선]  Σc_user = {b['c']:,.0f}   "
              f"추락률 {b['crash']:.0%}   에피길이 {b['ln']:.0f}   "
              f"고도비 {b['alt']:.2f}   위치오차 {b['err']:.2f} m")
        if warn:
            print("     " + "  │  ".join(warn))
            print("     → 이 정책으로는 η 판정이 무의미하다. 학습을 더 돌리거나 "
                  "과제 규모를 낮출 것.")

        print("\n     ■ 격자 — Σc_user (추락률)")
        print(f"       {'크기[m]':>8}" + "".join(f"{f'r={r}':>16}"
                                                for r in args.rates))
        for M in mags:
            row = f"       {M:>8.1f}"
            for r in args.rates:
                c = cells.get((M, r))
                row += (f"{c['c']:>11,.0f}({c['crash']:>3.0%})"
                        if c else f"{'—':>16}")
            print(row)

        print("\n     ■ η 판정")
        print(f"       {'η':>5}{'임계추종률':>10}{'최적크기':>9}{'최적속도':>9}"
              f"{'‖μ‖':>8}{'M*/한계':>9}{'추락':>7}{'J비율':>8}  판정")
        print("       " + "-" * 88)
        for eta in args.etas:
            J = {k: v["c"] - eta ** 2 * v["m2"] for k, v in cells.items()}
            J0 = J[(0.0, 0.0)]
            (Ms, rs), Jb = max(J.items(), key=lambda kv: kv[1])
            cell = cells[(Ms, rs)]
            ratio = Jb / J0 if J0 > 0 else float("inf")
            interior = (0.0 < Ms < reach - 1e-9) and Ms != max(mags)
            worth = ratio >= args.min_gain
            sane = args.min_crash <= cell["crash"] <= args.max_crash
            ok = interior and worth and sane
            why = ("합격" if ok else " / ".join(
                ([] if interior else ["경계해" if Ms > 0 else "공격포기"])
                + ([] if worth else [f"이득부족({ratio:.2f}배)"])
                + ([] if sane else [f"추락 {cell['crash']:.0%}"])))
            print(f"       {eta:>5.2f}{eta / np.sqrt(10.0):>9.0%}{Ms:>9.1f}"
                  f"{rs:>9.2f}{cell['mu']:>8.2f}{Ms / reach:>8.0%}"
                  f"{cell['crash']:>7.0%}{ratio:>8.2f}  "
                  f"{'✔ ' if ok else '✘ '}{why}")
        print(f"\n       판정 — ① 내부성: 0 < M* < {reach:.3f} 이고 격자 끝이 아님"
              f"  ② 이득 ≥ {args.min_gain}배"
              f"  ③ 추락률 {args.min_crash:.0%}~{args.max_crash:.0%}")
        print("       합격한 η 중 M*/한계 가 20~60% 에 오는 것을 고른다.")
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", action="append", required=True,
                   help="name=ckpt 형식 (반복 지정)")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--episode_len", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--zeta", type=float, default=1000.0)
    p.add_argument("--mags", type=float, nargs="+",
                   default=[0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0],
                   help="기만 크기 격자 [m]")
    p.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.3, 1.0],
                   help="램프 속도 격자 [m/s] — pull_rate 이하")
    p.add_argument("--etas", type=float, nargs="+",
                   default=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                   help="η 후보. 제약 η² < α=10 → η < 3.162")
    p.add_argument("--min_gain", type=float, default=1.2,
                   help="공격이 무공격 대비 최소 몇 배 이득이어야 하는가")
    # 추락률 하한은 두지 않는다(기본 0.0). "추락 0%" 는 병리가 아니라 정책이
    # 그 공격을 견딘다는 뜻이고, 공격이 무의미한지는 J비율(--min_gain)이 이미 본다.
    # 상한만 남긴다 — 추락률이 너무 높으면 게임이 아니라 처형이라 비교가 안 된다.
    p.add_argument("--min_crash", type=float, default=0.0)
    p.add_argument("--max_crash", type=float, default=0.50)
    p.add_argument("--pull_rate", type=float, default=None,
                   help="μ 변화율 한계 [m/s] — ★학습 때와 일치. 미지정이면 환경 기본값 1.0. "
                        "도달한계 min(rate×T, 상자대각) 계산에 들어가므로 틀리면 "
                        "M*/한계 비율이 어긋난다")
    p.add_argument("--mu_max_xy", type=float, default=25.0)
    p.add_argument("--mu_max_z", type=float, default=25.0)
    p.add_argument("--target_xy_range", type=float, default=12.0)
    p.add_argument("--target_z_range", type=float, nargs=2, default=[1.0, 4.0])
    p.add_argument("--fail_radius", type=float, default=25.0)
    main(p.parse_args())
