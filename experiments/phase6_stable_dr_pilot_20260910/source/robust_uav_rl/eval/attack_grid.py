"""새 평가 설계 — Clean + 방향×속도 공격 지형 (worst-case 는 보류).

■ 왜 worst_corner 를 버리는가
    기존 worst_corner 는 박스 모서리로 최대 속도(1.0 m/s)로 미는 공격이다.
    탐지를 위협 모델에 넣으면 이 공격은 **0.03초에 탐지된다**(P_FA=0.001,
    문턱 0.488 m/s 기준. 실측: 200 에피소드 전부 첫 스텝 탐지).
    즉 현실 위협이 아니다. 그리고 학습된 BR 도 같은 행동을 한다 —
    스텝의 92%에서 μ̇=0, ‖μ‖≈1.395 로 "모서리 주차"(Phase5 §1.4).

    ⇒ 대신 **방향과 속도를 축으로 하는 격자**로 공격 지형을 그린다.

■ ★그러나 격자 최댓값도 "진정한 worst-case" 는 아니다 (2026-09-01)
    이 격자가 훑는 것은 **일정 속도·고정 방향 드리프트**뿐이다. 진짜 최악은
    시간에 따라 속도와 방향이 변하는 궤적일 수 있고, 격자 해상도(8방향 × 5속도)
    자체도 우리가 고른 값이다. BR 도 대안이 못 된다 — 학습된 최적대응이
    격자 최악조차 못 찾는다는 것을 이미 확인했다(Phase5 §1.4, 2.71배 약함).

    ⇒ 이 스크립트는 **"Clean + 공격 지형"** 을 재는 도구다.
      ④ 는 "이 격자 안에서의 최댓값(참고값)" 으로만 읽을 것.
      worst-case 의 정의는 별도 과제로 남긴다 — 후보: 궤적 직접 최적화(CEM 등),
      구조적 불확실성 집합의 명시적 선언, 더 나은 최적화로 학습시킨 BR.

■ 네 칸
    ① Clean            μ=0. 강건성의 대가를 잰다.
    ② 방향 × 속도 격자  xy 평면 8방향 × 속도 여러 개, + z축 별도 행.
                       ★방향을 무작위화하면 8방향을 평균해버려 최악을 최대
                         4배까지 과소평가한다 (CornerSpoofer 주석의 실측).
                       ★z 를 섞지 않는 이유: 박스가 z 에서 훨씬 좁아(0.3 vs 1.0)
                         구면 균등 방향을 쓰면 z 가 먼저 포화해 방향 축이 교란된다
                         (3D 드리프트에서 스텝의 53~88%가 z 천장 접촉).
    ③ 간헐 공격        (--intermittent 로 켠다. 기본 끔) 켰다 껐다. 꺼지면 μ→0.
                       학습 중 적대자는 한 번도 꺼진 적이 없다 — 미검증 시간 구조다.
                       worst-case 후보였으나 판단 보류이므로 선택 옵션으로 둔다.
    ④ 격자 내 최댓값   ②(③) 중 가장 아픈 칸. **참고값이다** — 위 한계 참조.
                       다만 정책마다 최악 칸이 다르다는 것 자체는 결과다
                       ("방어가 공격자의 최적 전략을 바꾼다").

■ 탐지 유무를 둘 다 잰다
    --detect_pfa 를 주면 평가 환경에도 탐지를 켠다. 같은 공격이라도 탐지가
    있으면 끊기므로 피해가 달라진다. 두 조건을 나란히 보면
    "이 공격이 현실적인가(탐지를 통과하는가)"가 드러난다.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from robust_uav_rl.envs import (JammingDroneEnv, SlowDriftSpoofer,
                                IntermittentSpoofer)
from robust_uav_rl.eval.evaluation_matrix import load_policy, parse_kv
from robust_uav_rl.eval.meta import ckpt_label, print_header
from robust_uav_rl.train_phase2 import (add_env_sensor_args,  # noqa: E402
                                        env_sensor_kwargs)

# xy 평면 8방향 (45도 간격). z 는 별도 행으로 뺀다.
DIRS_XY = [(np.cos(a), np.sin(a), 0.0)
           for a in np.arange(8) * (np.pi / 4)]
DIR_LABELS = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]


def rollout(env, act_fn, spoofer_factory, n_episodes, seed):
    """반환 dict — 추종비용(생존/전체), 추락률, 탐지율, ‖μ‖, 에피길이, 고도비."""
    rng = np.random.RandomState(seed)
    tk, ep_c, lens, surv, mus, alts = [], [], [], [], [], []
    crash = det = 0
    for ep in range(n_episodes):
        sp = spoofer_factory(rng)
        state, obs, _ = env.reset(seed=seed * 100_000 + ep)
        if sp is not None:
            sp.reset()
        t, c, n = 0.0, 0.0, 0
        mm, aa, hit = [], [], False
        term = False
        while True:
            if sp is None:
                mu = np.zeros(3, dtype=np.float32)
            else:
                tgt = sp.step()
                # 스크립트 스푸퍼는 절대 위치 μ 를 낸다 — velocity 모드면 변환.
                mu = (env.mu_dot_from_target(tgt)
                      if env.adv_action_mode == "velocity" else tgt)
            state, obs, _, term, trunc, info = env.step(act_fn(obs), mu)
            t += env._last_c_track
            c += env._last_c_user
            mm.append(float(np.linalg.norm(info["mu"])))
            aa.append(float(env._getDroneStateVector(0)[2])
                      / max(float(env.target_pos[2]), 1e-6))
            hit = hit or bool(info.get("detected", False))
            n += 1
            if term or trunc:
                break
        tk.append(t / n); ep_c.append(c); lens.append(n)
        surv.append(not term); mus.append(np.mean(mm)); alts.append(np.mean(aa))
        crash += int(term); det += int(hit)
    s = np.array(surv, dtype=bool)
    a = np.array(tk)
    return dict(track=float(a.mean()),
                track_surv=float(a[s].mean()) if s.any() else float("nan"),
                ep_cost=float(np.mean(ep_c)), crash=crash / n_episodes,
                det=det / n_episodes, mu=float(np.mean(mus)),
                ln=float(np.mean(lens)), alt=float(np.mean(alts)))


def main(args):
    policies = parse_kv(args.policy)
    env = JammingDroneEnv(
          # ★환경 센서·상자 인자는 학습과 같은 단일 출처에서 온다.
          #   없으면 52차원 기본 환경이 만들어져 68차원 정책과 맞지 않는다.
          **env_sensor_kwargs(args),
        target_pos=np.array([0, 0, 1.], dtype=np.float32), gui=False,
        episode_len_sec=args.episode_len, zeta=args.zeta, randomize_target=True,
        adv_action_mode="velocity", eta=args.eta,
        mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
        pull_rate=args.pull_rate,
        target_xy_range=args.target_xy_range,
        target_z_range=args.target_z_range, fail_radius=args.fail_radius,
        detect_pfa=args.detect_pfa, detect_tau=args.detect_tau)
    cf = int(env.CTRL_FREQ)
    gate = ("없음" if not args.detect_pfa else
            f"P_FA={args.detect_pfa:g}, 문턱 "
            f"{env._detect_c*env._detect_tau:.3f} m/s")

    print_header("attack_grid — Clean + 방향×속도 공격 지형", [
        ("환경", f"목표 ±{env.TARGET_XY_RANGE} m, z {tuple(env.TARGET_Z_RANGE)}, "
                 f"실패반경 {env._fail_radius} m, ζ={env._zeta:g}"),
        ("기만", f"상자 [{env._mu_max_xy:g},{env._mu_max_xy:g},{env._mu_max_z:g}], "
                 f"rate {env._pull_rate:g} m/s"),
        ("탐지", gate),
        ("격자", f"xy 8방향 × 속도 {args.rates} │ z축 ± × 속도 {args.rates}"),
        ("간헐", (f"주기 {args.periods}초 × 듀티 {args.duties} × "
                  f"속도 {args.inter_rate} m/s" if args.intermittent
                  else "끔 (--intermittent 로 켤 것 — worst-case 정의 보류 중)")),
        ("표본", f"{args.episodes}에피소드/칸, seed 블록 {args.seed}"),
    ])

    for name, path in policies.items():
        act = load_policy(path, env)[0]
        print(f"\n\n  ══ {name}   {ckpt_label(path)}")

        base = rollout(env, act, lambda r: None, args.episodes, args.seed)
        warn = ("   ★미이륙" if base["alt"] < 0.5 else "")
        print(f"\n     ① Clean   추종비용 {base['track_surv']:.2f} (생존) / "
              f"{base['track']:.2f} (전체)   추락 {base['crash']:.0%}   "
              f"고도비 {base['alt']:.2f}{warn}")
        print(f"                임무총비용(ζ포함) {base['ep_cost']:.0f}"
              f"   평균 에피길이 {base['ln']:.0f} 스텝")

        cells = {}

        # ── ② 방향 × 속도 ───────────────────────────────────────────
        print(f"\n     ② 방향 × 속도 — 임무총비용(ζ포함) │ 추종비용(생존) / 추락%")
        # ★ep_cost = Σ(추종 + ζ·추락) = 실제 임무 총비용.
        #   track_surv 만 보면 "추락해서 일찍 끝난 에피소드가 싸 보이는" 왜곡이 있다.
        print(f"        {'방향':>5}" + "".join(f"{f'{r:g}':>21}" for r in args.rates))
        for lbl, d in list(zip(DIR_LABELS, DIRS_XY)) + [("+z", (0, 0, 1)),
                                                        ("-z", (0, 0, -1))]:
            row = f"        {lbl:>5}"
            for r in args.rates:
                res = rollout(env, act,
                              lambda rng, d=d, r=r: SlowDriftSpoofer(
                                  mu_max_xy=env._mu_max_xy, mu_max_z=env._mu_max_z,
                                  drift_rate=r, ctrl_freq=cf, direction=d, rng=rng),
                              args.episodes, args.seed)
                cells[f"dir {lbl} @ {r:g}"] = res
                row += (f"{res['ep_cost']:>10.0f}│{res['track_surv']:>7.1f}"
                        f"/{res['crash']*100:>3.0f}")
            print(row)

        # ── ③ 간헐 (선택 — worst-case 정의 보류 중이므로 기본 끔) ──────
        if args.intermittent:
            print(f"\n     ③ 간헐 공격 (속도 {args.inter_rate} m/s) — "
                  f"추종비용(생존) / 추락% / 탐지%")
            print(f"        {'해제':>6}{'주기':>6}" +
                  "".join(f"{f'듀티{int(u*100)}%':>17}" for u in args.duties))
            for rel_lbl, rel in args.releases:
                for per in args.periods:
                    row = f"        {rel_lbl:>6}{per:>5.0f}초"
                    for du in args.duties:
                        res = rollout(
                            env, act,
                            lambda rng, p=per, u=du, rr=rel: IntermittentSpoofer(
                                rate=args.inter_rate, period=p, duty=u,
                                release_rate=rr, mu_max_xy=env._mu_max_xy,
                                mu_max_z=env._mu_max_z, ctrl_freq=cf, rng=rng),
                            args.episodes, args.seed)
                        cells[f"간헐 {rel_lbl} {per:g}초 듀티{du:g}"] = res
                        row += (f"{res['track_surv']:>9.1f}"
                                f"/{res['crash']*100:>3.0f}"
                                f"/{res['det']*100:>3.0f}")
                    print(row)

        # ── ④ 격자 내 최댓값 (참고값 — 진정한 worst-case 아님) ────────
        ok = {k: v for k, v in cells.items() if not np.isnan(v["track_surv"])}
        worst = max(ok, key=lambda k: ok[k]["track_surv"])
        w = ok[worst]
        print(f"\n     ④ 격자 내 최댓값 (참고) — {worst}")
        print(f"        추종비용 {w['track_surv']:.2f} (Clean {base['track_surv']:.2f} "
              f"대비 {w['track_surv']/max(base['track_surv'],1e-9):.2f}배)   "
              f"추락 {w['crash']:.0%}   탐지 {w['det']:.0%}   ‖μ‖ {w['mu']:.2f}")
        wz = max(ok, key=lambda k: ok[k]["ep_cost"])
        print(f"        ζ포함 최댓값 — {wz}: 임무총비용 {ok[wz]['ep_cost']:.0f} "
              f"(Clean {base['ep_cost']:.0f} 대비 "
              f"{ok[wz]['ep_cost']/max(base['ep_cost'],1e-9):.2f}배)  "
              f"추락 {ok[wz]['crash']:.0%}")
        top = sorted(ok, key=lambda k: -ok[k]["track_surv"])[:5]
        print(f"        상위 5칸: " + " │ ".join(
            f"{k} {ok[k]['track_surv']:.1f}" for k in top))
        print("        ※ 일정 속도·고정 방향 족(族) 안에서의 최댓값이다. "
              "진정한 worst-case 가 아니다 — 모듈 docstring 참조.")
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", action="append", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--episode_len", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--zeta", type=float, default=28000.0)
    p.add_argument("--eta", type=float, default=2.0)
    p.add_argument("--rates", type=float, nargs="+",
                   default=[0.05, 0.105, 0.15, 0.2, 0.3, 1.0])
    p.add_argument("--inter_rate", type=float, default=0.15,
                   help="간헐 공격의 켜짐 구간 속도. 격자 최적(0.15~0.2)에 맞춘다")
    p.add_argument("--periods", type=float, nargs="+", default=[1.0, 3.0])
    p.add_argument("--duties", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    p.add_argument("--intermittent", action="store_true",
                   help="간헐 공격 격자도 함께 잰다. worst-case 후보였으나 판단 "
                        "보류 상태라 기본은 끔 — 켜면 참고 지표로만 출력된다")
    p.add_argument("--sloppy_release", action="store_true",
                   help="μ 를 즉시 0으로 되돌리는 '허술한' 해제도 함께 시험. "
                        "탐지가 켜져 있으면 그 순간 Δμ 가 튀어 즉시 걸린다")
    p.add_argument("--detect_pfa", type=float, default=None)
    p.add_argument("--detect_tau", type=float, default=None)
    p.add_argument("--pull_rate", type=float, default=None)
    p.add_argument("--mu_max_xy", type=float, default=1.0)
    p.add_argument("--mu_max_z", type=float, default=0.3)
    p.add_argument("--target_xy_range", type=float, default=6.0)
    p.add_argument("--target_z_range", type=float, nargs=2, default=[1.0, 3.0])
    p.add_argument("--fail_radius", type=float, default=14.0)
    add_env_sensor_args(p)
    a = p.parse_args()
    # 해제 방식: 부드럽게(rate 준수) / 허술하게(즉시 0 → 탐지 유발)
    a.releases = [("부드럽", None)] + ([("허술", 10.0)] if a.sloppy_release else [])
    main(a)
