# -*- coding: utf-8 -*-
"""상자 제거(방안 B) 학습 결과 분석 — Phase 7 고유 질문에 답한다.

■ 왜 별도 도구인가
    `eval/evaluation_matrix.py` 는 성능 매트릭스(추종비용·bias·추락률)를 낸다.
    이 도구는 그것이 다루지 않는 **상자 제거·추정기 고유의 질문** 넷을 답한다:

      Q1  학습된 적대자가 스스로 μ 를 제한하는가
          상자를 없앴으므로 μ 는 rate 한계(pull_rate × episode_len = 20 m) 까지
          갈 수 있다.  대본 공격 기준으로는 적대자 최적이 ‖μ‖≈0.50 m 였다
          (Phase7 §12.8).  학습된 적대자도 그 근방으로 수렴하는가?
          → ‖μ‖ 가 20 m 근처면 rate 한계가 새 상자가 된 것이고,
            1 m 안쪽이면 비용 함수가 스스로 제한하는 것이다.

      Q2  거부율 k 가 분기점 아래인가
          k = ‖μ − μ̂‖ / ‖μ‖,  분기점 k* = η/√α = 2/√10 = 0.6325.
          드론이 기만의 k 배만 따라간다고 하면 적대자 보수 ∝ (α k² − η²)‖μ‖² 이므로
            k < k*  → ‖μ‖ 를 키우면 적대자가 손해  → 자기 제한
            k > k*  → 키우면 이득                  → 경계까지 밀어붙인다
          Q1 의 결과를 설명하는 기제다.

      Q3  요 각속도 벌점이 자전을 억제했는가
          ε_ω = 0.051.  Phase3.5 §8 이 미해결로 남긴 항목이고, 실험 D 에서
          |ω_z| 35.9 → 2.0 rad/s (94% 억제)를 확인했다.  센서 모델과의 양립에
          필요하다 (ω=44 rad/s 에서 IMU 1 cm 오프셋의 원심 비력이 19.4 m/s²
          = σ_b(0.002) 의 9,700배).

      Q4  ★적대자가 고른 지점에서 추정기가 의미가 있는가★
          Phase7 §12.8 이 남긴 핵심 한계.  추정기는 큰 느린 공격에서 크게
          이기는데(‖μ‖≈4 m 에서 J 18,546 → 5,447) 적대자가 그런 공격을 안 쓴다.
          ★주의: 이 도구는 "추정기를 끄면 어떻게 되는가"(강건성)만 잴 수 있다.
            "추정기를 넣은 것이 이득이었나"(설계)는 **추정기 없이 학습한 팔**이
            있어야 답할 수 있다.  없으면 그렇게 보고한다.

■ 사용
    python tools/analyze_boxfree.py --arms dru rddpg td3 --seeds 1 2 3 4 5
    python tools/analyze_boxfree.py --prefix boxfree --episodes 12 --out out.csv
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)
_ROOT = os.path.dirname(_PKG)
sys.path.insert(0, _ROOT)

from robust_uav_rl.envs import (JammingDroneEnv, SlowDriftSpoofer,     # noqa: E402
                                IntermittentSpoofer)
from robust_uav_rl.eval.evaluation_matrix import (load_policy,          # noqa: E402
                                                  load_br_attacker)

ALPHA, ETA = 10.0, 2.0
KSTAR = ETA / np.sqrt(ALPHA)          # 0.6325

# 학습과 같은 과제·환경 (run_boxfree.sh 와 일치해야 한다)
TASK = dict(mu_max_xy=1.0, mu_max_z=0.3, zeta=28000.0, target_xy_range=6.0,
            target_z_range=(1.0, 3.0), fail_radius=14.0,
            adv_action_mode="velocity", eta=2.0, eps_yaw_rate=0.051)
SENSOR = dict(sensor_noise_p=1.0, sensor_noise_v=0.05, imu_noise=0.02,
              imu_bias_sd=0.002, baro_noise=0.2, spoof_velocity="random",
              estimator="rhofree", kf_q_mudot=1e-4, q_nu_ddot=1e-4,
              estimator_box=False)
OMEGA_Z = 12          # 상태 벡터에서 ω_z 위치 ([ep 0:3, ev 3:6, q 6:10, ω 10:13])


def make_env(estimator=None):
    kw = dict(SENSOR)
    if estimator is not None:
        kw["estimator"] = estimator
    return JammingDroneEnv(target_pos=np.array([0, 0, 1.0], dtype=np.float32),
                           gui=False, episode_len_sec=20.0,
                           randomize_target=True, mu_clip=False, **TASK, **kw)


def newest_ckpt(run_dir):
    """selected.pt 가 있으면 그것, 없으면 *final*.pt, 없으면 최대 스텝."""
    for pat in ("selected.pt", "*final*.pt"):
        hit = sorted(glob.glob(os.path.join(run_dir, "checkpoints", pat)))
        if hit:
            return hit[0]
    cands = glob.glob(os.path.join(run_dir, "checkpoints", "*s[0-9]*00k.pt"))
    if not cands:
        return None
    return max(cands, key=lambda p: int(os.path.basename(p)
                                        .split("_s")[-1].replace("00k.pt", "")))


SCRIPTED = {
    "ramp_1.0": lambda e, r: SlowDriftSpoofer(mu_max_xy=1e9, mu_max_z=1e9,
                                              drift_rate=1.0,
                                              ctrl_freq=int(e.CTRL_FREQ), rng=r),
    "ramp_0.1": lambda e, r: SlowDriftSpoofer(mu_max_xy=1e9, mu_max_z=1e9,
                                              drift_rate=0.1,
                                              ctrl_freq=int(e.CTRL_FREQ), rng=r),
    "bang_P8": lambda e, r: IntermittentSpoofer(mu_max_xy=1e9, mu_max_z=1e9,
                                                rate=0.15, period=8.0, duty=0.5,
                                                ctrl_freq=int(e.CTRL_FREQ), rng=r),
    "bang_P2": lambda e, r: IntermittentSpoofer(mu_max_xy=1e9, mu_max_z=1e9,
                                                rate=0.15, period=2.0, duty=0.5,
                                                ctrl_freq=int(e.CTRL_FREQ), rng=r),
}


def rollout(env, act, adv, n_ep, seed0, tail_frac=0.5):
    """한 (정책, 공격) 조합.  꼬리 구간(기본 후반 절반)에서 지표를 모은다.

    adv: None → 무공격 / 호출가능 → x 를 받아 μ̇(velocity 모드) 를 낸다
    """
    K = env.STATE_DIM
    out = dict(cost=[], track=[], crash=[], mu=[], k=[], wz=[], steps=[])
    for ep in range(n_ep):
        state, obs, _ = env.reset(seed=seed0 + ep)
        n_tail0 = int(env._max_steps * tail_frac) if hasattr(env, "_max_steps") else 300
        c_tot, tk, k = 0.0, 0.0, 0
        mus, ks, wzs = [], [], []
        term = False
        while True:
            md = (adv(state) if adv is not None
                  else np.zeros(3, dtype=np.float32))
            state, obs, cost, term, trunc, info = env.step(act(obs), md)
            c_tot += float(cost); tk += env._last_c_track
            cur = np.asarray(state[-K:], dtype=np.float64)
            wzs.append(abs(float(cur[OMEGA_Z])))
            if k >= n_tail0:
                mu = np.asarray(info["mu"], dtype=np.float64)
                nm = float(np.linalg.norm(mu))
                mus.append(nm)
                if nm > 0.05:      # 아주 작은 μ 에서 k 는 정의상 폭발한다
                    ks.append(float(np.linalg.norm(
                        mu - np.asarray(env._mu_hat, dtype=np.float64))) / nm)
            k += 1
            if term or trunc:
                break
        out["cost"].append(c_tot); out["track"].append(tk / max(k, 1))
        out["crash"].append(float(term)); out["steps"].append(k)
        out["mu"].append(float(np.mean(mus)) if mus else float("nan"))
        out["k"].append(float(np.mean(ks)) if ks else float("nan"))
        out["wz"].append(float(np.mean(wzs)) if wzs else float("nan"))
    return {a: np.array(v, dtype=np.float64) for a, v in out.items()}


def sem(a):
    a = a[np.isfinite(a)]
    return float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="boxfree")
    p.add_argument("--arms", nargs="+", default=["dru", "rddpg", "td3"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed0", type=int, default=8800)
    p.add_argument("--logdir", default=os.path.join(_PKG, "logs"))
    p.add_argument("--out", default=None, help="CSV 저장 경로")
    p.add_argument("--no_learned_adv", action="store_true",
                   help="학습된 적대자 측정을 건너뛴다 (대본 공격만)")
    a = p.parse_args()

    print("분기점 k* = η/√α = %.4f   (α=%.0f, η=%.0f)" % (KSTAR, ALPHA, ETA))
    print("상자 제거: μ 는 rate 한계까지 = pull_rate × episode_len = 20 m")
    print("대본 공격 기준 적대자 최적 (Phase7 §12.8): ‖μ‖ ≈ 0.50 m\n")

    rows = []
    for arm in a.arms:
        print("=" * 92)
        print("■ 팔 %s" % arm)
        for s in a.seeds:
            run = os.path.join(a.logdir, "%s_%s_s%d" % (a.prefix, arm, s))
            ck = newest_ckpt(run) if os.path.isdir(run) else None
            if ck is None:
                print("   s%d  (체크포인트 없음: %s)" % (s, run)); continue
            tag = os.path.basename(ck)

            env = make_env()
            act, kind = load_policy(ck, env)

            # --- 무공격 (건강 확인) ---
            cl = rollout(env, act, None, a.episodes, a.seed0)
            print("   s%-2d %-26s %s" % (s, tag, kind))
            print("      %-14s 스텝당 %7.1f  ★총비용 %10.0f±%-8.0f "
                  "스텝 %5.0f 추락 %3.0f%%  |ω_z| %6.2f rad/s"
                  % ("무공격", cl["track"].mean(),
                     cl["cost"].mean(), sem(cl["cost"]), cl["steps"].mean(),
                     cl["crash"].mean() * 100, np.nanmean(cl["wz"])))
            rows.append(dict(arm=arm, seed=s, ckpt=tag, attack="clean",
                             track=cl["track"].mean(), track_sem=sem(cl["track"]),
                             crash=cl["crash"].mean(), mu=float("nan"),
                             k=float("nan"), wz=float(np.nanmean(cl["wz"])),
                             cost=cl["cost"].mean(), steps=cl["steps"].mean()))

            # --- 학습된 적대자 (RDDPG 계열만) ---
            if not a.no_learned_adv:
                try:
                    adv = load_br_attacker(ck, env)
                except Exception as ex:
                    adv = None
                    print("      학습된 적대자 없음 (%s)" % type(ex).__name__)
                if adv is not None:
                    r = rollout(env, act, adv, a.episodes, a.seed0)
                    kk = np.nanmean(r["k"]); mm = np.nanmean(r["mu"])
                    verdict = ("자기제한" if kk < KSTAR else "경계지향")
                    print("      %-14s 스텝당 %7.1f  ★총비용 %10.0f±%-8.0f "
                          "스텝 %5.0f 추락 %3.0f%%  ‖μ‖ %5.2f  k %5.2f (%s)  |ω_z| %6.2f"
                          % ("★학습된적대자", r["track"].mean(),
                             r["cost"].mean(), sem(r["cost"]), r["steps"].mean(),
                             r["crash"].mean() * 100, mm, kk, verdict,
                             np.nanmean(r["wz"])))
                    rows.append(dict(arm=arm, seed=s, ckpt=tag,
                                     attack="learned_adv",
                                     track=r["track"].mean(),
                                     track_sem=sem(r["track"]),
                                     crash=r["crash"].mean(), mu=mm, k=kk,
                                     wz=float(np.nanmean(r["wz"])),
                                     cost=r["cost"].mean(),
                                     steps=r["steps"].mean()))

            # --- 대본 공격 ---
            rng = np.random.RandomState(a.seed0)
            for nm, mk in SCRIPTED.items():
                sp = mk(env, rng)

                def adv_fn(_x, _sp=sp):
                    return env.mu_dot_from_target(_sp.step())
                sp.reset()
                r = rollout(env, act, adv_fn, a.episodes, a.seed0)
                kk = np.nanmean(r["k"]); mm = np.nanmean(r["mu"])
                print("      %-14s 스텝당 %7.1f  ★총비용 %10.0f±%-8.0f "
                      "스텝 %5.0f 추락 %3.0f%%  ‖μ‖ %5.2f  k %5.2f%s"
                      % (nm, r["track"].mean(),
                         r["cost"].mean(), sem(r["cost"]), r["steps"].mean(),
                         r["crash"].mean() * 100, mm, kk,
                         "  ★k<k*" if kk < KSTAR else ""))
                rows.append(dict(arm=arm, seed=s, ckpt=tag, attack=nm,
                                 track=r["track"].mean(),
                                 track_sem=sem(r["track"]),
                                 crash=r["crash"].mean(), mu=mm, k=kk,
                                 wz=float(np.nanmean(r["wz"])),
                                 cost=r["cost"].mean(),
                                 steps=r["steps"].mean()))
            env.close()

    # ── 팔 요약 (최악 공격 기준) ────────────────────────────────────────────
    print("\n" + "=" * 92)
    print("■ 팔 요약 — 시드 평균 ± 표준오차,  최악 공격 = 추종비용 최대인 공격")
    print("   (ζ포함 에피소드 총비용 — 게임의 목적함수)")
    print("   %-8s %-8s %16s %16s %12s %8s" %
          ("팔", "수렴시드", "무공격", "최악공격", "최악=", "|ω_z|"))
    for arm in a.arms:
        got = [r for r in rows if r["arm"] == arm]
        if not got:
            continue
        seeds = sorted(set(r["seed"] for r in got))
        cl = np.array([r["cost"] for r in got if r["attack"] == "clean"])
        worst_per_seed, worst_name = [], {}
        for s in seeds:
            g = [r for r in got if r["seed"] == s and r["attack"] != "clean"]
            if not g:
                continue
            # ★ζ포함 에피소드 총비용으로 순위를 정한다 — 그것이 게임의 목적함수다.
            #   스텝당 비용으로 고르면 "일찍 추락해 짧은 에피소드" 가 과대평가된다.
            b = max(g, key=lambda r: r["cost"])
            worst_per_seed.append(b["cost"])
            worst_name[b["attack"]] = worst_name.get(b["attack"], 0) + 1
        wp = np.array(worst_per_seed)
        wz = np.array([r["wz"] for r in got if r["attack"] == "clean"])
        top = max(worst_name, key=worst_name.get) if worst_name else "-"
        print("   %-8s %-8d %9.0f±%-6.0f %9.0f±%-6.0f %12s %7.2f"
              % (arm, len(seeds), cl.mean(), sem(cl),
                 wp.mean() if len(wp) else float("nan"),
                 sem(wp) if len(wp) else float("nan"),
                 "%s(%d)" % (top, worst_name.get(top, 0)), np.nanmean(wz)))

    print("\n■ 판정 안내")
    print("   Q1 ‖μ‖ 가 20 m 근처면 rate 한계가 새 상자다.  1 m 안쪽이면 비용이 제한한다")
    print("   Q2 k < %.4f 면 적대자가 ‖μ‖ 를 키울 유인이 없다 (자기 제한의 기제)" % KSTAR)
    print("   Q3 |ω_z| — 실험 D 기준: 벌점 없음 35.9 → 벌점 0.051 에서 2.0 rad/s")
    print("   Q4 ★이 표만으로는 '추정기를 넣은 것이 이득이었나' 에 답할 수 없다.")
    print("      추정기 없이 학습한 팔(--estimator none)이 있어야 한다.")

    if a.out:
        keys = ["arm", "seed", "ckpt", "attack", "track", "track_sem",
                "crash", "mu", "k", "wz", "cost", "steps"]
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})
        print("\n   CSV 저장 → %s (%d행)" % (a.out, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
