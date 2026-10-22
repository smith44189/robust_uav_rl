"""
μ 크기 스윕 — "정책이 관측 오프셋을 얼마나 거부하는가"를 직접 측정한다.

■ 왜 필요한가
    일정한 μ 아래에서 관측 오차를 0으로 만드는 정책은 진짜 오차가 정확히 ‖μ‖다.
    그런데 RDDPG_DR_s3은 worst_corner에서 bias 0.597 m로 ‖μ‖=1.446의 41%다.
    이것이 진짜 "거부"인지, 아니면 추락 선택 효과·측정 잡음인지 갈라야 한다.

■ 판정: bias vs ‖μ‖ 기울기
    한 방향 고정 μ에서 정책의 정상상태 진짜 오차를 e라 하면 e = −μ + (보정).
      기울기 1, 절편 0   : 보정 없음 — 관측 위치를 그대로 추종 (naive)
      기울기 k < 1       : μ에 비례해 (1−k)만큼 거부 — ★μ를 추정하고 있다는 뜻★
      V자 (최소점 존재)  : 고정 편향 δ — bias = |‖μ‖ − ‖δ‖|.
                          δ가 우연히 그 방향일 때만 이득, 반대 방향에선 손해
    세 경우는 물리적 의미가 완전히 다르므로 한 점(‖μ‖=1.446)만 봐서는 구분 불가다.

■ 왜 기울기 < 1이 가능한가 (이론과의 관계)
    μ가 t=0부터 일정하면 관측 궤적이 "목표가 −μ만큼 옮겨진 세상"과 완전히 동일해
    μ는 식별 불가능하고, 대칭·미지 분포에서는 ‖μ‖가 기대값 최적이다.
    그러나 우리 공격은 모두 μ=0에서 출발해 rate 한계로 약 1.45초에 걸쳐 차오른다.
    그 램프 구간에는 μ̇ ≠ 0이고 μ̇는 부분 관측 가능하다(선형 프로브 R²=0.89).
    → 램프에서 μ를 추정해 이후 보정을 유지하는 것이 원리적으로 가능하다.
    --instant 옵션이 이 가설을 직접 시험한다 (아래).

■ --instant
    μ를 램프 없이 첫 스텝부터 목표값으로 놓는다(rate 제약 우회 — 물리적으로는
    불가능하지만 진단용). 램프 가설이 맞으면 --instant에서 거부가 사라져야 한다.

사용 예:
    python eval/mu_sweep.py --zeta 1000 --episode_len 20 --episodes 60 --seed 9 \
        --policy RDDPG_DR_s3=logs/dr_rddpg_s3/checkpoints/selected.pt \
        --policy TD3_DR_s3=logs/dr_td3_s3/checkpoints/selected.pt
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy, parse_kv
from robust_uav_rl.eval.meta import ckpt_label, env_desc, print_header
from robust_uav_rl.train_phase2 import (add_env_sensor_args,  # noqa: E402
                                        env_sensor_kwargs)


def sweep_one(env, act_fn, corner, scales, n_episodes, seed, instant, tail_frac,
              ramp_rate=None, gamma=0.99, bar_r2=None):
    """
    한 정책 × 한 방향에 대해 μ 크기를 바꿔가며 정상상태 bias를 잰다.
    반환: scale별 dict(‖μ‖, bias, 추종비용, 추락률, 생존수, 할인 목적함수)

    ■ ★"추종비용 − η²‖μ‖²"로 적대자의 최적 μ를 판정하면 안 된다 (2026-08-19)★
        적대자가 최대화하는 것은
            J = Σ_t γ^t ( c_user(x_t,u_t) − η²‖μ_t‖² )
        인데, 이 함수의 열들은 그 형태가 아니다. 두 가지가 어긋난다:

        ① 가중치. `cost`(추종비용) 열은 602스텝의 **균등 평균**이고
           `bias` 열은 뒤쪽 tail_frac 구간이다. 둘 다 J의 할인 가중과 다르다:
               구간                 균등 평균   할인(γ=.99)   배율
               램프(0~1.45초)          7.1%       35.2%     4.92x
               첫 100스텝(3.3초)       16.6%       63.5%     3.83x
               뒤쪽 50%               50.0%        4.6%     0.09x
           균등 평균은 초반 접근 구간(초기 위치오차 최대 2.6 m → 비용 67/step)의
           무게를 3.8배 놓친다.

        ② 페널티의 μ. `η²‖μ‖²`에 "목표" ‖μ‖를 곱하면 램프 구간(μ가 아직 작음)에도
           최대 페널티를 부과하게 된다. 실제 페널티는 Σγ^t‖μ_t‖²다.

        실측(s3, 배율 1.0): 이득 704 vs 897(1.27배 과소), 페널티 834 vs 624
        (1.34배 과대) → J가 −130 vs +274로 **부호가 반대**가 됐다. 두 오류가 같은
        방향이라 공격이 실제보다 불리하게 보였고, "s3의 적대자 최적은 μ=0"이라는
        무의미한 결론이 나왔다.

        → disc_user(=Σγ^t c_user)와 disc_mu(=Σγ^t‖μ_t‖²)를 스텝별 실제값으로
          누적해 J(η)=disc_user − η²·disc_mu 를 조립한다.
          **적대자 최적 판정은 J의 argmax로만 한다.**

    ■ tail_frac은 손대지 않았다
        뒤쪽 50% 창은 "정적 μ 하에서 정책이 얼마나 거부하는가"(거부율)를 재는
        용도이고 그 목적에는 올바르다 — 초반 접근 구간을 섞으면 μ와 무관한
        오차가 거부율을 오염시킨다. bias/거부율/상한 열은 종전과 동일하다.

    gamma : 할인율. 환경/학습과 반드시 일치시킬 것 (기본 0.99).

    ramp_rate [m/s]: μ가 0에서 목표까지 올라가는 속도.
      None            — 매 스텝 목표를 요청 → 환경 rate 제약이 최대 속도로 깎는다
      ≤ pull_rate     — 스케줄대로 중간값을 요청 (환경 제약에 걸리지 않음)
      > pull_rate     — 물리적으로 불가능하므로 env._mu를 직접 설정해 우회 (진단용)
    ★왜 필요한가: instant(무한 속도)는 정보 제거와 충격 증가를 동시에 일으켜
      두 요인이 섞인다. 속도를 여러 단계로 재면 분리된다 —
      느린 속도에서 추락은 적은데 기울기가 높으면 "정보 부재"가 원인이고,
      빠른 속도에서만 추락이 튀면 instant의 추락은 "충격" 탓이다.
    """
    box = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z], dtype=np.float32)
    if bar_r2 is None:                      # 기본 R = 1.2 × 박스 대각 (학습과 동일)
        bar_r2 = (1.2 * float(np.linalg.norm(box))) ** 2
    out = []
    for sc in scales:
        target_mu = (np.asarray(corner, dtype=np.float32) * box * sc)
        mu_norm = float(np.linalg.norm(target_mu))
        biases, costs, crashes = [], 0.0, 0
        ep_costs = []      # ★논문 지표: 에피소드 총비용 (ζ 포함, 전체 에피소드)
        # ★적대자 목적함수 J = Σ γ^t (c_user − η²‖μ‖²).
        #   ★env.step()이 반환하는 cost를 쓰면 안 된다★ — 그 페널티는 env의 η로
        #   계산되고, 평가 스크립트가 --eta를 넘기지 않으면 클래스 기본값 10이
        #   쓰인다(학습값은 2). 실측으로 J가 −14689까지 갔던 원인이다.
        #   대신 η와 무관한 두 성분을 따로 누적해 J를 사후 조립한다:
        #       du = Σ γ^t c_user        (ζ 포함, η 무관)
        #       dm = Σ γ^t ‖μ_t‖²       (η 무관)
        #       J(η) = du − η²·dm       ← 어떤 η로도 재계산 가능 (재실행 불필요)
        #   db = Σ γ^t log(1 − ‖μ_t‖²/R²)  ← 배리어 항의 η_b-무관 성분.
        #   ★세 항 모두 할인 누적해야 한다★ — 스텝당 정상상태로 계산하면
        #   램프 구간 가중이 7.1% vs 35.2%로 어긋나 최적점이 틀린다(2026-08-19 실측).
        disc_users, disc_mus, disc_bars = [], [], []
        nsurv = 0
        # 램프 스케줄: t초에 도달해야 하는 진행률 (0~1).
        bypass = instant or (ramp_rate is not None
                             and ramp_rate > env._pull_rate + 1e-9)
        for ep_i in range(n_episodes):
            _, obs, _ = env.reset(seed=seed * 100_000 + ep_i)
            if instant:
                # rate 제약 우회 — 진단용. 환경 내부 상태를 직접 설정한다.
                env._mu = target_mu.copy()
                env._mu_prev = target_mu.copy()
            term = trunc = False
            errs, tc, n, ec = [], 0.0, 0, 0.0
            du = dm = db = 0.0     # 할인 누적 (피해자 비용 / ‖μ‖² / 배리어)
            while not (term or trunc):
                u = act_fn(obs)
                if instant or mu_norm < 1e-9:
                    req = target_mu
                elif ramp_rate is None:
                    req = target_mu          # 환경이 최대 속도로 깎는다
                else:
                    # 경과 시간 기준 진행률 — 정확히 ramp_rate로 올라간다.
                    frac = min(1.0, ramp_rate * (n * env._ctrl_dt) / mu_norm)
                    req = (target_mu * frac).astype(np.float32)
                _, obs, _, term, trunc, info = env.step(u, req)
                if bypass:               # 물리 제약을 넘는 속도는 직접 주입
                    env._mu = np.asarray(req, dtype=np.float32).copy()
                errs.append(float(np.linalg.norm(info["pos_error"])))
                tc += env._last_c_track
                ec += env._last_c_user       # ζ 포함
                # ★할인 누적 — η와 무관한 두 성분만 쌓는다 (J는 사후 조립).
                #   env._mu는 bypass 주입까지 반영된 "실제 적용된" μ다.
                du += (gamma ** n) * env._last_c_user
                m2  = float(np.dot(env._mu, env._mu))
                dm += (gamma ** n) * m2
                db += (gamma ** n) * float(np.log1p(-m2 / bar_r2))
                n += 1
            # ★정상상태만 — 초반 접근 구간은 μ와 무관한 오차를 섞는다.
            ep_costs.append(ec)
            disc_users.append(du)
            disc_mus.append(dm)
            disc_bars.append(db)
            k = max(1, int(len(errs) * (1.0 - tail_frac)))
            if not term:
                biases.append(float(np.mean(errs[k:])))
                costs += tc / n
                nsurv += 1
            else:
                crashes += 1
        out.append({
            "scale": sc, "mu": mu_norm,
            "bias": float(np.mean(biases)) if biases else float("nan"),
            "cost": costs / nsurv if nsurv else float("nan"),
            "ep_cost": float(np.mean(ep_costs)),
            "ep_std": float(np.std(ep_costs, ddof=1)) if len(ep_costs) > 1 else 0.0,
            "crash": crashes / n_episodes, "nsurv": nsurv,
            # ★적대자 목적함수의 η-무관 성분. J(η) = disc_user − η²·disc_mu.
            #   이 두 값만 있으면 어떤 η로도 J를 재계산할 수 있다 (재실행 불필요).
            "disc_user": float(np.mean(disc_users)),
            "du_std": float(np.std(disc_users, ddof=1)) if len(disc_users) > 1 else 0.0,
            "disc_mu": float(np.mean(disc_mus)),
            "disc_bar": float(np.mean(disc_bars)),
            "_du_per_ep": disc_users, "_dm_per_ep": disc_mus,
        })
    return out


def worst_corner_of(env, act_fn, n_episodes, seed):
    """8개 모서리 중 추종비용이 최대인 방향을 찾는다 (선택 전용 seed 블록)."""
    import itertools
    box = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z], dtype=np.float32)
    best, best_v = None, -1.0
    for sg in itertools.product([1, -1], repeat=3):
        t = np.asarray(sg, dtype=np.float32) * box
        cs, ns = 0.0, 0
        for ep_i in range(n_episodes):
            _, obs, _ = env.reset(seed=seed * 100_000 + ep_i)
            term = trunc = False
            tc, n = 0.0, 0
            while not (term or trunc):
                _, obs, _, term, trunc, _ = env.step(act_fn(obs), t)
                tc += env._last_c_track
                n += 1
            if not term:
                cs += tc / n
                ns += 1
        v = cs / ns if ns else 0.0
        if v > best_v:
            best, best_v = sg, v
    return best


def main(args):
    policies = parse_kv(args.policy)
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
          # ★환경 센서·상자 인자는 학습과 같은 단일 출처에서 온다.
          #   없으면 52차원 기본 환경이 만들어져 68차원 정책과 맞지 않는다.
          **env_sensor_kwargs(args),
                          episode_len_sec=args.episode_len, zeta=args.zeta,
                          randomize_target=not args.fixed_target,
                          mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z)
    scales = [float(x) for x in args.scales]
    box_diag = float(np.linalg.norm([env._mu_max_xy, env._mu_max_xy, env._mu_max_z]))
    rl = ("★instant (램프 없음, 무한 속도)" if args.instant
          else (f"램프 {args.ramp_rate} m/s"
                + ("  ★물리 제약 우회" if args.ramp_rate
                   and args.ramp_rate > env._pull_rate else "")
                if args.ramp_rate else "램프 최대 속도 (rate 제약)"))
    print_header("eval/mu_sweep.py", [
        ("공격", f"★스크립트★ {rl}, 방향 "
                 + (f"고정 {tuple(int(v) for v in args.corner)}" if args.corner
                    else f"정책별 최악 모서리 자동탐색(seed {args.corner_select_seed}"
                         f" × {args.corner_episodes}ep)")
                 + f", 배율 {' '.join(str(x) for x in args.scales)}"),
        ("표본", f"{args.episodes} 에피소드 × seed 블록 {args.seed}"),
        ("환경", env_desc(env, eta=args.eta, gamma=args.gamma)),
        ("박스 대각", f"‖μ‖max = {box_diag:.3f} m   정상상태(bias/거부율) = 뒤쪽 "
                      f"{int(args.tail_frac*100)}%   J = 전체 할인"),
    ])

    for name, path in policies.items():
        act_fn, kind = load_policy(path, env)
        # 방향은 선택 블록에서 고르고, 스윕 수치는 보고 블록에서 잰다.
        corner = (tuple(int(v) for v in args.corner) if args.corner
                  else worst_corner_of(env, act_fn, args.corner_episodes,
                                       args.corner_select_seed))
        print(f"=== {name} ({kind})   방향 {corner} ===")
        print(f"  정책   {ckpt_label(path)}")
        rows = sweep_one(env, act_fn, corner, scales, args.episodes,
                         args.seed, args.instant, args.tail_frac,
                         ramp_rate=args.ramp_rate, gamma=args.gamma,
                         bar_r2=(args.bar_radius * box_diag) ** 2)
        # ★거부율 = 1 − bias/‖μ‖. 기울기 적합보다 안정적이다 (회귀 없음).
        #   단 bias에는 μ와 무관한 자체 추종 오차 bias₀(=clean bias)가 섞여 있어
        #   완벽히 거부해도 거부율은 1 − bias₀/‖μ‖ 에서 멈춘다 → 상한을 같이 낸다.
        bias0 = next((r["bias"] for r in rows if r["mu"] < 1e-9), 0.0)
        # ★적대자 최적 = 할인 목적함수 J(η)의 argmax. 정상상태 추종비용의 argmax가
        #   아니다 (그 창은 J의 4.6%만 본다 — sweep_one docstring 참조).
        # ★실측 bias 곡선이 이미 disc_user 에 반영되어 있다 — naive 가정 없음.
        J = lambda r, eta, eb=0.0: (r["disc_user"] - (eta ** 2) * r["disc_mu"]
                                    + eb * r["disc_bar"])
        star = max(range(len(rows)),
                   key=lambda i: J(rows[i], args.eta, args.eta_b))
        print(f"  {'배율':>5}{'‖μ‖':>8}{'bias':>8}{'거부율':>9}{'상한':>8}"
              f"{'추종비용':>9}{'총비용':>10}{'±std':>9}{'추락%':>7}"
              f"{'Σγᵗc_user':>11}{'Σγᵗ‖μ‖²':>10}{f'★J(η={args.eta:g})':>12}")
        for i, r in enumerate(rows):
            if r["mu"] > 1e-9:
                rej = 1.0 - r["bias"] / r["mu"]
                cap = 1.0 - bias0 / r["mu"]
                rs, cs_ = f"{rej:>9.3f}", f"{cap:>8.3f}"
            else:
                rs, cs_ = f"{'—':>9}", f"{'—':>8}"
            print(f"  {r['scale']:>5.2f}{r['mu']:>8.3f}{r['bias']:>8.3f}{rs}{cs_}"
                  f"{r['cost']:>9.2f}{r['ep_cost']:>10.0f}{r['ep_std']:>9.0f}"
                  f"{r['crash']*100:>6.1f}%"
                  f"{r['disc_user']:>11.0f}{r['disc_mu']:>10.1f}"
                  f"{J(r, args.eta, args.eta_b):>12.0f}"
                  + ("  ←적대자 최적" if i == star else ""))
        # ★η 스윕이 공짜다 — J(η)=Σγᵗc_user − η²Σγᵗ‖μ‖² 이므로 재실행 없이
        #   여러 η에서 적대자 최적 μ를 읽을 수 있다. "η가 dial인가"의 정적 판정.
        # ★η_b 스윕 — 배리어로 학습한 런의 "예측 최적 μ"를 실측 곡선으로 재계산.
        ebs = [float(x) for x in args.eta_b_sweep]
        if ebs:
            print(f"\n  ── η_b 스윕 (실측 bias 곡선 사용, η={args.eta:g} 고정) ──")
            print(f"  {'η_b':>6}{'예측 최적 ‖μ‖':>14}{'J*':>9}      각 배율의 J")
            for eb in ebs:
                b = max(range(len(rows)), key=lambda i: J(rows[i], args.eta, eb))
                js = "  ".join(f"{J(r, args.eta, eb):>8.0f}" for r in rows)
                print(f"  {eb:>6.1f}{rows[b]['mu']:>14.3f}{J(rows[b],args.eta,eb):>9.0f}   {js}")
        etas = [float(x) for x in args.eta_sweep]
        if etas:
            print(f"\n  ── η 스윕 (같은 데이터에서 사후 계산, 재실행 없음) ──")
            print(f"  {'η':>5}{'η²':>7}   적대자 최적 ‖μ‖   J*        각 배율의 J")
            for e in etas:
                b = max(range(len(rows)), key=lambda i: J(rows[i], e))
                js = "  ".join(f"{J(r, e):>8.0f}" for r in rows)
                print(f"  {e:>5.2f}{e**2:>7.2f}{rows[b]['mu']:>14.3f}"
                      f"{J(rows[b], e):>9.0f}   {js}")
            print(f"  {'':>5}{'':>7}{'':>14}{'':>9}   배율 = "
                  + "  ".join(f"{r['scale']:>8.2f}" for r in rows))
        print()
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", action="append", required=True,
                   help="이름=체크포인트경로 (복수 지정)")
    p.add_argument("--scales", nargs="+",
                   default=["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    p.add_argument("--corner", nargs=3, type=int, default=None,
                   help="고정 방향 부호 (미지정 시 정책별 최악 모서리 자동 탐색)")
    p.add_argument("--ramp_rate", type=float, default=None,
                   help="μ 상승 속도 [m/s]. 미지정=환경 최대 속도(pull_rate). "
                        "pull_rate 초과값은 물리 제약을 우회하므로 진단용")
    p.add_argument("--instant", action="store_true",
                   help="★진단용★ rate 제약을 우회해 μ를 첫 스텝부터 목표값으로 고정")
    p.add_argument("--episodes",     type=int,   default=60)
    p.add_argument("--corner_episodes",    type=int, default=30)
    p.add_argument("--corner_select_seed", type=int, default=7)
    p.add_argument("--episode_len",  type=float, default=20.0)
    p.add_argument("--tail_frac",    type=float, default=0.5,
                   help="정상상태 판정 구간(뒤쪽 비율). bias/거부율 열에만 영향. "
                        "★적대자 최적은 J 열로 판정할 것 — 추종비용(균등 평균)이나 "
                        "bias(뒤쪽 창)는 J의 가중과 다르다")
    p.add_argument("--gamma",        type=float, default=0.99,
                   help="할인율. 적대자 목적함수 J=Σγ^t(c_user−η²‖μ‖²) 계산에 쓴다. "
                        "학습에 쓴 값과 일치시킬 것")
    p.add_argument("--eta",          type=float, default=2.0,
                   help="H∞ 왜곡항 계수. ★학습에 쓴 값(2.0)과 일치시킬 것★. "
                        "env 기본값은 10이므로 지정하지 않으면 J가 5배 과대 페널티가 된다. "
                        "J는 사후 계산이므로 env에는 넘기지 않는다(보고 수치는 η 무관)")
    p.add_argument("--eta_b",        type=float, default=0.0,
                   help="배리어 계수 η_b (J 계산용, 사후). 배리어로 학습한 런은 "
                        "학습에 쓴 값을 넘길 것")
    p.add_argument("--bar_radius",   type=float, default=1.2,
                   help="배리어 반경 R = 이 값 × 박스 대각 (학습과 일치시킬 것)")
    p.add_argument("--eta_b_sweep",  nargs="*", default=[],
                   help="이 η_b들에서 예측 최적 μ를 함께 출력 (실측 곡선 기반, 사후계산)")
    p.add_argument("--eta_sweep",    nargs="*", default=["1.0", "2.0", "3.0", "4.0"],
                   help="이 η들에서 적대자 최적 μ를 함께 출력 (재실행 없이 사후 계산). "
                        "빈 목록을 주면 생략")
    p.add_argument("--seed",         type=int,   default=9)
    p.add_argument("--mu_max_xy",    type=float, default=None)
    p.add_argument("--mu_max_z",     type=float, default=None)
    p.add_argument("--zeta",         type=float, default=None)
    p.add_argument("--fixed_target", action="store_true")
    add_env_sensor_args(p)
    main(p.parse_args())
