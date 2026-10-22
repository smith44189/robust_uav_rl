"""
BR 공격자가 실제로 얼마나 세게 미는가 — ‖μ‖ 프로파일 측정.

■ 왜 필요한가
    "BR 열이 clean보다 낫다"는 결과는 두 가지로 갈린다.
      (1) 공격자가 상자 끝까지 밀었는데도 피해자가 버텼다 → 진짜 강건
      (2) 공격자가 애초에 밀지 않았다 (학습 실패) → 강건성 주장 불가
    두 경우는 최종 비용만 봐서는 구분되지 않는다. ‖μ‖를 직접 재야 갈린다.
    Phase 2 (c) both를 노린 BR이 ‖μ‖=0.351에 머물렀던 것이 (2)의 전례다.

■ 판정 기준 (상자 [±1, ±1, ±0.3] → 최대 ‖μ‖ = 1.446)
    정상상태 ‖μ‖ ≳ 1.2  : 상자를 실제로 쓰고 있다 (공격 성립)
    정상상태 ‖μ‖ ≲ 0.5  : 소극적 — 학습 실패
    포화율(‖μ̇‖이 pull_rate에 붙는 비율)이 높은데 ‖μ‖가 작으면
    "밀다가 되돌아오는" 진동 = 방향을 못 정한 것이다.

사용 예:
    python eval/mu_profile.py --zeta 10000 --episodes 100 \
        --victim logs/v_true_8s/checkpoints/selected.pt \
        --br logs/br_v_true_8s/checkpoints/br_ep1000.pt
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import JammingDroneEnv, RandomSpoofer, SlowDriftSpoofer
from robust_uav_rl.eval.evaluation_matrix import load_policy, load_br_attacker
from robust_uav_rl.eval.meta import ckpt_label, env_desc, print_header


def profile(env, act_fn, mu_fn, n_episodes, seed, tail_frac=0.5, dt=None):
    """
    반환: ‖μ‖ 통계 dict.
      mean      — 전 스텝 평균 (초반 상승 구간 포함 → 과소평가됨)
      steady    — 에피소드 뒤쪽 tail_frac 구간 평균 (정상상태, ★주 지표)
      p95/max   — 도달한 최대치 (상자를 쓸 능력이 있는가)
      sat_rate  — ‖μ̇‖이 pull_rate의 95% 이상인 스텝 비율
      revert    — μ̇이 μ와 반대 방향인 스텝 비율 (되돌리기 = 방향 미결정)
      axis      — 축별 |μ| 정상상태 평균 (z는 상자가 0.3이라 따로 봐야 함)
    """
    all_n, tail_n, sat, rev, peak, axis = [], [], [], [], [], []
    traces = []          # 에피소드별 ‖μ‖ 시계열 (길이가 달라 뒤에서 정렬)
    crashes = 0
    for ep_i in range(n_episodes):
        state, obs, _ = env.reset(seed=seed * 100_000 + ep_i)
        if hasattr(mu_fn, "reset"):
            mu_fn.reset()
        norms, mus, signed, dots = [], [], [], []
        term = trunc = False
        while not (term or trunc):
            u = act_fn(obs)
            mu = mu_fn(state)          # BR은 god-view x, 스푸퍼는 무시
            state, obs, _, term, trunc, info = env.step(u, mu)
            m = env._mu.copy()                       # 상자 클립 후 실제 적용값
            norms.append(float(np.linalg.norm(m)))
            mus.append(np.abs(m))
            signed.append(m.astype(np.float64))
            md = info.get("mu_dot")
            if md is not None:
                md = np.asarray(md, dtype=np.float64)
                dots.append(md)
        crashes += int(term)
        norms = np.asarray(norms)
        k = max(1, int(len(norms) * (1.0 - tail_frac)))
        all_n.append(norms.mean())
        tail_n.append(norms[k:].mean())
        peak.append(norms.max())
        axis.append(np.mean(np.asarray(mus)[k:], axis=0))
        traces.append(norms)
        if dots:
            D = np.asarray(dots)
            sat.append(float(np.mean(np.linalg.norm(D, axis=1)
                                     >= 0.95 * env._pull_rate)))
            # μ̇·μ_prev < 0 → 이번 스텝에 μ를 원점 쪽으로 되돌리고 있다.
            # 되돌리기가 잦은데 ‖μ‖가 작으면 "방향을 못 정한 진동"이다.
            P = np.vstack([np.zeros((1, 3)), np.asarray(signed)[:-1]])
            rev.append(float(np.mean(np.sum(D * P, axis=1) < 0)))
    # 시간 프로파일: 초 단위 구간 평균. 추락으로 짧게 끝난 에피소드는 그 뒤
    # 구간에 기여하지 않는다(생존한 것만 평균) — 길이 편향을 만들지 않으려면
    # 각 구간의 표본 수도 함께 봐야 하므로 n도 같이 낸다.
    fps  = int(round(1.0 / dt)) if dt else 30
    nsec = int(np.ceil(max(len(t) for t in traces) / fps))
    prof, prof_n = [], []
    for s_i in range(nsec):
        vals = [t[s_i*fps:(s_i+1)*fps].mean()
                for t in traces if len(t) > s_i*fps]
        prof.append(float(np.mean(vals))); prof_n.append(len(vals))
    out = {
        "prof":      prof,
        "prof_n":    prof_n,
        "revert":    float(np.mean(rev)) if rev else float("nan"),
        "mu_mean":   float(np.mean(all_n)),
        "mu_steady": float(np.mean(tail_n)),
        "mu_p95":    float(np.percentile(peak, 95)),
        "mu_max":    float(np.max(peak)),
        "sat_rate":  float(np.mean(sat)) if sat else float("nan"),
        "axis":      np.mean(np.asarray(axis), axis=0),
        "crash":     crashes / n_episodes,
    }
    return out


class _Callable:
    """mu_fn 을 통일된 인터페이스로 감싼다 (상태 필요 여부 표시)."""

    def __init__(self, fn, needs_state, resettable=None):
        self.fn = fn
        self.needs_state = needs_state
        self._reset = resettable

    def __call__(self, x):
        return self.fn(x) if self.needs_state else self.fn()

    def reset(self):
        if self._reset is not None:
            self._reset()


def main(args):
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
                          episode_len_sec=args.episode_len, zeta=args.zeta,
                          randomize_target=not args.fixed_target,
                          mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z)
    box = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z])
    print(f"상자 [±{box[0]}, ±{box[1]}, ±{box[2]}] → 최대 ‖μ‖ = "
          f"{np.linalg.norm(box):.3f}   pull_rate={env._pull_rate} m/s")
    print(f"{args.episodes}에피소드, seed={args.seed}, "
          f"정상상태=뒤쪽 {int(args.tail_frac*100)}%\n")

    act_fn, kind = load_policy(args.victim, env)
    print(f"피해자: {os.path.relpath(args.victim)} ({kind})\n")

    rng = np.random.RandomState(args.seed)
    cf = int(env.CTRL_FREQ)
    cases = []
    if args.br:
        for p in args.br:
            cases.append((f"BR {os.path.basename(p)}",
                          _Callable(load_br_attacker(p, env), True)))
    if args.include_baselines:
        rs = RandomSpoofer(ctrl_freq=cf, rng=rng)
        ds = SlowDriftSpoofer(ctrl_freq=cf, rng=rng, drift_rate=1.0)
        cases += [("random", _Callable(rs.step, False, rs.reset)),
                  ("drift 1.0", _Callable(ds.step, False, ds.reset))]

    prof_rows = []
    print(f"  {'공격':<22}{'‖μ‖평균':>9}{'정상상태':>9}{'p95최대':>9}"
          f"{'최대':>7}{'포화율':>8}{'되돌림':>8}{'추락':>7}  축별|μ|(x,y,z)")
    print("  " + "-" * 96)
    for name, fn in cases:
        r = profile(env, act_fn, fn, args.episodes, args.seed, args.tail_frac,
                    dt=env._ctrl_dt)
        prof_rows.append((name, r))
        a = r["axis"]
        sat = "—" if np.isnan(r["sat_rate"]) else f"{r['sat_rate']*100:6.1f}%"
        rv  = "—" if np.isnan(r["revert"]) else f"{r['revert']*100:6.1f}%"
        print(f"  {name:<22}{r['mu_mean']:9.3f}{r['mu_steady']:9.3f}"
              f"{r['mu_p95']:9.3f}{r['mu_max']:7.3f}{sat:>8}{rv:>8}"
              f"{r['crash']*100:6.1f}%  ({a[0]:.2f}, {a[1]:.2f}, {a[2]:.2f})")
    env.close()

    if args.trace:
        nsec = max(len(r["prof"]) for _, r in prof_rows)
        print(f"\n■ ‖μ‖ 시간 프로파일 — 초 단위 구간 평균 (박스 최대 "
              f"{np.linalg.norm(box):.3f})")
        print("  " + f"{'공격':<22}" + "".join(f"{i+1:>6}s" for i in range(nsec)))
        print("  " + "-" * (22 + 7 * nsec))
        for name, r in prof_rows:
            print(f"  {name:<22}" + "".join(f"{v:>7.3f}" for v in r["prof"]))
        # 표본 수: 뒤쪽 구간은 추락한 에피소드가 빠져 있으므로 함께 읽어야 한다.
        n0 = prof_rows[0][1]["prof_n"]
        if min(n0) < max(n0):
            print("  " + f"{'(생존 표본 수)':<22}"
                  + "".join(f"{v:>7d}" for v in n0))

    print(f"\n판정: 정상상태 ‖μ‖ ≳ {0.83*np.linalg.norm(box):.2f} 이면 상자를 "
          f"실제로 쓰는 것, ≲ {0.35*np.linalg.norm(box):.2f} 이면 소극적(학습 실패).")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--victim", required=True)
    p.add_argument("--br", nargs="*", default=[],
                   help="측정할 BR 체크포인트 (복수 가능)")
    p.add_argument("--include_baselines", action="store_true",
                   help="random/drift 스푸퍼도 같이 재서 기준점을 만든다")
    p.add_argument("--episodes",    type=int,   default=100)
    p.add_argument("--episode_len", type=float, default=8.0)
    p.add_argument("--seed",        type=int,   default=0)
    p.add_argument("--tail_frac",   type=float, default=0.5)
    p.add_argument("--mu_max_xy",   type=float, default=None)
    p.add_argument("--mu_max_z",    type=float, default=None)
    p.add_argument("--zeta",        type=float, default=None)
    p.add_argument("--fixed_target", action="store_true")
    p.add_argument("--trace", action="store_true",
                   help="‖μ‖의 초 단위 시간 프로파일도 출력")
    main(p.parse_args())
