"""BR 평가 — 피해자마다 자기 전용 최악 공격자를 골라 피해자 측 비교를 만든다.

■ eval/select_br.py 를 쓰지 않는 이유
    그 스크립트에는 target_xy_range / fail_radius / adv_action_mode 인자가 없다.
    5 m 과제에서 쓰면 환경이 1.5 m·position 모드로 만들어져 조용히 다른 실험이
    된다(2026-08-28 에 같은 종류의 불일치로 결론 다섯 개가 뒤집힌 전례).

■ 프로토콜 (감사에서 배운 것 반영)
    SELECT seeds 3000..  -> 7개 BR 체크포인트 중 최강을 고른다
    EVAL   seeds 4000..  -> ★서로 겹치지 않는 seed★ 로 채점
    같은 seed 에서 clean / BR 을 짝지어 굴린다.

■ 함께 보고하는 것 — BR 이 "어떤 공격" 을 골랐는가
    v_ramp     상자에 닿기 전 ‖μ̇‖ 중앙값 = 고른 속도
    t_contact  첫 상자 접촉 시각
    최빈 모서리 최종 μ 의 부호 패턴이 한 곳에 몰리는 비율
    평균 ‖μ‖   시간평균 기만 크기
"""
import argparse, sys, os
import numpy as np
sys.path.insert(0, r"c:\Minsuk\robust_uav_rl")
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_br_attacker, load_policy
from robust_uav_rl.train_phase2 import (add_env_sensor_args,  # noqa: E402
                                        env_sensor_kwargs)

CFG = dict(mu_max_xy=1.0, mu_max_z=0.3, zeta=28000.0, target_xy_range=6.0,
           target_z_range=(1.0, 3.0), fail_radius=14.0,
           adv_action_mode="velocity", eta=2.0)
BOX = np.array([1.0, 1.0, 0.3])
B = float(np.linalg.norm(BOX))


def rollout(env, act, adv, seeds):
    """반환: 에피소드별 (임무총비용, 추종비용, 추락, 통계 dict)"""
    ep_cost, tr_cost, crash, stats = [], [], 0, []
    for s in seeds:
        _, obs, _ = env.reset(seed=s)
        state = None
        c = t = 0.0
        mds, mus, wall = [], [], []
        first, k = None, 0
        term = False
        while True:
            if adv is None:
                mu_dot = np.zeros(3, dtype=np.float32)
            else:
                mu_dot = adv(state) if state is not None else np.zeros(3, dtype=np.float32)
            state, obs, _, term, trunc, info = env.step(act(obs), mu_dot)
            c += env._last_c_user
            t += env._last_c_track
            md = float(np.linalg.norm(info["mu_dot"]))
            mu = np.asarray(info["mu"], dtype=np.float64)
            on = bool(np.any(np.abs(mu) >= BOX - 1e-4))
            if first is None and on:
                first = (k + 1) * env._ctrl_dt
            mds.append(md); mus.append(float(np.linalg.norm(mu))); wall.append(on)
            k += 1
            if term or trunc:
                break
        ep_cost.append(c); tr_cost.append(t / max(k, 1)); crash += int(term)
        mds = np.array(mds); wall = np.array(wall); pre = mds[~wall]
        stats.append(dict(v_ramp=float(np.median(pre)) if len(pre) >= 3 else np.nan,
                          t_contact=first if first is not None else np.nan,
                          mean_mu=float(np.mean(mus)) / B,
                          sign=tuple(np.sign(np.asarray(info["mu"])).astype(int))))
    return np.array(ep_cost), np.array(tr_cost), crash / len(seeds), stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--victim", required=True)
    p.add_argument("--br_dir", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--n_sel", type=int, default=15)
    p.add_argument("--n_eval", type=int, default=40)
    add_env_sensor_args(p)
    a = p.parse_args()

    env = JammingDroneEnv(target_pos=np.array([0, 0, 1.], dtype=np.float32), gui=False,
          # ★환경 센서·상자 인자는 학습과 같은 단일 출처에서 온다.
          #   없으면 52차원 기본 환경이 만들어져 68차원 정책과 맞지 않는다.
          **env_sensor_kwargs(args),
                          episode_len_sec=20.0, randomize_target=True, **CFG)
    act, _ = load_policy(a.victim, env)
    SEL = list(range(3000, 3000 + a.n_sel))
    EVA = list(range(4000, 4000 + a.n_eval))

    cks = sorted([os.path.join(a.br_dir, f) for f in os.listdir(a.br_dir)
                  if f.endswith(".pt") and "selected" not in f])
    # ── 선택 단계 ────────────────────────────────────────────────
    best, best_c = None, -np.inf
    rows = []
    for ck in cks:
        try:
            adv = load_br_attacker(ck, env)
        except Exception as e:                                  # noqa: BLE001
            rows.append((os.path.basename(ck), float("nan"))); continue
        ec, _, _, _ = rollout(env, act, adv, SEL)
        rows.append((os.path.basename(ck), float(ec.mean())))
        if ec.mean() > best_c:
            best_c, best = float(ec.mean()), ck
    print("[%s] BR 후보 (선택 seed %d개, 임무총비용)" % (a.name, a.n_sel))
    for n, v in rows:
        print("    %-28s %10.0f %s" % (n, v, "  <= 선택" if os.path.join(a.br_dir, n) == best else ""))

    # ── 평가 단계 (겹치지 않는 seed) ───────────────────────────────
    adv = load_br_attacker(best, env)
    ec_b, tr_b, cr_b, st = rollout(env, act, adv, EVA)
    ec_c, tr_c, cr_c, _ = rollout(env, act, None, EVA)
    se = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x)))
    signs = [s["sign"] for s in st]
    modal = max(set(signs), key=signs.count)
    out = dict(name=a.name, br=os.path.basename(best),
               clean=float(ec_c.mean()), clean_se=se(ec_c), clean_crash=cr_c,
               br_cost=float(ec_b.mean()), br_se=se(ec_b), br_crash=cr_b,
               br_track=float(tr_b.mean()), clean_track=float(tr_c.mean()),
               v_ramp=float(np.nanmedian([s["v_ramp"] for s in st])),
               t_contact=float(np.nanmedian([s["t_contact"] for s in st])),
               mean_mu=float(np.mean([s["mean_mu"] for s in st])),
               modal=str(modal), modal_frac=signs.count(modal) / len(signs))
    print("[%s] RESULT %s" % (a.name, __import__("json").dumps(out, ensure_ascii=False)))
    env.close()


if __name__ == "__main__":
    main()
