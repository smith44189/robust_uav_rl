"""
학습 전 구간의 거부율 추적 — 체크포인트 41개 × 8 seed를 전부 잰다.

■ 왜
    final과 selected 두 점만 재니 seed마다 결론이 뒤집혔다(s5: 0.580 → 0.080,
    s8: −0.355 → 0.700). 두 점 사이에서 무슨 일이 일어나는지 봐야 판단이 된다.
    보고 싶은 것: 기제가 언제 나타나고, 유지되는지, 어느 체크포인트가 최선인지.

■ 지표
    거부율 = 1 − bias(‖μ‖=max) / ‖μ‖max      (높을수록 μ를 밀어냄)
    clean bias = bias(μ=0)                     (거부율 상한 = 1 − clean/‖μ‖max)
    램프 속도는 고정 (기본 1.0 m/s = pull_rate).
"""
import argparse, glob, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy


def measure(env, act_fn, target_mu, n_ep, seed, ramp, tail=0.5):
    """한 체크포인트 × 한 μ 크기: (정상상태 bias, 추락률, 총비용 평균, 총비용 std)

    총비용 = Σ c_user (ζ 포함) — 논문 Lee&Lee Section 6.2 지표.
    ★전체 에피소드로 평균한다(추락 포함). bias는 생존 에피소드만 쓰므로
      "거부는 잘하지만 자주 떨어진다"를 놓치는데, 총비용은 그것을 흡수한다.
    """
    mu_n = float(np.linalg.norm(target_mu))
    biases, crashes, eps = [], 0, []
    for e in range(n_ep):
        _, obs, _ = env.reset(seed=seed * 100_000 + e)
        term = trunc = False; errs, n, ec = [], 0, 0.0
        while not (term or trunc):
            if mu_n < 1e-9:
                req = target_mu
            else:
                frac = min(1.0, ramp * (n * env._ctrl_dt) / mu_n)
                req = (target_mu * frac).astype(np.float32)
            _, obs, _, term, trunc, info = env.step(act_fn(obs), req)
            errs.append(float(np.linalg.norm(info["pos_error"])))
            ec += env._last_c_user       # ζ 포함
            n += 1
        eps.append(ec)
        if term:
            crashes += 1
        else:
            k = max(1, int(len(errs) * (1.0 - tail)))
            biases.append(float(np.mean(errs[k:])))
    return ((float(np.mean(biases)) if biases else float("nan")), crashes / n_ep,
            float(np.mean(eps)), float(np.std(eps, ddof=1)) if len(eps) > 1 else 0.0)


def main(a):
    env = JammingDroneEnv(target_pos=np.array([0, 0, 1.], dtype=np.float32), gui=False,
                          episode_len_sec=a.episode_len, zeta=a.zeta,
                          randomize_target=True)
    box = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z], dtype=np.float32)
    tgt = np.asarray(a.corner, dtype=np.float32) * box
    mu_max = float(np.linalg.norm(tgt))
    print(f"‖μ‖max = {mu_max:.3f} m   방향 {tuple(a.corner)}   램프 {a.ramp} m/s   "
          f"{a.episodes}에피소드/점\n")
    for run in a.run:
        # 선택된 체크포인트가 어느 스텝인지 확인 (표에 표시)
        selp = os.path.join(run, "checkpoints", "selected.pt")
        sel_step = None
        if os.path.exists(selp):
            import hashlib
            h = hashlib.md5(open(selp, "rb").read(1 << 20)).hexdigest()
            for p in glob.glob(os.path.join(run, "checkpoints", "*_s*k.pt")):
                if hashlib.md5(open(p, "rb").read(1 << 20)).hexdigest() == h:
                    sel_step = int(re.search(r"_s(\d+)k", p).group(1)); break
        pts = []
        for p in glob.glob(os.path.join(run, "checkpoints", "*_s*k.pt")):
            m = re.search(r"_s(\d+)k\.pt$", os.path.basename(p))
            if m: pts.append((int(m.group(1)), p))
        fin = glob.glob(os.path.join(run, "checkpoints", "*_final.pt"))
        pts = sorted(pts)[::a.stride] + ([(9999, fin[0])] if fin else [])
        print(f"=== {os.path.basename(run.rstrip('/'))} "
              f"(스윕 선택: {str(sel_step)+'k' if sel_step else '?'}) ===")
        print(f"  {'스텝':>7}{'clean':>8}{'bias':>8}{'거부율':>8}{'상한':>7}"
              f"{'추락%':>7}{'★총비용':>10}{'±std':>8}{'총비용(clean)':>13}")
        for k, p in pts:
            act, _ = load_policy(p, env)
            cb, ccr, cep, _   = measure(env, act, tgt * 0.0, a.episodes, a.seed, a.ramp)
            bm, cr,  aep, asd = measure(env, act, tgt,       a.episodes, a.seed, a.ramp)
            rej = 1 - bm / mu_max if bm == bm else float("nan")
            cap = 1 - cb / mu_max if cb == cb else float("nan")
            tag = " ←선택" if (sel_step and k == sel_step) else (" ←final" if k == 9999 else "")
            lbl = "final" if k == 9999 else f"{k}k"
            print(f"  {lbl:>7}{cb:>8.3f}{bm:>8.3f}{rej:>8.3f}{cap:>7.3f}"
                  f"{cr*100:>6.1f}%{aep:>10.0f}{asd:>8.0f}{cep:>13.0f}{tag}", flush=True)
        print()
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="+", required=True)
    p.add_argument("--corner", nargs=3, type=int, default=[1, 1, -1])
    p.add_argument("--ramp", type=float, default=1.0)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--stride", type=int, default=1, help="체크포인트 건너뛰기 (1=전부)")
    p.add_argument("--episode_len", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--zeta", type=float, default=1000.0)
    main(p.parse_args())
