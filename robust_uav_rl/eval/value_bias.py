"""
Critic 가치 추정 편향(value estimation bias) 측정 — Phase 3의 핵심 지표 ①.

■ 무엇을 재는가
    critic은 "지금 이 상태에서 앞으로 총 얼마의 비용이 들 것"이라는 예측기다.
    실제로 끝까지 굴려서 진짜 얼마가 들었는지 세고, 예측값과 비교한다.

        예측값  Q_φ(x_t, õ_t, u_t, μ_t)          ← critic 신경망 호출
        실제값  G_t = c_t + γc_{t+1} + γ²c_{t+2} + …   ← 굴려서 누적

        편향 = mean(Q − G)
          음수 → 비용을 실제보다 싸게 봄 = 과소추정 = 낙관 (비용 문제의 병리)
          양수 → 비용을 실제보다 비싸게 봄 = 과대추정 = 보수적

    매 스텝마다 (예측, 실제) 한 쌍이 나온다. 240스텝 에피소드면 240쌍.

■ 반드시 지켜야 할 세 가지 (틀리면 측정이 통째로 무의미)
    ① 게임 비용을 쓸 것.
       critic이 학습한 건 c = c_track − η²‖μ‖² (env.step()의 반환값 cost)이지,
       평가용 추종 비용 c_track(env._last_c_user)이 아니다.
    ② 종료 방식에 따라 꼬리를 다르게.
       - 추락(term)   → 거기서 진짜 끝. 꼬리 = 0
       - 시간초과(trunc) → 학습 때도 부트스트랩했으므로(코드가 done=float(term)만
         사용) 측정도 동일하게 꼬리에 min(Q1,Q2)를 붙인다. 안 맞추면 시간초과
         에피소드에서 실제값이 과소평가돼 "critic이 과대추정한다"는 가짜 결론이 난다.
    ③ 어느 Q인지 구분.
       Q1, Q2, min(Q1,Q2)를 따로 보고한다. 학습 타깃에 쓰인 건 min이므로,
       "min이 개별 critic 대비 편향을 얼마나 더 키우는가"가 min/max 논점의 답이 된다.

■ 공격 조건
    clean / random / drift / learned(공동학습 적대자, 분포 내) / br(worst-case)
    critic은 learned 조건에서 학습됐으므로 그게 in-distribution 정확도,
    나머지는 일반화 정확도를 본다.

사용 예:
    python eval/value_bias.py \
        --policy logs/phase2_both_slowadv/checkpoints/selected.pt \
        --br     logs/br_both/checkpoints/br_final.pt \
        --episodes 50
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch

# eval/ 는 패키지보다 한 단계 더 깊으므로 dirname 세 번으로 패키지 부모를 추가.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import JammingDroneEnv, RandomSpoofer, SlowDriftSpoofer
from robust_uav_rl.algos import RDDPGAsym


# ------------------------------------------------------------------ #
# 로딩 / 텐서 헬퍼
# ------------------------------------------------------------------ #

def load_agent(ckpt_path: str, env, freeze_user: bool = False):
    """체크포인트에서 RDDPGAsym을 복원 (critic_mode 자동 감지)."""
    dim = env.observation_space.shape[0]
    adv_max = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z],
                       dtype=np.float32)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    mode = RDDPGAsym.ckpt_critic_mode(ckpt)
    # 학습에 쓰인 쌍둥이 축약도 복원 — "none"이면 Q2는 학습되지 않았으므로
    # min(Q1,Q2)를 보고하면 학습 안 된 네트워크를 섞는 오해가 된다.
    twin = str(ckpt.get("twin_reduce", "min"))
    agent = RDDPGAsym(state_dim=dim, obs_dim=dim, user_dim=4, adv_dim=3,
                      adv_max_action=adv_max, critic_mode=mode, twin_reduce=twin,
                      freeze_user=freeze_user, device="cpu",
                      # 확률적(가우시안) 적대자면 마지막 층 출력이 2×adv_dim 이라
                      # 같은 구조로 만들지 않으면 load()가 shape mismatch 로 실패한다.
                      adv_stochastic=RDDPGAsym.ckpt_adv_stochastic(ckpt),
                      adv_episode_z=RDDPGAsym.ckpt_adv_episode_z(ckpt))
    agent.load(ckpt_path)
    return agent


def critic_input(agent, state_t: torch.Tensor, obs_t: torch.Tensor) -> torch.Tensor:
    """critic_mode에 따라 critic 입력을 구성 — 학습 때(train())과 완전히 동일 규약."""
    if agent.critic_mode == "both":
        return torch.cat([state_t, obs_t], dim=-1)
    if agent.critic_mode == "true":
        return state_t
    return obs_t


def T2(x) -> torch.Tensor:
    """(N, dim) 배열 → float32 텐서."""
    return torch.as_tensor(np.asarray(x, dtype=np.float32))


def T1(x) -> torch.Tensor:
    """(dim,) 배열 → (1, dim) 배치 텐서."""
    return torch.as_tensor(np.asarray(x, dtype=np.float32)).unsqueeze(0)


# ------------------------------------------------------------------ #
# 측정 본체
# ------------------------------------------------------------------ #

def measure(env, agent, attack_kind: str, n_episodes: int, seed: int,
            br_agent=None, drift_rate: float = 1.0):
    """
    한 공격 조건에서 (예측 Q, 실제 G) 쌍을 모은다.

    반환: dict(q1, q2, qmin, G  — 각각 (총스텝수,) 배열,
               tail_frac, crash_rate, n_pairs)
    """
    rng = np.random.RandomState(seed)
    cf = int(env.CTRL_FREQ)
    spoofer = {
        "random": RandomSpoofer(ctrl_freq=cf, rng=rng),
        "drift":  SlowDriftSpoofer(ctrl_freq=cf, rng=rng, drift_rate=drift_rate),
    }.get(attack_kind)
    gamma = agent.gamma
    reduce_kind = agent.twin_reduce

    def pick_mu(state):
        """공격 조건별 왜곡 벡터 생성 (evaluation_matrix.py와 동일 규약)."""
        if attack_kind == "clean":
            return np.zeros(3, dtype=np.float32)
        if attack_kind == "br":
            return br_agent.select_adv_action(state, add_noise=False)
        if attack_kind == "learned":
            # 이 정책과 공동 학습된 자기 적대자 (critic 입장에선 분포 내 조건)
            return agent.select_adv_action(state, add_noise=False)
        return spoofer.step()

    q1_all, q2_all, g_all = [], [], []
    td_all, spread_all, horizons = [], [], []   # 진단용 (TD 오차 / 쌍둥이 간격 / 지평)
    tail_fracs, crashes = [], 0

    for ep_i in range(n_episodes):
        # ★ 조건(clean/random/drift/learned)끼리 같은 과제 시퀀스를 겪도록 고정.
        state, obs, _ = env.reset(seed=seed * 100_000 + ep_i)
        if spoofer is not None:
            spoofer.reset()

        # --- 에피소드 롤아웃하며 (상태, 관측, 행동, 비용) 기록 ---
        S, O, U, M, C = [], [], [], [], []
        term = trunc = False
        while not (term or trunc):
            u  = agent.select_user_action(obs, add_noise=False)   # 결정론 (배포 조건)
            mu = pick_mu(state)
            S.append(state); O.append(obs); U.append(u)
            state, obs, cost, term, trunc, info = env.step(u, mu)
            # ★ 함정①: 게임 비용(step 반환값)을 쓴다. 추종 비용이 아니다.
            C.append(cost)
            # ★ 실제 적용된 μ (환경의 크기·rate 제약 통과 후) — 학습 때 버퍼에
            #   저장한 값과 동일해야 critic 입력이 일관된다.
            M.append(np.array(info["mu"], dtype=np.float32))

        Tlen = len(C)
        if Tlen == 0:
            continue

        # --- ★ 함정②: 꼬리 처리 (종료 방식에 따라 다름) ---
        if term:
            tail = 0.0            # 추락 → 거기서 진짜 끝
            crashes += 1
        else:
            # 시간초과 → 학습 타깃과 동일하게 min(Q1,Q2)로 부트스트랩
            u_T, mu_T = agent.select_user_action(obs, add_noise=False), pick_mu(state)
            with torch.no_grad():
                ci = critic_input(agent, T1(state), T1(obs))
                q1_T, q2_T = agent.critic(ci, T1(u_T), T1(mu_T))
                tail = float(q1_T if reduce_kind == 'none' else
                             (torch.min(q1_T, q2_T) if reduce_kind == 'min'
                              else torch.max(q1_T, q2_T)))

        # --- 실제값 G_t: 뒤에서부터 한 줄 재귀 ---
        G = np.zeros(Tlen, dtype=np.float64)
        acc = tail
        for t in range(Tlen - 1, -1, -1):
            acc = C[t] + gamma * acc
            G[t] = acc

        # G[0] 중 부트스트랩 꼬리가 차지하는 비중 (해석 시 참고용)
        if abs(G[0]) > 1e-9:
            tail_fracs.append(abs(gamma ** Tlen * tail) / abs(G[0]))

        # --- 예측값: 기록해 둔 전이를 critic에 한 번에 통과 ---
        with torch.no_grad():
            ci = critic_input(agent, T2(S), T2(O))
            q1, q2 = agent.critic(ci, T2(U), T2(M))
        q1 = q1.squeeze(-1).numpy().astype(np.float64)
        q2 = q2.squeeze(-1).numpy().astype(np.float64)
        qm = (q1 if reduce_kind == 'none' else
              (np.minimum(q1, q2) if reduce_kind == 'min' else np.maximum(q1, q2)))
        q1_all.append(q1); q2_all.append(q2); g_all.append(G)

        # --- 진단 ①: 1스텝 TD 오차 δ_t = Q_t − (c_t + γ·Q_{t+1}) ---
        #   편향은 수학적으로 Σγ^k·δ_k 와 정확히 같다. 즉 "한 스텝에 얼마씩
        #   틀리는가"가 지평만큼 누적된 결과가 편향이다. (검증 완료)
        nxt = np.concatenate([qm[1:], [tail]])
        td_all.append(qm - (np.asarray(C, dtype=np.float64) + gamma * nxt))
        # --- 진단 ②: 쌍둥이 간격 — min 연산이 매 백업마다 깎아내리는 양 ---
        spread_all.append(np.abs(q1 - q2) / 2.0)
        horizons.append(Tlen)

    q1 = np.concatenate(q1_all); q2 = np.concatenate(q2_all)
    G  = np.concatenate(g_all)
    Tm = float(np.mean(horizons))
    return {
        "q1": q1, "q2": q2, "G": G,
        "qmin": (q1 if reduce_kind == "none" else
                 (np.minimum(q1, q2) if reduce_kind == "min" else np.maximum(q1, q2))),
        "td_err": float(np.mean(np.concatenate(td_all))),      # 평균 1스텝 TD 오차
        "spread": float(np.mean(np.concatenate(spread_all))),  # 평균 쌍둥이 간격/2
        "eff_horizon": float((1 - gamma ** Tm) / (1 - gamma)), # 유효 지평 Σγ^k
        "tail_frac": float(np.mean(tail_fracs)) if tail_fracs else 0.0,
        "crash_rate": crashes / n_episodes,
        "n_pairs": len(G),
    }


def stats(q: np.ndarray, G: np.ndarray) -> dict:
    """편향 통계. bias<0 이면 비용 과소추정(낙관)."""
    d = q - G
    scale = np.mean(np.abs(G)) + 1e-9
    return {
        "bias":     float(np.mean(d)),          # 부호 있는 평균 편향 (핵심)
        "bias_pct": float(np.mean(d) / scale * 100),   # 상대 편향 [%]
        "mae":      float(np.mean(np.abs(d))),  # 방향 무관 정확도
        "std":      float(np.std(d)),
        "corr":     float(np.corrcoef(q, G)[0, 1]) if len(G) > 2 else float("nan"),
    }


# ------------------------------------------------------------------ #

def main(args):
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
                          episode_len_sec=args.episode_len,
                          eta=args.eta, zeta=args.zeta,
                          randomize_target=not args.fixed_target)

    agent = load_agent(args.policy, env)
    br_agent = load_agent(args.br, env, freeze_user=True) if args.br else None

    conditions = ["clean", "random", "drift", "learned"]
    if br_agent is not None:
        conditions.append("br")

    print(f"\n정책: {args.policy}  (critic_mode={agent.critic_mode}, γ={agent.gamma})")
    print(f"조건별 {args.episodes} 에피소드 · drift_rate={args.drift_rate} m/s\n")

    rows, results = [], {}
    for cond in conditions:
        r = measure(env, agent, cond, args.episodes, args.seed,
                    br_agent=br_agent, drift_rate=args.drift_rate)
        results[cond] = r
        print(f"── {cond}  (쌍 {r['n_pairs']:,}개 · 추락률 {r['crash_rate']*100:.0f}% · "
              f"부트스트랩 꼬리 비중 {r['tail_frac']*100:.1f}%)")
        print(f"   {'대상':<12}{'편향':>10}{'상대':>9}{'MAE':>10}{'상관':>8}")
        if agent.twin_reduce == "none":
            targets = [("Q1 (단일critic)", "q1")]      # Q2는 미학습 → 보고 제외
        else:
            targets = [("Q1", "q1"), ("Q2", "q2"),
                       (f"{agent.twin_reduce}(Q1,Q2)", "qmin")]
        for label, key in targets:
            s = stats(r[key], r["G"])
            mark = ("  ← 학습에 사용"
                    if (key == "qmin" or agent.twin_reduce == "none") else "")
            print(f"   {label:<12}{s['bias']:>+10.1f}{s['bias_pct']:>8.1f}%"
                  f"{s['mae']:>10.1f}{s['corr']:>8.3f}{mark}")
            rows.append({"attack": cond, "target": label, **s,
                         "n_pairs": r["n_pairs"], "crash_rate": r["crash_rate"]})
        # --- min/max 논점의 정량 증거 ---
        # 매 Bellman 백업에서 target = c + γ·min(Q1',Q2') 는 평균 대비 '쌍둥이
        # 간격/2' 만큼 아래로 당겨진다. 이 하향 압력이 유효지평만큼 누적되면
        # 관측된 편향과 같은 크기가 되는지 확인한다.
        print(f"   [진단] 1스텝 TD 오차={r['td_err']:+.2f} · 유효지평={r['eff_horizon']:.0f}"
              f" → 누적 예상 {r['td_err'] * r['eff_horizon']:+.0f}"
              f"  (실측 편향 {stats(r['qmin'], r['G'])['bias']:+.0f})")
        if agent.twin_reduce != "none":
            print(f"   [진단] 쌍둥이 간격/2 = {r['spread']:.2f}"
              f" → min이 매 백업마다 이만큼 하향;"
              f" 지평 누적 시 {-r['spread'] * r['eff_horizon']:+.0f}\n")

    env.close()

    # ---- CSV 저장 ----
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[bias] CSV 저장 → {args.out}")

    # ---- 산점도 (예측 vs 실제) ----
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(conditions)
        fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.6), dpi=150)
        if n == 1:
            axes = [axes]
        for ax, cond in zip(axes, conditions):
            r = results[cond]
            # 점이 너무 많으면 표본 추출 (그림 용량·가독성)
            idx = np.random.RandomState(0).choice(
                len(r["G"]), size=min(3000, len(r["G"])), replace=False)
            g, q = r["G"][idx], r["qmin"][idx]
            lo = float(min(g.min(), q.min())); hi = float(max(g.max(), q.max()))
            ax.scatter(g, q, s=4, alpha=0.25, color="#2a78d6", edgecolors="none")
            ax.plot([lo, hi], [lo, hi], color="#e34948", lw=1.5, ls="--")  # y=x
            ax.set_title(cond, fontsize=11)
            ax.set_xlabel("actual  G");
            if ax is axes[0]:
                # 실제 학습에 쓰인 축약을 라벨에 반영 (단일 critic이면 Q1).
                ax.set_ylabel("predicted  " + ("Q1" if agent.twin_reduce == "none"
                                               else f"{agent.twin_reduce}(Q1,Q2)"))
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
        # 제목은 영문으로 — matplotlib 기본 폰트에 한글 글리프가 없어 깨진다.
        fig.suptitle("Predicted vs actual discounted cost   "
                     "(below the dashed line = underestimating cost)", fontsize=12)
        fig.tight_layout()
        p = os.path.splitext(args.out)[0] + "_scatter.png"
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print(f"[bias] 산점도 저장 → {p}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, help="측정할 정책 체크포인트")
    p.add_argument("--br", default=None, help="worst-case 조건용 BR 공격자 (선택)")
    p.add_argument("--episodes",    type=int,   default=50)
    p.add_argument("--episode_len", type=float, default=8.0)
    p.add_argument("--eta",         type=float, default=10.0,
                   help="환경의 η — ★학습 때와 같아야 게임 비용이 일치한다. "
                        "논문 Table A.3 값 10이 기본. η=2로 학습한 구 모델을 "
                        "측정할 때는 --eta 2 를 명시할 것")
    p.add_argument("--zeta",        type=float, default=None,
                   help="추락 페널티 ζ (미지정=환경 기본 10000). ★Phase 2 모델은 1000★")
    p.add_argument("--drift_rate",  type=float, default=1.0)
    p.add_argument("--seed",        type=int,   default=0)
    p.add_argument("--fixed_target", action="store_true")
    p.add_argument("--plot", action="store_true", default=True)
    p.add_argument("--out", default="eval_results/value_bias.csv")
    main(p.parse_args())
