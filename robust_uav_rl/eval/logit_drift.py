"""
적대자 액터의 tanh 포화가 "파라미터 표류" 때문인지 검증한다.

■ 가설 (2026-08-19)
    동시(simultaneous) GDA는 안장점 문제에서 나선형으로 발산한다
    (J=xy, α=0.1: 2000스텝에 ‖(x,y)‖ 1.41 → 29,789. 교대는 1.37~1.41 유계).
    우리 적대자 출력은 tanh(·)×pull_rate 로 하드 유계이므로 파라미터가 표류해도
    행동은 발산할 수 없다 — 대신 **tanh가 포화**한다.
    실측 μ̇ 포화율이 93~99%이고, 학습된 적대자의 J가 5점 격자 최선에 12~36%
    미달한다(eval/adv_J.py). 포화된 bang-bang 정책은 중간 크기 ‖μ‖를 낼 수
    없으므로 두 관측이 하나의 원인을 가리킬 수 있다.

■ 측정 (재학습 없음)
    ① 가중치 노름 — 상태와 무관한 순수 파라미터 지표.
       표류하면 학습 스텝에 대해 단조 증가해야 한다.
    ② tanh 직전 로짓 |z| — 고정된 상태 집합에서 평가.
       |z|>2 면 tanh(2)=0.964로 사실상 포화, |z|>3 이면 0.995.
    ③ 사용자 액터에도 같은 것을 재서 **대조**한다. 적대자만 표류하면
       "최대화자 쪽의 문제"이고, 둘 다면 일반적 현상이다.

■ 상태 집합을 고정하는 이유
    체크포인트마다 피해자가 달라 상태 분포가 다르다. 같은 상태에서 재야
    "함수가 어떻게 변했는가"를 비교할 수 있다. 기준 체크포인트(--ref)의
    롤아웃에서 (x, μ)를 모아 전 체크포인트에 같이 먹인다.

사용 예:
    python eval/logit_drift.py --run logs/dr_rddpg_s1 \
        --steps 200 500 1000 1500 2000 --zeta 1000 --episode_len 20
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.algos.rddpg_asym import RDDPGAsym
from robust_uav_rl.eval.evaluation_matrix import load_policy, load_br_attacker
from robust_uav_rl.eval.meta import ckpt_label, env_desc, print_header


def build_agent(ckpt_path, env):
    """체크포인트에서 RDDPGAsym을 복원한다 (load_br_attacker와 같은 규약)."""
    dim = env.observation_space.shape[0]
    box = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z], dtype=np.float32)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    mode  = RDDPGAsym.ckpt_critic_mode(ckpt)
    amode = RDDPGAsym.ckpt_adv_action_mode(ckpt)
    a_max = (np.full(3, env._pull_rate, dtype=np.float32)
             if amode == "velocity" else box)
    agent = RDDPGAsym(state_dim=dim, obs_dim=dim, user_dim=4, adv_dim=3,
                      adv_max_action=a_max, critic_mode=mode, freeze_user=True,
                      device="cpu", adv_action_mode=amode,
                      dt=env._ctrl_dt, mu_box=box,
                      # 확률적(가우시안) 적대자면 마지막 층 출력이 2×adv_dim 이라
                      # 같은 구조로 만들지 않으면 load()가 shape mismatch 로 실패한다.
                      adv_stochastic=RDDPGAsym.ckpt_adv_stochastic(ckpt),
                      adv_episode_z=RDDPGAsym.ckpt_adv_episode_z(ckpt))
    agent.load(ckpt_path)
    return agent, amode


def collect_states(env, ckpt_path, n_episodes, seed):
    """기준 체크포인트로 굴려 (적대자 입력, 액터 입력) 쌍을 모은다."""
    act_fn, _ = load_policy(ckpt_path, env)
    adv_fn    = load_br_attacker(ckpt_path, env)
    advs, obss = [], []
    for ep_i in range(n_episodes):
        state, obs, _ = env.reset(seed=seed * 100_000 + ep_i)
        term = trunc = False
        while not (term or trunc):
            # 적대자 입력은 [x, 현재 μ] (velocity 모드)
            advs.append(np.concatenate([state, env._mu.copy()]))
            obss.append(obs.copy())
            state, obs, _, term, trunc, _ = env.step(act_fn(obs), adv_fn(state))
    return np.asarray(advs, dtype=np.float32), np.asarray(obss, dtype=np.float32)


def logits_of(actor, X):
    """tanh 직전 로짓 z. Actor.net의 마지막 Tanh만 떼고 통과시킨다."""
    with torch.no_grad():
        return actor.net[:-1](torch.from_numpy(X)).numpy()


def wnorm(net):
    """가중치 L2 노름 (bias 제외 — 스케일 표류를 보려면 가중치가 지표)."""
    with torch.no_grad():
        return float(np.sqrt(sum(float((p ** 2).sum())
                                 for n, p in net.named_parameters() if "weight" in n)))


def main(args):
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
                          episode_len_sec=args.episode_len, zeta=args.zeta,
                          randomize_target=True, adv_action_mode="velocity")

    ck = lambda s: os.path.join(args.run, "checkpoints",
                                "rddpg_asym_final.pt" if s == "final"
                                else f"rddpg_asym_s{s}k.pt")
    ref = ck(args.ref)
    Xa, Xo = collect_states(env, ref, args.episodes, args.seed)
    print_header("eval/logit_drift.py", [
        ("런", f"{args.run}"),
        ("체크포인트", "★원시 스텝 파일★ " + ", ".join(
            f"{s}k" if s != "final" else "final" for s in args.steps)
            + "  (selected.pt를 쓰지 않으므로 선택 기준과 무관)"),
        ("상태 표본", f"{ckpt_label(ref)} 로 {args.episodes} 에피소드 굴려 "
                      f"{len(Xa):,}개 수집 → 전 시점에 동일 투입"),
        ("공격", "공동학습 적대자 (상태 수집용일 뿐 — 지표는 공격 조건과 무관)"),
        ("표본", f"seed 블록 {args.seed}"),
        ("환경", env_desc(env)),
        ("대조", "같은 체크포인트 안에서 ★적대자 vs 사용자★"),
    ])

    # ★포화의 두 가지 결과를 함께 잰다:
    #   (1) 그래디언트 감쇠 — 액터 갱신은 ∇_θ π = (1−tanh²z)·∇_θ z 로 흐른다.
    #       |z|=4면 1−tanh²=0.0013 → 실효 학습률이 명목의 0.13%.
    #       ★이것이 "방향은 맞는데 끝까지 못 간다"의 가장 직접적 후보다.
    #   (2) 탐험 손실 — 노이즈는 tanh 뒤(행동 공간)에 σ·max_action으로 더해지고
    #       ±max_action으로 클리핑된다. 출력이 이미 ±1이면 밖으로 나가는 절반이
    #       잘려 **한쪽으로만** 탐험한다. 완전 포화 시 실효 std는 명목의 58%.
    def grad_factor(z):
        return float((1.0 - np.tanh(z) ** 2).mean())

    def eff_explore(actor, X, sigma, amax, n_draw=8):
        """노이즈+클리핑을 통과한 실효 탐험 std (축 평균). 명목은 sigma·amax."""
        with torch.no_grad():
            a = actor(torch.from_numpy(X)).numpy()
        draws = np.stack([np.clip(a + np.random.normal(0, sigma, a.shape) * amax,
                                  -amax, amax) for _ in range(n_draw)])
        return float(draws.std(axis=0).mean())

    print(f"  {'스텝':>6}│{'|z|':>7}{'>2':>6}{'1−tanh²':>9}{'실효탐험':>9}{'W노름':>7}"
          f" │{'|z|':>7}{'>2':>6}{'1−tanh²':>9}{'실효탐험':>9}{'W노름':>7}")
    print(f"  {'':>6}│{'──── 적대자 (명목 탐험 0.200 m/s) ────':^38}"
          f" │{'──── 사용자 (명목 0.200) ────':^38}")
    print('  ' + '-' * 84)
    for s in args.steps:
        path = ck(s)
        if not os.path.exists(path):
            print(f"  {str(s):>6}  (없음)")
            continue
        agent, amode = build_agent(path, env)
        za = logits_of(agent.adv_actor,  Xa)
        zo = logits_of(agent.user_actor, Xo)
        ea = eff_explore(agent.adv_actor,  Xa, agent.sigma, agent.adv_max_np)
        eo = eff_explore(agent.user_actor, Xo, agent.sigma, agent.user_max_action)
        f = lambda z, t: float((np.abs(z) > t).mean()) * 100
        print(f"  {str(s):>6}│{np.abs(za).mean():>7.2f}{f(za,2):>5.0f}%"
              f"{grad_factor(za):>9.4f}{ea:>9.3f}{wnorm(agent.adv_actor.net):>7.1f}"
              f" │{np.abs(zo).mean():>7.2f}{f(zo,2):>5.0f}%"
              f"{grad_factor(zo):>9.4f}{eo:>9.3f}{wnorm(agent.user_actor.net):>7.1f}")
    env.close()
    print("\n  |z|      tanh 직전 로짓의 평균 절댓값 (tanh(2)=0.964, tanh(3)=0.995)")
    print("  >2       그 임계를 넘는 출력 성분 비율 = 사실상 포화")
    print("  1−tanh²  ★액터 그래디언트가 통과하는 배율. 실효 학습률 = lr × 이 값")
    print("  실효탐험  노이즈+클리핑 후 실제 행동 std [m/s]. 명목 σ×max = 0.200")
    print("  W노름     가중치 L2 노름 (파라미터 표류 지표)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="예: logs/dr_rddpg_s1")
    p.add_argument("--steps", nargs="+",
                   default=["200", "500", "1000", "1500", "2000", "final"],
                   help="체크포인트 스텝(천 단위) 또는 final")
    p.add_argument("--ref", default="final", help="상태 집합을 모을 기준 체크포인트")
    p.add_argument("--episodes",    type=int,   default=10)
    p.add_argument("--episode_len", type=float, default=20.0)
    p.add_argument("--seed",        type=int,   default=9)
    p.add_argument("--zeta",        type=float, default=1000.0)
    main(p.parse_args())
