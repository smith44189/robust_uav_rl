"""
Phase 2 비교군(baseline) 학습 스크립트: JammingDroneEnv 위에서 plain TD3 / DR-TD3.

■ 왜 이 두 baseline인가 (Phase2_평가설계_근거.md Section 2)
    - plain TD3 : 기만 없이(μ=0) 학습한 비강건 정책. "적대적 학습이 없으면
      어떻게 되는가"의 기준점 (Phase 1의 RDDPG vs TD3 비교와 동일 논리).
    - DR-TD3    : 학습된 적 없이, RandomSpoofer의 "무작위 기만" 하에서 학습한
      Domain Randomization 정책 (Tobin+ '17, Peng+ '18의 관측 교란판).
      "그냥 무작위 증강이면 충분한가?"라는 심사자 단골 질문에 대한 실증 답변
      (RARL(Pinto+ '17)의 canonical 비교 구조).
    예상 그림: 무작위 기만 평가에선 DR-TD3가 유리할 수 있으나, best-response
    공격 평가에서 적대적 학습((c) 본안)의 우위가 갈리는 "교차"가 핵심.

■ 학습 비용은 추종 비용 c_user만 사용
    본안의 게임 비용 c = c_user − η²‖μ‖²의 −η²‖μ‖² 항은 "적대자의 과도한
    기만을 억제"하는 게임 정규화 항인데, 여기의 μ는 학습하는 에이전트의 행동이
    아니므로(고정된 무작위 과정) 이 항은 의미가 없다. baseline은 순수하게
    자기 목적인 추종 비용 c_user(진짜 상태로 채점)를 최소화한다.

■ 공정성 규약 (본안 (a)/(b)/(c)와 동일 대우)
    - 과제: 동일한 목표 무작위화 환경.
    - warm-start: 각 방법이 "자기 계보"의 Phase 1 정책에서 출발 —
      본안은 Phase 1 RDDPG에서, baseline은 Phase 1 TD3에서.
    - actor_delay(크리틱 워밍업), 정책 기반 워밍업 수집: 동일 적용.
    - TD3 하이퍼파라미터: 본안의 TD3 백본과 동일.

사용법:
# plain TD3 (기만 없이 학습)
python train_phase2_td3.py --spoof none \
    --warmstart logs/phase1_td3/checkpoints/td3_final.pt

# DR-TD3 (무작위 기만 하에서 학습)
python train_phase2_td3.py --spoof random \
    --warmstart logs/phase1_td3/checkpoints/td3_final.pt
"""

import argparse
import os
import sys
import numpy as np
import torch

# robust_uav_rl 패키지를 임포트할 수 있도록 상위 폴더를 모듈 검색 경로에 추가.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robust_uav_rl.envs import JammingDroneEnv, RandomSpoofer
from robust_uav_rl.algos import TD3
from robust_uav_rl.utils.logger import Logger

# 본안 학습 스크립트의 환경 생성/평가 유틸을 그대로 재사용해 프로토콜 통일.
from robust_uav_rl.train_phase2 import make_env, evaluate


def main(args):
    # --- 로그/체크포인트 경로 준비 ---
    run_name = args.run_name or f"phase2_td3_{args.spoof}"   # 예: phase2_td3_random
    run_dir  = os.path.join(args.log_dir, run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    logger = Logger(run_dir)

    # --- 시드 고정 (본안과 동일 규약: numpy/torch/환경 셋 다) ---
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    target_pos = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    randomize  = not args.fixed_target

    # --- 환경 (본안과 동일 과제 — make_env 재사용) ---
    env      = make_env(target_pos, gui=args.gui, episode_len=args.episode_len,
                        randomize_target=randomize, zeta=args.zeta)
    env_eval = make_env(target_pos, gui=False,    episode_len=args.episode_len,
                        randomize_target=randomize, zeta=args.zeta)

    # 환경 RNG(목표 무작위화) 시드 주입 — 본안 train_phase2.py와 동일 규약.
    env.reset(seed=args.seed)
    env_eval.reset(seed=args.seed + 10_000)

    obs_dim  = env.observation_space.shape[0]   # 피조 관측 스택 52
    user_dim = 4

    # --- 학습 중 기만 소스 ---
    # plain: 항상 μ=0 (기만 자체가 없는 세상에서 학습).
    # DR   : RandomSpoofer — 물리 제약을 지키는 무작위 기만 궤적 (학습된 적 없음).
    spoofer = (RandomSpoofer(ctrl_freq=int(env.CTRL_FREQ))
               if args.spoof == "random" else None)

    def next_mu():
        """이번 스텝 학습용 기만 벡터."""
        if spoofer is None:
            return np.zeros(3, dtype=np.float32)
        return spoofer.step()

    # --- TD3 에이전트 (본안의 TD3 백본과 동일 하이퍼파라미터) ---
    agent = TD3(
        state_dim=obs_dim,          # baseline은 피조 관측 õ만 보고 학습·행동
        action_dim=user_dim,
        max_action=1.0,
        actor_delay=args.actor_delay,   # 크리틱 워밍업 (warm-start 보호)
        twin_reduce=args.twin_reduce,
    )

    if args.load:
        agent.load(args.load)
    elif args.warmstart:
        agent.warmstart_actor(args.warmstart)

    # ---- 워밍업: 버퍼 채우기 (본안과 동일 규약) ---------------------- #
    # warm-start 시 정책+노이즈로 수집 (무작위 RPM은 추락 데이터만 쌓임),
    # from-scratch 시 균등 무작위.
    use_policy_warmup = bool(args.warmstart or args.load)
    print(f"[warmup] Collecting {args.warmup_steps} steps "
          f"({'정책+노이즈' if use_policy_warmup else '균등 무작위'}) …")
    _, obs, _ = env.reset()
    if spoofer is not None:
        spoofer.reset()
    for _ in range(args.warmup_steps):
        if use_policy_warmup:
            u = agent.select_action(obs, add_noise=True)
        else:
            u = np.random.uniform(-1.0, 1.0, user_dim).astype(np.float32)
        _, next_obs, _, term, trunc, info = env.step(u, next_mu())
        # ★ 학습 비용은 게임 비용이 아닌 추종 비용 c_user (모듈 docstring 참조).
        agent.store(obs, u, env._last_c_user, next_obs, float(term))
        if term or trunc:
            _, obs, _ = env.reset()
            if spoofer is not None:
                spoofer.reset()
        else:
            obs = next_obs

    # ---- 본 학습 루프 ------------------------------------------------ #
    print(f"[train] TD3 baseline  spoof={args.spoof}  "
          f"목표={'무작위' if randomize else '고정'}  "
          f"{args.max_episodes} episodes")

    for ep in range(args.max_episodes):
        _, obs, _ = env.reset()
        if spoofer is not None:
            spoofer.reset()
        ep_cost = 0.0
        n_steps = 0
        done    = False

        while not done:
            u = agent.select_action(obs, add_noise=True)
            _, next_obs, _, term, trunc, info = env.step(u, next_mu())
            done = term or trunc

            cost = env._last_c_user   # 추종 비용만 (게임 항 제외)
            agent.store(obs, u, cost, next_obs, float(term))
            step_metrics = agent.train()
            logger.step(step_metrics)

            ep_cost += cost
            n_steps += 1
            obs = next_obs

        extra = {}

        # --- 주기적 평가 (본안과 동일한 evaluate() 재사용) ---
        # evaluate()는 select_user_action 인터페이스를 기대하므로 어댑터로 감싼다.
        if (ep + 1) % args.eval_freq == 0:
            class _Adapter:
                """TD3.select_action을 RDDPGAsym.select_user_action 규약에 맞춤."""
                def select_user_action(self, o, add_noise=False):
                    return agent.select_action(o, add_noise=add_noise)
            extra = evaluate(env_eval, _Adapter(), n_episodes=args.eval_episodes)
            print(f"  [eval]  ep={ep+1:5d}  "
                  f"기만: cost={extra['eval_track_cost']:+.2f} "
                  f"bias={extra['eval_bias']:.3f}m "
                  f"crash={extra['eval_crash_rate']*100:.0f}%  │  "
                  f"μ=0: cost={extra['eval_clean_cost']:+.2f} "
                  f"crash={extra['eval_clean_crash']*100:.0f}%")

        row = logger.episode_end(ep, ep_cost, n_steps,
                                 extra=extra if extra else None)

        if (ep + 1) % args.log_freq == 0:
            cl = row.get("mean_critic_loss", float("nan"))
            print(f"[train] ep={ep+1:5d}  steps={n_steps:4d}  "
                  f"cost={ep_cost:+8.2f}  critic={cl:.4f}")

        if (ep + 1) % args.save_freq == 0:
            agent.save(os.path.join(ckpt_dir, f"td3_ep{ep+1}.pt"))

    agent.save(os.path.join(ckpt_dir, "td3_final.pt"))
    logger.close()
    env.close()
    env_eval.close()
    print("[train] Done.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--spoof",         default="none", choices=["none", "random"],
                   help="학습 중 기만: none=plain TD3(비강건) / "
                        "random=DR-TD3(무작위 기만 augmentation)")
    p.add_argument("--run_name",      default=None,
                   help="로그 폴더 이름 (기본: phase2_td3_<spoof>)")
    p.add_argument("--log_dir",       default="logs")
    p.add_argument("--max_episodes",  type=int,   default=3000)
    p.add_argument("--warmup_steps",  type=int,   default=1000)
    p.add_argument("--eval_freq",     type=int,   default=100)
    p.add_argument("--eval_episodes", type=int,   default=5)
    p.add_argument("--save_freq",     type=int,   default=500)
    p.add_argument("--log_freq",      type=int,   default=10)
    p.add_argument("--episode_len",   type=float, default=8.0)
    p.add_argument("--gui",           action="store_true")
    p.add_argument("--fixed_target",  action="store_true",
                   help="목표 무작위화 끄기 (구 실험 재현용)")
    p.add_argument("--load",          default=None, help="이어서 학습할 체크포인트")
    # ★ 본안((a)/(b)/(c))과 반드시 같은 값을 써야 한다. ζ는 "추락이 생존보다 싼가"를
    #   결정하는 임계값이므로(Phase3_결과정리.md §3) 비용 함수 자체를 바꾼다.
    #   ζ가 다른 모델은 같은 표에 올려 비교할 수 없다.
    p.add_argument("--zeta",          type=float, default=None,
                   help="추락 페널티 ζ (기본 None=환경 기본값 10000)")
    p.add_argument("--warmstart",     default=None,
                   help="Phase 1 TD3 체크포인트 — 액터만 이식해 초기화")
    p.add_argument("--twin_reduce",   default="min", choices=["min", "none"],
                   help="min=표준 TD3(clipped double-Q) / none=단일 Q. "
                        "본안이 단일 Q이므로 축약을 맞춘 대조군이 필요할 때 none 사용")
    p.add_argument("--seed",          type=int, default=0,
                   help="학습 시드 (numpy/torch/환경 목표무작위화 모두 고정)")
    p.add_argument("--actor_delay",   type=int, default=20000,
                   help="크리틱 워밍업 스텝 수 (본안과 동일 규약)")
    main(p.parse_args())
