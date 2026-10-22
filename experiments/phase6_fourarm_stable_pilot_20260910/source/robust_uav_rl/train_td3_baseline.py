"""
Plain TD3 baseline 학습 스크립트 (RDDPG 강건성 비교군).

train_phase1.py(RDDPG)와 최대한 대칭 구조. 핵심 차이:
    - 적대자 없음. 학습 중 외력 w = 0 으로 고정해서 step()에 전달.
    - 따라서 TD3는 "교란을 한 번도 겪지 않고" 학습한다. 이후 평가에서
      처음 보는 무작위 외란에 노출시켜 RDDPG와 강건성을 비교한다.

부트스트랩 마스크(중요): 추락(terminated)일 때만 미래가치를 끊고,
시간초과(truncated)는 미래가치를 유지한다(TD3 표준 관행).
"""

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robust_uav_rl.envs import AdversarialDroneEnv
from robust_uav_rl.algos import TD3
from robust_uav_rl.utils.logger import Logger

ZERO_W = np.zeros(3, dtype=np.float32)   # 학습 중 적대자 외력 = 0


def make_env(target_pos, adv_max, gui=False, episode_len=8.0):
    return AdversarialDroneEnv(target_pos=target_pos, gui=gui,
                               episode_len_sec=episode_len, adv_max=adv_max)


def evaluate(env_eval, agent, n_episodes: int = 5) -> float:
    """
    강건성 평가 — 논문 방식(매 스텝 [-adv_max, adv_max] 무작위 외력).
    TD3는 학습 중 교란을 못 봤으므로, 이 평가가 곧 "일반화된 강건성" 측정이다.
    """
    adv_scale = env_eval._adv_max
    total = 0.0
    for _ in range(n_episodes):
        obs, _ = env_eval.reset()
        ep_cost, done = 0.0, False
        while not done:
            u = agent.select_action(obs, add_noise=False)
            w = np.random.uniform(-adv_scale, adv_scale, size=3).astype(np.float32)
            obs, cost, term, trunc, _ = env_eval.step(u, w)
            ep_cost += cost
            done = term or trunc
        total += ep_cost
    return total / n_episodes


def main(args):
    run_dir  = os.path.join(args.log_dir, args.run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    logger = Logger(run_dir)
    target_pos = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # 학습 환경: 적대자를 안 쓰므로 adv_max는 사실상 무의미하지만, 형식상 0으로.
    env = make_env(target_pos, adv_max=0.0, gui=args.gui, episode_len=args.episode_len)
    # 평가 환경: 무작위 외란 크기 = 논문 극한값 0.2.
    env_eval = make_env(target_pos, adv_max=AdversarialDroneEnv.ADV_MAX_EVAL,
                        gui=False, episode_len=args.episode_len)

    obs_dim, action_dim = env.observation_space.shape[0], 4
    agent = TD3(state_dim=obs_dim, action_dim=action_dim, max_action=1.0)

    if args.load:
        agent.load(args.load)

    # ---- 워밍업 ---- #
    print(f"[warmup] Collecting {args.warmup_steps} random steps …")
    obs, _ = env.reset()
    for _ in range(args.warmup_steps):
        u = np.random.uniform(-1.0, 1.0, action_dim).astype(np.float32)
        next_obs, cost, term, trunc, _ = env.step(u, ZERO_W)
        agent.store(obs, u, cost, next_obs, float(term))   # 부트스트랩: term만
        obs = env.reset()[0] if (term or trunc) else next_obs

    # ---- 본 학습 루프 ---- #
    print(f"[train-TD3] {args.max_episodes} episodes, "
          f"eval every {args.eval_freq}, save every {args.save_freq}")
    for ep in range(args.max_episodes):
        obs, _ = env.reset()
        ep_cost, n_steps, done = 0.0, 0, False
        while not done:
            u = agent.select_action(obs, add_noise=True)
            next_obs, cost, term, trunc, _ = env.step(u, ZERO_W)
            done = term or trunc
            # 저장: 추락(term)일 때만 부트스트랩 차단. 시간초과(trunc)는 유지.
            agent.store(obs, u, cost, next_obs, float(term))
            m = agent.train()
            if m:
                logger.step(m)
            ep_cost += cost
            n_steps  += 1
            obs = next_obs

        extra = {}
        if (ep + 1) % args.eval_freq == 0:
            extra["eval_cost"] = evaluate(env_eval, agent, args.eval_episodes)
            print(f"  [eval]  ep={ep+1:5d}  eval_cost={extra['eval_cost']:+.2f}")

        row = logger.episode_end(ep, ep_cost, n_steps, extra=extra if extra else None)

        if (ep + 1) % args.log_freq == 0:
            print(f"[TD3] ep={ep+1:5d}  steps={n_steps:4d}  cost={ep_cost:+8.2f}  "
                  f"critic={row.get('mean_critic_loss', float('nan')):.4f}  "
                  f"actor={row.get('mean_actor_loss', float('nan')):.4f}")

        if (ep + 1) % args.save_freq == 0:
            agent.save(os.path.join(ckpt_dir, f"td3_ep{ep+1}.pt"))

    agent.save(os.path.join(ckpt_dir, "td3_final.pt"))
    logger.close(); env.close(); env_eval.close()
    print("[train-TD3] Done.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run_name",      default="phase1_td3")
    p.add_argument("--log_dir",       default="logs")
    p.add_argument("--max_episodes",  type=int,   default=3000)
    p.add_argument("--warmup_steps",  type=int,   default=1000)
    p.add_argument("--eval_freq",     type=int,   default=50)
    p.add_argument("--eval_episodes", type=int,   default=5)
    p.add_argument("--save_freq",     type=int,   default=500)
    p.add_argument("--log_freq",      type=int,   default=10)
    p.add_argument("--episode_len",   type=float, default=8.0)
    p.add_argument("--gui",           action="store_true")
    p.add_argument("--load",          default=None)
    main(p.parse_args())
