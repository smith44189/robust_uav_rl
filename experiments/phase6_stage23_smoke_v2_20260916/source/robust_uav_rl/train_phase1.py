"""
Phase 1 학습 스크립트: AdversarialDroneEnv 위에서 RDDPG를 학습한다.

전체 흐름:
    1) 환경/에이전트/로거 생성
    2) 워밍업: 무작위 행동으로 리플레이 버퍼를 어느 정도 채움
    3) 에피소드 루프: 행동 선택 → 환경 진행 → 경험 저장 → 학습 → 로깅
    4) 주기적으로 평가(eval)와 체크포인트 저장

사용법
-----
# 기본 실행
python train_phase1.py

# GUI 표시 (느림 — 디버깅용)
python train_phase1.py --gui

# 체크포인트에서 이어서 학습
python train_phase1.py --load logs/phase1_rddpg/checkpoints/rddpg_ep500.pt
"""

import argparse
import os
import sys
import numpy as np

# 이 스크립트를 robust_uav_rl/ 폴더 안에서 직접 실행할 때도 `robust_uav_rl`
# 패키지를 임포트할 수 있도록, 상위 폴더를 모듈 검색 경로에 추가한다.
# (안 하면 폴더 안에서 실행 시 ModuleNotFoundError 발생)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robust_uav_rl.envs import AdversarialDroneEnv
from robust_uav_rl.algos import RDDPG
from robust_uav_rl.utils.logger import Logger


# ------------------------------------------------------------------ #

def make_env(target_pos, adv_max, gui=False, episode_len=8.0):
    """환경 생성 헬퍼. 학습용/평가용 환경을 같은 방식으로 만들기 위함."""
    return AdversarialDroneEnv(
        target_pos=target_pos,
        gui=gui,
        episode_len_sec=episode_len,
        adv_max=adv_max,           # 학습은 0.1, 평가는 0.2(더 센 교란)로 다르게 줌
    )


def evaluate(env_eval, agent, n_episodes: int = 5) -> float:
    """
    강건성(robustness) 평가 — RDDPG 논문 6장의 강풍 테스트 방식.

    ★ 중요: 논문은 강건성 검증 시 "학습된 적대자 신경망을 사용하지 않는다."
      대신 각 축의 외력 w_x, w_y, w_z를 매 스텝 [-adv_max, adv_max] 구간에서
      완전 무작위(균등분포)로 샘플링해, 사용자 정책이 그 극한 교란을 버티고
      궤적을 추종하는지를 본다.
      (적대자 정책은 '학습' 단계에서 worst-case를 만들어 주는 역할만 하고,
       '평가' 단계의 교란은 학습에 쓰인 특정 적대자와 무관한 무작위 외력이다.
       이렇게 해야 학습된 정책이 임의의 교란에 일반화되는지를 공정하게 측정한다.)

    사용자 행동은 노이즈 없이(add_noise=False) 결정론적으로 뽑는다.
    """
    adv_scale = env_eval._adv_max   # 무작위 외력의 크기 한계 (평가 환경은 0.2)
    total = 0.0
    for _ in range(n_episodes):
        obs, _ = env_eval.reset()
        ep_cost = 0.0
        done = False
        while not done:
            # 사용자: 탐험 없이 현재 정책 그대로.
            u = agent.select_user_action(obs, add_noise=False)
            # 적대자: 학습된 신경망 대신 [-adv_scale, adv_scale] 균등분포 무작위 외력.
            w = np.random.uniform(-adv_scale, adv_scale, size=3).astype(np.float32)
            obs, cost, term, trunc, _ = env_eval.step(u, w)
            ep_cost += cost
            done = term or trunc
        total += ep_cost
    return total / n_episodes   # 에피소드 평균 비용


# ------------------------------------------------------------------ #

def main(args):
    # --- 로그/체크포인트 경로 준비 ---
    run_dir  = os.path.join(args.log_dir, args.run_name)     # 예: logs/phase1_rddpg
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    logger = Logger(run_dir)
    target_pos = np.array([0.0, 0.0, 1.0], dtype=np.float32)  # 목표: 1m 상공 hover

    # --- 학습용 환경 (약한 교란 0.1) ---
    env = make_env(target_pos,
                   adv_max=AdversarialDroneEnv.ADV_MAX_TRAIN,
                   gui=args.gui,
                   episode_len=args.episode_len)

    # --- 평가용 환경 (강한 교란 0.2, GUI 없음) ---
    # 학습보다 센 교란에서도 잘 버티는지 = 강건성(robustness)을 검증.
    env_eval = make_env(target_pos,
                        adv_max=AdversarialDroneEnv.ADV_MAX_EVAL,
                        gui=False,
                        episode_len=args.episode_len)

    # --- 차원 정보 ---
    obs_dim  = env.observation_space.shape[0]   # 52 (= 13차원 상태 × 4프레임)
    user_dim = 4   # 프로펠러 4개
    adv_dim  = 3   # 외력 3축

    # --- RDDPG 에이전트 생성 ---
    agent = RDDPG(
        state_dim=obs_dim,
        user_dim=user_dim,
        adv_dim=adv_dim,
        user_max_action=1.0,                              # 정규화된 행동 범위
        adv_max_action=AdversarialDroneEnv.ADV_MAX_TRAIN, # 적대자 행동 범위
    )

    # 체크포인트가 지정되면 이어서 학습.
    if args.load:
        agent.load(args.load)

    # ---- 워밍업: 무작위 전이로 버퍼 채우기 -------------------------- #
    # 학습 초반 버퍼가 비어 있으면 배치를 못 만들므로, 먼저 무작위로 경험을 쌓는다.
    print(f"[warmup] Collecting {args.warmup_steps} random steps …")
    obs, _ = env.reset()
    for _ in range(args.warmup_steps):
        # 사용자·적대자 모두 균등분포 무작위 행동.
        u = np.random.uniform(-1.0, 1.0, user_dim).astype(np.float32)
        w = np.random.uniform(-AdversarialDroneEnv.ADV_MAX_TRAIN,
                               AdversarialDroneEnv.ADV_MAX_TRAIN,
                               adv_dim).astype(np.float32)
        next_obs, cost, term, trunc, _ = env.step(u, w)
        # 부트스트랩 마스크: 추락(term)일 때만 미래가치 차단. 시간초과(trunc)는 유지.
        agent.store(obs, u, w, cost, next_obs, float(term))
        # 에피소드가 끝나면 리셋, 아니면 상태 이어가기.
        if term or trunc:
            obs, _ = env.reset()
        else:
            obs = next_obs

    # ---- 본 학습 루프 ---------------------------------------------- #
    print(f"[train] {args.max_episodes} episodes, "
          f"eval every {args.eval_freq}, save every {args.save_freq}")

    for ep in range(args.max_episodes):
        obs, _ = env.reset()
        ep_cost = 0.0    # 이 에피소드 누적 비용
        n_steps = 0      # 이 에피소드 스텝 수
        done    = False

        # --- 한 에피소드 진행 ---
        while not done:
            # 탐험 노이즈를 넣어 행동 선택 (학습 중이므로 add_noise=True).
            u = agent.select_user_action(obs, add_noise=True)
            w = agent.select_adv_action(obs, add_noise=True)
            next_obs, cost, term, trunc, _ = env.step(u, w)
            done = term or trunc

            # 경험 저장 후 그래디언트 1스텝.
            # 부트스트랩 마스크는 추락(term)만 사용. 시간초과(trunc)는 미래가치 유지.
            agent.store(obs, u, w, cost, next_obs, float(term))
            step_metrics = agent.train()

            # 적대자 외력 크기 ‖w‖ 추이 기록 (검증 기준: clip 경계에 붙박이면
            # cost 부호/η 문제 신호. 전략적으로 변해야 정상).
            step_metrics["adv_norm"] = float(np.linalg.norm(w))
            logger.step(step_metrics)

            ep_cost += cost
            n_steps  += 1
            obs = next_obs

        extra = {}   # 이 에피소드의 추가 기록(평가비용 등)

        # --- 주기적 평가 ---
        if (ep + 1) % args.eval_freq == 0:
            eval_cost = evaluate(env_eval, agent, n_episodes=args.eval_episodes)
            extra["eval_cost"] = eval_cost
            print(f"  [eval]  ep={ep+1:5d}  eval_cost={eval_cost:+.2f}")

        # --- 에피소드 지표 기록 (CSV 한 행) ---
        row = logger.episode_end(ep, ep_cost, n_steps,
                                 extra=extra if extra else None)

        # --- 주기적 콘솔 출력 ---
        if (ep + 1) % args.log_freq == 0:
            cl = row.get("mean_critic_loss", float("nan"))
            al = row.get("mean_actor_loss",  float("nan"))
            print(f"[train] ep={ep+1:5d}  steps={n_steps:4d}  "
                  f"cost={ep_cost:+8.2f}  "
                  f"critic={cl:.4f}  actor={al:.4f}")

        # --- 주기적 체크포인트 저장 ---
        if (ep + 1) % args.save_freq == 0:
            ckpt = os.path.join(ckpt_dir, f"rddpg_ep{ep+1}.pt")
            agent.save(ckpt)

    # --- 마무리: 최종 모델 저장 및 자원 정리 ---
    agent.save(os.path.join(ckpt_dir, "rddpg_final.pt"))
    logger.close()
    env.close()
    env_eval.close()
    print("[train] Done.")


# ------------------------------------------------------------------ #

if __name__ == "__main__":
    # 커맨드라인 인자 정의 (모든 하이퍼파라미터를 실행 시 조절 가능).
    p = argparse.ArgumentParser()
    p.add_argument("--run_name",      default="phase1_rddpg",  # 로그 폴더 이름
                   help="로그/체크포인트 하위 폴더 이름")
    p.add_argument("--log_dir",       default="logs",          # 로그 루트
                   help="로그 최상위 디렉토리")
    p.add_argument("--max_episodes",  type=int,   default=3000,   # 총 학습 에피소드
                   help="총 학습 에피소드 수")
    p.add_argument("--warmup_steps",  type=int,   default=1000,   # 워밍업 스텝
                   help="학습 전 무작위로 모을 전이 수")
    p.add_argument("--eval_freq",     type=int,   default=100,    # 평가 주기(에피소드)
                   help="몇 에피소드마다 평가할지")
    p.add_argument("--eval_episodes", type=int,   default=5,      # 평가 에피소드 수
                   help="평가 시 돌릴 에피소드 수")
    p.add_argument("--save_freq",     type=int,   default=500,    # 체크포인트 주기
                   help="몇 에피소드마다 체크포인트를 저장할지")
    p.add_argument("--log_freq",      type=int,   default=10,     # 콘솔 출력 주기
                   help="몇 에피소드마다 콘솔에 진행상황을 출력할지")
    p.add_argument("--episode_len",   type=float, default=8.0,    # 에피소드 길이[초]
                   help="에피소드 최대 길이(초)")
    p.add_argument("--gui",           action="store_true",        # GUI 표시 여부
                   help="PyBullet GUI 창 표시 (디버깅용, 느림)")
    p.add_argument("--load",          default=None,
                   help="이어서 학습할 체크포인트 경로")
    main(p.parse_args())
