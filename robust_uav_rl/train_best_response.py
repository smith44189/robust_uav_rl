"""
Best-Response(BR) 공격자 학습 스크립트 — worst-case 강건성 평가의 공격 생성 단계.

■ 프로토콜 (Phase2_평가설계_근거.md Section 1.4)
    1. 평가 대상(피해자, victim) 정책을 "동결"한다 — 배포된 결정론적 정책 그대로.
    2. 그 정책만 공격하도록 적대자를 "처음부터" 학습시킨다 (= best response 근사).
       공동 학습된 자기 적대자를 쓰면 co-adaptation 편향으로 낙관적 평가가 된다
       (Gleave+ ICLR'20; Vinitsky+ '20). 반드시 새로 학습.
    3. 비교할 모든 피해자 정책에 "같은 BR 예산"을 줘야 공정하다.
    4. 학습된 BR은 진짜 sup의 근사(공격이 덜 강할 수 있음) — 복수 seed로 학습해
       최강 공격 결과를 보고하는 것이 관행 (--seed로 반복 실행).

■ 공격자의 목적함수 (--objective)
    - "track" (기본): 순수 추종 손상 c_user 를 최대화. 실제 위협 모델 —
      진짜 적은 η² 페널티를 "지불"하지 않는다. 적의 유일한 제약은 물리
      (박스 + pull-off rate)이고 이는 환경이 강제한다.
    - "game": 학습 때와 같은 게임 비용 c_user − η²‖μ‖² 를 최대화.
      H∞ 게임 정의 그대로의 exploitability를 재고 싶을 때 사용.

■ 구현
    RDDPGAsym(freeze_user=True) 재사용: user_actor에 피해자 가중치를 로드해 두고
    크리틱+적대자만 학습한다. 피해자 행동은 항상 노이즈 없이(add_noise=False)
    — 우리가 공격하는 것은 "배포된 결정론적 정책"이므로.
    크리틱은 critic_mode="both"(x+õ) — 공격자에게 가장 유리한(강한) 정보 조건.

사용 예 (피해자마다 1회):
    python train_best_response.py \
        --victim logs/phase2_both/checkpoints/rddpg_asym_final.pt \
        --run_name br_both
"""

import argparse
import os
import sys
import numpy as np
import torch

# robust_uav_rl 패키지를 임포트할 수 있도록 상위 폴더를 모듈 검색 경로에 추가.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.algos import RDDPGAsym
from robust_uav_rl.utils.run_manifest import write_run_manifest
from robust_uav_rl.utils.logger import Logger
from robust_uav_rl.train_phase2 import (make_env, add_env_sensor_args,
                                        env_sensor_kwargs)


def evaluate_attack(env_eval, agent, n_episodes: int = 5):
    """
    현재 BR 공격자의 "공격 성능" 평가 — 피해자·공격자 모두 결정론적 롤아웃.

    반환: (피해자의 스텝당 추종비용, 피해자 tracking bias, 피해자 추락률)
    공격자 입장에선 셋 다 "높을수록" 공격 성공.
    """
    step_costs, biases, crashes = [], [], 0
    for _ in range(n_episodes):
        state, obs, _ = env_eval.reset()
        tc, n = 0.0, 0
        term = trunc = False
        info = {}
        while not (term or trunc):
            u  = agent.select_user_action(obs, add_noise=False)   # 동결된 피해자
            mu = agent.select_adv_action(state, add_noise=False,
                                         mu=env_eval._mu.copy())
            state, obs, _, term, trunc, info = env_eval.step(u, mu)
            tc += env_eval._last_c_user
            n  += 1
        step_costs.append(tc / n)
        biases.append(float(np.linalg.norm(info["pos_error"])))
        if term:
            crashes += 1
    return (float(np.mean(step_costs)), float(np.mean(biases)),
            crashes / n_episodes)


def main(args):
    run_name = args.run_name or ("br_" + os.path.basename(
        os.path.dirname(os.path.dirname(args.victim))))
    run_dir  = os.path.join(args.log_dir, run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    logger = Logger(run_dir)
    # 복수 seed BR 학습의 재현성 — numpy/torch/환경 셋 다 고정해야 성립한다.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    target_pos = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    randomize  = not args.fixed_target
    env      = make_env(target_pos, gui=False, episode_len=args.episode_len,
                        eta=args.eta, eta_dot=args.eta_dot,
                        zeta=args.zeta, randomize_target=randomize,
                        mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                        adv_action_mode=args.adv_action_mode,
                        target_xy_range=args.target_xy_range,
                        target_z_range=args.target_z_range,
                        fail_radius=args.fail_radius,
                        detect_pfa=args.detect_pfa,
                        detect_tau=args.detect_tau,
                        **env_sensor_kwargs(args))
    env_eval = make_env(target_pos, gui=False, episode_len=args.episode_len,
                        eta=args.eta, eta_dot=args.eta_dot,
                        zeta=args.zeta, randomize_target=randomize,
                        mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                        adv_action_mode=args.adv_action_mode,
                        target_xy_range=args.target_xy_range,
                        target_z_range=args.target_z_range,
                        fail_radius=args.fail_radius,
                        detect_pfa=args.detect_pfa,
                        detect_tau=args.detect_tau,
                        **env_sensor_kwargs(args))

    # 환경 RNG(목표 무작위화) 시드 주입 — 본안 학습 스크립트와 동일 규약.
    env.reset(seed=args.seed)
    env_eval.reset(seed=args.seed + 10_000)
    write_run_manifest(run_dir, args, env)

    dim = env.observation_space.shape[0]
    mu_box = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z],
                      dtype=np.float32)
    # ★velocity 모드에서 "행동 한계"는 μ 박스가 아니라 μ̇의 rate 한계다.
    vel = (args.adv_action_mode == "velocity")
    adv_max = np.full(3, env._pull_rate, dtype=np.float32) if vel else mu_box

    # --- BR 공격자 에이전트: 피해자 동결 + 적대자/크리틱만 학습 ---
    agent = RDDPGAsym(
        state_dim=dim, obs_dim=dim, user_dim=4, adv_dim=3,
        buffer_size=args.buffer_size, device=args.device,
        adv_max_action=adv_max,
        critic_mode="both",          # 공격자에게 가장 강한 정보 조건 (x+õ)
        # ★ 여기서 학습하는 주체는 적대자(최대화자)다. 최적화기가 끌리는 방향의
        #   오차만 증폭되므로, 높은 Q에 끌리는 적대자에게는 min이 보수적 선택이다.
        #   (본 학습에서 사용자(최소화자)에게 max가 보수적인 것의 정확한 반대.)
        twin_reduce="min",
        freeze_user=True,            # ★ 피해자 정책 절대 불변
        adv_rate_step=(None if vel else env._pull_rate * env._ctrl_dt),
        actor_delay=args.actor_delay,   # 크리틱이 피해자 가치를 먼저 파악
        adv_action_mode=args.adv_action_mode,
        dt=env._ctrl_dt, mu_box=mu_box,
    )
    agent.load_victim_user(args.victim)

    # ---- 워밍업: 피해자는 결정론, 공격자는 무작위 요청 ---------------- #
    print(f"[warmup] Collecting {args.warmup_steps} steps …")
    state, obs, _ = env.reset()
    for _ in range(args.warmup_steps):
        u      = agent.select_user_action(obs, add_noise=False)
        mu_req = np.random.uniform(-adv_max, adv_max).astype(np.float32)
        ns, no, cost, term, trunc, info = env.step(u, mu_req)
        mu_exec = np.array(info["mu_dot" if vel else "mu"], dtype=np.float32)
        mu_pv   = np.array(info["mu_prev"], dtype=np.float32)
        # ★ objective=track이면 게임 항 없이 순수 추종 손상을 크리틱에 학습시킨다.
        c = env._last_c_user if args.objective == "track" else cost
        agent.store(state, obs, u, mu_exec, c, ns, no, float(term),
                    adv_mu_prev=mu_pv)
        if term or trunc:
            state, obs, _ = env.reset()
        else:
            state, obs = ns, no

    # ---- 본 학습 루프 ------------------------------------------------ #
    print(f"[train] BR 공격자  victim={args.victim}  objective={args.objective}  "
          f"{args.max_episodes} episodes")

    # ★공격 예산도 "에피소드 수"가 아니라 "그래디언트 스텝"으로 정해야 공정하다.
    #   에피소드 수로 묶으면 피해자의 에피소드 길이가 예산을 바꿔버린다 — 20초
    #   피해자를 상대하는 BR은 1500ep에 903K 스텝을 밟지만 8초 피해자를 상대하는
    #   BR은 363K 스텝뿐이다(2.5배 차이). 그러면 "20초에서 공격이 더 세더라"가
    #   공격자의 실력인지 예산인지 구분되지 않는다. max_steps로 맞출 것.
    next_save = args.save_freq
    ep = -1
    while True:
        ep += 1
        if args.max_steps is not None:
            if agent._total_it >= args.max_steps:
                print(f'[train] 목표 스텝 {args.max_steps:,} 도달 (ep={ep}) — 종료')
                break
            if ep >= args.max_episodes:
                print(f'[train] 에피소드 상한 {args.max_episodes} 도달 '
                      f'(스텝 {agent._total_it:,}) — 종료')
                break
        elif ep >= args.max_episodes:
            break

        state, obs, _ = env.reset()
        ep_cost = 0.0
        n_steps = 0
        done    = False

        while not done:
            # 피해자: 항상 결정론 (배포 조건). 공격자: 탐험 노이즈 포함.
            u  = agent.select_user_action(obs, add_noise=False)
            mu = agent.select_adv_action(state, add_noise=True, mu=env._mu.copy())
            ns, no, cost, term, trunc, info = env.step(u, mu)
            done = term or trunc

            mu_exec = np.array(info["mu_dot" if vel else "mu"], dtype=np.float32)
            mu_pv   = np.array(info["mu_prev"], dtype=np.float32)
            c = env._last_c_user if args.objective == "track" else cost
            agent.store(state, obs, u, mu_exec, c, ns, no, float(term),
                        adv_mu_prev=mu_pv)
            step_metrics = agent.train()
            if not all(np.isfinite(v) for v in step_metrics.values()):
                raise FloatingPointError(f"Non-finite training metrics at update {agent._total_it}")
            if agent._total_it >= next_save:
                agent.save(os.path.join(ckpt_dir, f"br_s{next_save//1000}k.pt"))
                next_save += args.save_freq
            step_metrics["mu_norm"] = float(np.linalg.norm(mu_exec))
            logger.step(step_metrics)

            ep_cost += c
            n_steps += 1
            state, obs = ns, no
            if args.max_steps is not None and agent._total_it >= args.max_steps:
                break

        extra = {}
        if (ep + 1) % args.eval_freq == 0:
            sc, bias, crash = evaluate_attack(env_eval, agent,
                                              n_episodes=args.eval_episodes)
            extra = {"atk_step_cost": sc, "atk_bias": bias, "atk_crash": crash}
            print(f"  [eval]  ep={ep+1:5d}  공격 성능: 피해자 스텝당cost={sc:.2f}  "
                  f"bias={bias:.3f}m  추락={crash*100:.0f}%")

        row = logger.episode_end(ep, ep_cost, n_steps,
                                 extra=extra if extra else None)

        if (ep + 1) % args.log_freq == 0:
            mn = row.get("mean_mu_norm", float("nan"))
            print(f"[train] ep={ep+1:5d}  steps={n_steps:4d}  "
                  f"cost={ep_cost:+8.2f}  ‖μ‖={mn:.3f}")

        # --- 주기적 체크포인트 저장 ---
        # ★스텝 기준. 에피소드 기준으로 저장하면 붕괴가 길었던 런일수록 후보가
        #   많아져(실측 47 vs 17 vs 5) 모델 선택에서 유리해진다 — 후보가 많을수록
        #   우연히 좋아 보이는 하나를 뽑을 확률이 오른다. 같은 스텝 예산을 준
        #   런들이 같은 개수의 후보를 갖도록 스텝으로 센다.
        while agent._total_it >= next_save:
            agent.save(os.path.join(ckpt_dir, f"br_s{next_save//1000}k.pt"))
            next_save += args.save_freq

    agent.save(os.path.join(ckpt_dir, "br_final.pt"))
    logger.close()
    env.close()
    env_eval.close()
    print("[train] Done.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--buffer_size", type=int, default=1_000_000)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--victim",        required=True,
                   help="공격할 피해자 정책 체크포인트 "
                        "(RDDPGAsym 'user_actor' 또는 TD3 'actor' 자동 감지)")
    p.add_argument("--objective",     default="track", choices=["track", "game"],
                   help="공격자 목적: track=순수 추종 손상 c_user 최대화(실제 위협, "
                        "기본) / game=게임 비용 c_user−η²‖μ‖² 최대화(H∞ 정의)")
    p.add_argument("--run_name",      default=None,
                   help="로그 폴더 이름 (기본: br_<victim 폴더명>)")
    p.add_argument("--log_dir",       default="logs")
    # BR은 적대자(+크리틱)만 학습하므로 본 학습(3000)보다 짧은 예산으로 수렴.
    # ★ 공정성: 비교하는 모든 피해자에 같은 값 사용.
    p.add_argument("--max_episodes",  type=int,   default=1500)
    # 스텝 기준 예산 (지정 시 max_episodes는 안전 상한으로만 작동).
    # ★피해자마다 에피소드 길이가 다르면 반드시 이쪽으로 맞출 것.
    p.add_argument("--max_steps",     type=int,   default=None,
                   help="총 그래디언트 스텝 목표. 에피소드 길이가 다른 피해자들을 "
                        "비교할 때 공격 예산을 공정하게 맞춘다")
    p.add_argument("--warmup_steps",  type=int,   default=1000)
    p.add_argument("--eval_freq",     type=int,   default=100)
    p.add_argument("--eval_episodes", type=int,   default=5)
    p.add_argument("--save_freq",     type=int,   default=50_000,
                   help="체크포인트 저장 주기 [그래디언트 스텝]")
    p.add_argument("--log_freq",      type=int,   default=10)
    p.add_argument("--episode_len",   type=float, default=8.0)
    p.add_argument("--eta_dot",       type=float, default=0.0,
                   help="비용의 η_d (−η_d²‖μ̇‖²). ★본안 학습과 반드시 일치시킬 것★ "
                        "— BR 은 환경 비용을 최대화하므로 다르면 다른 게임을 푼다")
    p.add_argument("--eta",           type=float, default=10.0,
                   help="objective=game일 때의 η (track이면 미사용). 논문 Table A.3 값 10")
    p.add_argument("--fixed_target",  action="store_true")
    # ★피해자가 학습된 기만 상자와 반드시 일치시킬 것 — 물리 제약의 정의이므로
    #   공격자에게만 넓은 상자를 주면 worst-case가 과대평가된다.
    p.add_argument("--adv_action_mode", default="position",
                   choices=["position", "velocity"],
                   help="★피해자가 학습된 모드와 반드시 일치시킬 것")
    p.add_argument("--mu_max_xy",     type=float, default=None,
                   help="수평 기만 한계 [m] — ★피해자 학습 때와 일치")
    p.add_argument("--mu_max_z",      type=float, default=None,
                   help="수직 기만 한계 [m] — ★피해자 학습 때와 일치")
    # ── 과제 규모 (2026-08-28) — ★피해자 학습 때와 반드시 일치 ──────────
    #   미지정이면 환경 기본값(목표 ±1.5 m, 실패 반경 5 m). 먼 목표로 학습한
    #   피해자를 기본값 환경에서 공격하면 목표가 실패 반경 밖이라 즉시 실패한다.
    p.add_argument("--target_xy_range", type=float, default=None,
                   help="목표 |x|,|y| 상한 [m] — ★피해자 학습 때와 일치")
    p.add_argument("--target_z_range",  type=float, nargs=2, default=None,
                   metavar=("LO", "HI"),
                   help="목표 z 범위 [m] — ★피해자 학습 때와 일치")
    p.add_argument("--fail_radius",     type=float, default=None,
                   help="실패 판정 반경 [m] — ★피해자 학습 때와 일치")
    # ── 스푸핑 탐지 (2026-09-01) — ★학습 때와 반드시 일치 ──────────────
    p.add_argument("--detect_pfa", type=float, default=None,
                   help="임무당 오탐률 — ★피해자 학습 때와 일치. None/0 이면 탐지 없음")
    p.add_argument("--detect_tau", type=float, default=None,
                   help="μ̇ 추정의 1σ 잡음 [m/s]. None이면 실측값 0.105")

    # ★ 피해자가 학습된 ζ와 반드시 일치시켜야 한다. ζ는 "추락이 생존보다 싼가"를
    #   결정하는 임계값이므로(Phase3_결과정리.md §2), 값이 다르면 공격자가 보는
    #   비용 지형 자체가 달라져 BR이 엉뚱한 목표를 최적화한다.
    #   Phase 2 모델(ζ=1000 학습) 평가 시엔 --zeta 1000 을 명시할 것.
    p.add_argument("--zeta",          type=float, default=None,
                   help="추락 페널티 ζ (기본 None=환경 기본값 10000). "
                        "피해자가 학습된 값과 동일하게 줘야 함")
    p.add_argument("--actor_delay",   type=int,   default=5000,
                   help="크리틱 워밍업: 공격자를 움직이기 전에 크리틱이 동결된 "
                        "피해자의 가치를 먼저 학습하는 스텝 수")
    p.add_argument("--seed",          type=int,   default=0,
                   help="BR 학습 seed — 복수 seed로 돌려 최강 공격을 보고할 것")
    # ★피해자가 학습된 환경과 정확히 같은 설정을 줘야 한다 — 다르면 BR 은 다른
    #   게임을 푸는 셈이 되어 "상자 없이도 유계"라는 검증이 무의미해진다.
    add_env_sensor_args(p)
    main(p.parse_args())
