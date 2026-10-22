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

from robust_uav_rl.envs import (JammingDroneEnv, RandomSpoofer,
                                CornerSpoofer)
from robust_uav_rl.algos import TD3
from robust_uav_rl.utils.logger import Logger
from robust_uav_rl.training_dr import episode_spoofer
from robust_uav_rl.utils.run_manifest import write_run_manifest

# 본안 학습 스크립트의 환경 생성/평가 유틸을 그대로 재사용해 프로토콜 통일.
from robust_uav_rl.train_phase2 import (make_env, evaluate,
                                        add_env_sensor_args, env_sensor_kwargs)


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
                        adv_action_mode=args.adv_action_mode,
                        randomize_target=randomize, zeta=args.zeta,
                        mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                        pull_rate=args.pull_rate,
                        target_xy_range=args.target_xy_range,
                        target_z_range=args.target_z_range,
                        fail_radius=args.fail_radius,
                        **env_sensor_kwargs(args))
    env_eval = make_env(target_pos, gui=False,    episode_len=args.episode_len,
                        adv_action_mode=args.adv_action_mode,
                        randomize_target=randomize, zeta=args.zeta,
                        mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                        pull_rate=args.pull_rate,
                        target_xy_range=args.target_xy_range,
                        target_z_range=args.target_z_range,
                        fail_radius=args.fail_radius,
                        **env_sensor_kwargs(args))

    # 환경 RNG(목표 무작위화) 시드 주입 — 본안 train_phase2.py와 동일 규약.
    env.reset(seed=args.seed)
    env_eval.reset(seed=args.seed + 10_000)
    write_run_manifest(run_dir, args, env)

    obs_dim  = env.observation_space.shape[0]   # 관측 스택 52
    user_dim = 4

    # --- 학습 중 기만 소스 ---
    # plain: 항상 μ=0 (기만 자체가 없는 세상에서 학습).
    # DR   : RandomSpoofer — 물리 제약을 지키는 무작위 기만 궤적 (학습된 적 없음).
    spoofer = (RandomSpoofer(mu_max_xy=env._mu_max_xy, mu_max_z=env._mu_max_z,
                   pull_rate=env._pull_rate, ctrl_freq=int(env.CTRL_FREQ),
                   rng=np.random.RandomState(args.seed + 7009))
               if args.spoof == "random" else None)

    def next_mu():
        """이번 스텝 학습용 기만 벡터."""
        if spoofer is None:
            return np.zeros(3, dtype=np.float32)
        return spoofer.step()

    # --- TD3 에이전트 (본안의 TD3 백본과 동일 하이퍼파라미터) ---
    agent = TD3(
        state_dim=obs_dim,          # baseline은 관측 õ만 보고 학습·행동
        buffer_size=args.buffer_size,
        device=args.device,
        action_dim=user_dim,
        max_action=1.0,
        actor_delay=args.actor_delay,   # 크리틱 워밍업 (warm-start 보호)
        lr_actor=args.lr_actor,
        policy_freq=args.policy_freq,
        actor_anchor_coef=args.actor_anchor_coef,
        actor_grad_clip=args.actor_grad_clip,
        actor_residual_scale=args.actor_residual_scale,
        twin_reduce=args.twin_reduce,
        critic_mode=args.critic,
    )

    # ★호버 bias 초기화 (--actor_init_bias). 최종 Linear의 bias만 건드리고
    #   가중치는 그대로 둔다 — 시작 출력이 호버 근처가 되면서 상태 의존성은 보존된다.
    if args.actor_init_bias is not None:
        b = float(np.arctanh(np.clip(args.actor_init_bias, -0.999, 0.999)))
        with torch.no_grad():
            agent.actor.net[4].bias.fill_(b)
            agent.actor_target.net[4].bias.fill_(b)
            agent.actor_anchor.net[4].bias.fill_(b)
        print(f"[init] 액터 최종층 bias = atanh({args.actor_init_bias}) = {b:.4f} "
              f"→ 초기 출력 ≈ {args.actor_init_bias} (호버)")

    if args.load:
        agent.load(args.load)
    elif args.warmstart:
        # ★프레임 수를 넘긴다 — 센서 모드에서 52 → 68 로 늘어난 입력을
        #   프레임 단위로 0 채워 확장할 때 필요하다.
        agent.warmstart_actor(args.warmstart, n_frames=env._n_frames)
        if args.warmstart_critic:
            agent.warmstart_critic(args.warmstart_critic)

    # Candidate zero: the common actor before critic-driven fine-tuning.
    agent.save(os.path.join(ckpt_dir, "td3_init.pt"))

    # ---- 워밍업: 버퍼 채우기 (본안과 동일 규약) ---------------------- #
    # warm-start 시 정책+노이즈로 수집 (무작위 RPM은 추락 데이터만 쌓임),
    # from-scratch 시 균등 무작위.
    use_policy_warmup = bool(args.warmstart or args.load)
    print(f"[warmup] Collecting {args.warmup_steps} steps "
          f"({'정책+노이즈' if use_policy_warmup else '균등 무작위'}) …")
    state, obs, _ = env.reset()
    if spoofer is not None:
        spoofer.reset()
    for _ in range(args.warmup_steps):
        if use_policy_warmup:
            u = agent.select_action(obs, add_noise=True)
        else:
            u = np.random.uniform(-1.0, 1.0, user_dim).astype(np.float32)
        target_mu = next_mu()
        request = (env.mu_dot_from_target(target_mu)
                   if args.adv_action_mode == "velocity" else target_mu)
        next_state, next_obs, _, term, trunc, info = env.step(u, request)
        # ★ 학습 비용은 게임 비용이 아닌 추종 비용 c_user (모듈 docstring 참조).
        agent.store(obs, u, env._last_c_user, next_obs, float(term),
                    true_state=state, next_true_state=next_state)
        if term or trunc:
            state, obs, _ = env.reset()
            if spoofer is not None:
                spoofer.reset()
        else:
            state, obs = next_state, next_obs

    # ---- 본 학습 루프 ------------------------------------------------ #
    print(f"[train] TD3 baseline  spoof={args.spoof}  "
          f"목표={'무작위' if randomize else '고정'}  "
          f"{args.max_episodes} episodes")

    # ★예산은 "에피소드 수"가 아니라 "그래디언트 스텝"으로 정하는 편이 안전하다.
    #   학습이 붕괴하면 에피소드가 7~8스텝으로 짧아지는데, 예산이 에피소드 수로
    #   묶여 있으면 회복 전에 소진된다 (2026-08-12 실측: 20초 런이 회복 필요선
    #   205K 스텝의 40%인 72~86K만 밟고 종료). max_steps를 주면 붕괴해도 회복
    #   기회가 보장되고, max_episodes는 무한루프 방지용 상한으로만 작동한다.
    next_save = args.save_freq
    ep = -1
    while True:
        ep += 1
        if args.max_steps is not None:
            if agent._total_it >= args.max_steps:
                print(f'[train] 목표 스텝 {args.max_steps:,} 도달 (ep={ep}) — 종료')
                break
            if ep >= args.max_episodes:
                print(f'[train] 에피소드 상한 {args.max_episodes} 도달 (스텝 {agent._total_it:,}) — 종료')
                break
        elif ep >= args.max_episodes:
            break

        state, obs, _ = env.reset()
        if spoofer is not None:
            spoofer.reset()
        # ★domain randomization 대조군 — RDDPG의 --dr_corner_prob와 동일 규약.
        #   확률 p로 이 에피소드 전체를 무작위 박스 모서리 스크립트 공격으로 대체한다.
        #   적대적 학습 없이 DR만으로 같은 효과가 나는지 가르는 것이 목적이다.
        dr_spoofer = episode_spoofer(
            env, args.seed, ep, args.dr_corner_prob, args.dr_uniform)
        dr_ep = dr_spoofer is not None
        ep_cost = 0.0
        n_steps = 0
        done    = False

        while not done:
            u = agent.select_action(obs, add_noise=True)
            mu_now = dr_spoofer.step() if dr_ep else next_mu()
            if args.adv_action_mode == "velocity":
                mu_now = env.mu_dot_from_target(mu_now)
            next_state, next_obs, _, term, trunc, info = env.step(u, mu_now)
            done = term or trunc

            cost = env._last_c_user   # 추종 비용만 (게임 항 제외)
            agent.store(obs, u, cost, next_obs, float(term),
                    true_state=state, next_true_state=next_state)
            step_metrics = agent.train()
            if not all(np.isfinite(v) for v in step_metrics.values()):
                raise FloatingPointError(f"Non-finite training metrics at update {agent._total_it}")
            if agent._total_it >= next_save:
                agent.save(os.path.join(ckpt_dir, f"td3_s{next_save//1000}k.pt"))
                next_save += args.save_freq
            step_metrics.update(c_user=float(env._last_c_user), dr_episode=float(dr_ep),
                                mu_executed_rate_norm=float(np.linalg.norm(info["mu_dot"])),
                                mu_abs_norm=float(np.linalg.norm(info["mu"])))
            logger.step(step_metrics)

            ep_cost += cost
            n_steps += 1
            state, obs = next_state, next_obs
            if args.max_steps is not None and agent._total_it >= args.max_steps:
                break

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

        # --- 주기적 체크포인트 저장 ---
        # ★스텝 기준. 에피소드 기준으로 저장하면 붕괴가 길었던 런일수록 후보가
        #   많아져(실측 47 vs 17 vs 5) 모델 선택에서 유리해진다 — 후보가 많을수록
        #   우연히 좋아 보이는 하나를 뽑을 확률이 오른다. 같은 스텝 예산을 준
        #   런들이 같은 개수의 후보를 갖도록 스텝으로 센다.
        while agent._total_it >= next_save:
            agent.save(os.path.join(ckpt_dir, f"td3_s{next_save//1000}k.pt"))
            next_save += args.save_freq

    agent.save(os.path.join(ckpt_dir, "td3_final.pt"))
    logger.close()
    env.close()
    env_eval.close()
    print("[train] Done.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--buffer_size", type=int, default=1_000_000)
    p.add_argument("--adv_action_mode", default="position", choices=["position", "velocity"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--critic", default="obs", choices=["obs", "true", "both"],
                   help="Critic information; actor always uses observations")
    p.add_argument("--dr_uniform", action="store_true",
                   help="Use the same spherical-direction DR as RDDPG")
    p.add_argument("--spoof",         default="none", choices=["none", "random"],
                   help="학습 중 기만: none=plain TD3(비강건) / "
                        "random=DR-TD3(무작위 기만 augmentation)")
    p.add_argument("--run_name",      default=None,
                   help="로그 폴더 이름 (기본: phase2_td3_<spoof>)")
    p.add_argument("--log_dir",       default="logs")
    p.add_argument("--max_episodes",  type=int,   default=3000)
    # 그래디언트 스텝 기준 예산 (지정 시 max_episodes는 안전 상한으로만 작동).
    p.add_argument("--max_steps",     type=int,   default=None,
                   help="총 그래디언트 스텝 목표. 지정하면 이 값에 도달할 때까지 "
                        "학습하며 max_episodes는 상한으로만 쓰인다")
    p.add_argument("--warmup_steps",  type=int,   default=1000)
    p.add_argument("--eval_freq",     type=int,   default=100)
    p.add_argument("--eval_episodes", type=int,   default=5)
    p.add_argument("--save_freq",     type=int,   default=50_000,
                   help="체크포인트 저장 주기 [그래디언트 스텝]")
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
    p.add_argument("--warmstart_critic", default=None,
                   help="호환되는 clean TD3 critic도 함께 이식")
    p.add_argument("--mu_max_xy",     type=float, default=None,
                   help="수평 기만 한계 [m] (본안과 반드시 일치시킬 것)")
    p.add_argument("--mu_max_z",      type=float, default=None,
                   help="수직 기만 한계 [m] (본안과 반드시 일치시킬 것)")
    p.add_argument("--pull_rate",     type=float, default=None,
                   help="μ 변화율 한계 [m/s] — ★본안과 일치. 미지정이면 1.0")
    # ── 과제 규모 (2026-08-31) — ★본안과 반드시 일치 ────────────────────
    #   TD3 는 비적대 기준선이므로, 과제가 같지 않으면 비교 자체가 성립하지 않는다.
    p.add_argument("--target_xy_range", type=float, default=None,
                   help="목표 |x|,|y| 상한 [m] — ★본안과 일치")
    p.add_argument("--target_z_range",  type=float, nargs=2, default=None,
                   metavar=("LO", "HI"), help="목표 z 범위 [m] — ★본안과 일치")
    p.add_argument("--fail_radius",     type=float, default=None,
                   help="실패 판정 반경 [m] — ★본안과 일치")
    # ★액터 출력 bias를 호버 추력으로 초기화하는 옵션.
    #   백지 학습에서 단일 Q baseline이 3 seed 모두 이륙을 못 배웠다(고도비 0.02~0.46).
    #   무작위 초기화 액터는 출력이 0 근처 → rpm = (0+1)/2·MAX_RPM = 0.5·MAX_RPM 인데
    #   호버에 필요한 값은 HOVER_RPM/MAX_RPM = 1/√2.25 = 0.667·MAX_RPM 이다.
    #   즉 시작부터 추력이 부족해 지면에 붙고, 거기서 국소최적에 갇힌다는 가설.
    #   action = 0.3333 이 정확히 호버이므로 최종층 bias를 atanh(0.3333)=0.3466 으로 둔다.
    p.add_argument("--dr_corner_prob", type=float, default=0.0,
                   help="확률 p로 에피소드 전체를 무작위 박스 모서리 스크립트 "
                        "공격으로 대체 (RDDPG의 동명 옵션과 동일 규약). "
                        "적대적 학습 없이 DR만의 효과를 재는 대조군")
    p.add_argument("--actor_init_bias", type=float, default=None,
                   help="액터 최종층 bias를 atanh(이 값)으로 초기화. "
                        "0.3333이 호버 추력 (기본 None=표준 초기화)")
    p.add_argument("--twin_reduce",   default="max", choices=["min", "max", "none"],
                   help="min=표준 TD3(clipped double-Q) / none=단일 Q. "
                        "본안이 단일 Q이므로 축약을 맞춘 대조군이 필요할 때 none 사용")
    p.add_argument("--seed",          type=int, default=0,
                   help="학습 시드 (numpy/torch/환경 목표무작위화 모두 고정)")
    p.add_argument("--actor_delay",   type=int, default=20000,
                   help="크리틱 워밍업 스텝 수 (본안과 동일 규약)")
    p.add_argument("--lr_actor", type=float, default=1e-4,
                   help="사용자 actor 학습률 (본안과 같은 값을 사용할 것)")
    p.add_argument("--policy_freq", type=int, default=2,
                   help="actor/target 갱신 간격. 기본 2는 기존 동작")
    p.add_argument("--actor_anchor_coef", type=float, default=0.0,
                   help="warm-start 초기 정책 행동에 대한 MSE 고정 항 계수. 0=끔")
    p.add_argument("--actor_grad_clip", type=float, default=0.0,
                   help="actor gradient global-norm clip. 0=끔")
    p.add_argument("--actor_residual_scale", type=float, default=1.0,
                   help="초기 정책에서 허용할 residual 행동 비율 [0,1]. 1=기존 동작")
    # ★환경 센서·상자 인자는 본안과 같은 출처에서 등록한다 — TD3 팔이 RDDPG 팔과
    #   **같은 환경**에서 학습되어야 비교가 성립한다(센서 모드면 관측 52→68 이므로
    #   한쪽만 켜면 아예 다른 과제가 된다).
    add_env_sensor_args(p)
    main(p.parse_args())
