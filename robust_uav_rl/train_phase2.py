"""
Phase 2 학습 스크립트: JammingDroneEnv 위에서 비대칭 RDDPG를 학습한다.

전체 흐름 (train_phase1.py와 동일한 뼈대, 관측이 x/õ 두 갈래로 흐르는 점만 다름):
    1) 환경/에이전트/로거 생성
    2) 워밍업: 무작위 행동으로 리플레이 버퍼를 어느 정도 채움
    3) 에피소드 루프: 행동 선택 → 환경 진행 → 경험 저장 → 학습 → 로깅
       - 사용자 행동은 관측 õ로, 적대자 행동은 진짜 상태 x로 선택 (비대칭)
       - 버퍼에는 (x, õ, u, μ_실제적용, c, x', õ', done) 저장
    4) 주기적으로 평가(eval)와 체크포인트 저장
       - 평가는 "학습 때 못 본" RandomSpoofer 무작위 기만 하에서 수행

critic 3단 ablation((a) obs / (b) true / (c) both — rddpg_asym.py docstring 참조)을
한 스크립트로 학습. 과제는 기본적으로 "목표 무작위화"(에피소드마다 목표 샘플):

# (c) unbiased 비대칭 critic concat(x,õ) — 본안 (기본값)
python train_phase2.py

# (b) state-only 비대칭 — biased ablation baseline
python train_phase2.py --critic true

# (a) 대칭 critic — "실패 재현" 대조군 (논문 동기 부여용)
python train_phase2.py --critic obs

# 고정 목표 (0,0,1) — 구 실험 재현용
python train_phase2.py --fixed_target

# 체크포인트에서 이어서 학습
python train_phase2.py --load logs/phase2_both/checkpoints/rddpg_asym_ep500.pt
"""

import argparse
import os
import sys
import numpy as np
import torch

# 이 스크립트를 robust_uav_rl/ 폴더 안에서 직접 실행할 때도 `robust_uav_rl`
# 패키지를 임포트할 수 있도록, 상위 폴더를 모듈 검색 경로에 추가한다.
# (안 하면 폴더 안에서 실행 시 ModuleNotFoundError 발생)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robust_uav_rl.envs import JammingDroneEnv, CornerSpoofer, RandomSpoofer, SlowDriftSpoofer
from robust_uav_rl.algos import RDDPGAsym
from robust_uav_rl.utils.logger import Logger


# ------------------------------------------------------------------ #

def make_env(target_pos, gui=False, episode_len=8.0, eta=10.0,
             randomize_target=True, zeta=None, pull_rate=None,
             mu_max_xy=None, mu_max_z=None, adv_action_mode="position",
             mu_barrier=0.0, mu_barrier_radius=1.2,
             target_xy_range=None, target_z_range=None, fail_radius=None,
             detect_pfa=None, detect_tau=None):
    """
    환경 생성 헬퍼. 학습용/평가용 환경을 같은 방식으로 만들기 위함.

    Phase 1과 달리 학습/평가에서 μ 한계를 다르게 주지 않는다 — μ의 박스·rate
    제약은 "물리적으로 가능한 기만"의 정의이므로 평가라고 넓힐 수 없다.
    대신 평가의 unseen 요소는 "기만 궤적의 생성 방식"(학습된 적대자가 아닌
    RandomSpoofer 무작위 걷기)에서 온다.

    eta: 논문 Table A.3의 값 10을 그대로 쓴다 (2026-08-06 복원).
    한때 2.0으로 낮췄으나(패널티가 게임 비용을 지배해 적대자를 억압한다는 판단),
    그 근거가 된 한계분석이 과도구간에 오염된 측정이었음이 드러나 철회했다.
    ★더 근본적으로, 손상은 μ의 *크기*가 아니라 *움직임*에서 온다 — 실측상
    크기 0.5의 진동(추락 33.3%)이 크기 1.0의 고정(20.0%)보다 해롭다. 따라서
    η²‖μ‖²(크기만 벌하는 항)는 규제하려는 대상을 규제하지 못하며, η는 적대자
    강도를 조절하는 올바른 손잡이가 아니다. 그 역할은 pull_rate가 맡는다.

    randomize_target: 매 에피소드 목표를 박스에서 샘플 (2026-07-13 채택 —
    고정 목표 과적합 방지 + transit 구간 포함. 평가 환경도 같은 과제 분포).
    """
    return JammingDroneEnv(
        target_pos=target_pos,
        gui=gui,
        episode_len_sec=episode_len,
        eta=eta,
        zeta=zeta,   # None이면 환경 기본값(ZETA)
        randomize_target=randomize_target,
        # ★적대자 약화/현실화 손잡이 — 탐지 하한 0.105 m/s 대비 배수를 정한다.
        pull_rate=pull_rate,
        # ★기만 크기 상자. 드론은 target+μ 에 정착하므로 ‖μ‖가 곧 정상상태
        #   위치 오차다. 기본 [±1.0,±1.0,±0.3](노름 1.446)은 실패 반경 5m의 29%로
        #   외란이 과도하다는 판단(2026-08-06). None이면 환경 기본값.
        mu_max_xy=mu_max_xy,
        mu_max_z=mu_max_z,
        adv_action_mode=adv_action_mode,
        # ★적대자 배리어 (기본 0 = OFF, 기존 동작과 완전 동일).
        #   경계해가 만드는 세 병리(η 스위치화 / clip 야코비안 0 / tanh 포화)를
        #   최적해를 내부로 옮겨 해소한다. 환경 docstring 참조.
        mu_barrier=mu_barrier,
        mu_barrier_radius=mu_barrier_radius,
        # ★과제 규모 (2026-08-28). None이면 환경 기본값 = 기존 동작과 동일.
        #   기만 상자를 없앤 설정에서는 이 셋을 반드시 함께 키워야 한다 —
        #   목표가 실패 반경 밖이면 에피소드가 시작하자마자 실패한다.
        target_xy_range=target_xy_range,
        target_z_range=target_z_range,
        fail_radius=fail_radius,
        # ★스푸핑 탐지 (2026-09-01). None/0 이면 기존 동작과 완전히 동일.
        #   적대자가 크기를 조절하게 만드는 유일한 기제다 — η²‖μ‖² 는 피해와
        #   같은 차수라 argmax 가 0 아니면 경계뿐이고, 실측상 5 seed 전부
        #   요청 ‖μ̇‖ 중앙 1.73 · 1.0 미만 0% 였다.
        detect_pfa=detect_pfa,
        detect_tau=detect_tau,
    )


def evaluate(env_eval, agent, n_episodes: int = 5, seed: int = None):
    """
    강건성(robustness) 평가 — Phase 1의 "무작위 외란" 프로토콜의 Phase 2 대응.

    ★ 중요: 학습된 적대자 신경망을 사용하지 않는다. 대신 RandomSpoofer가
      물리 제약(박스 + pull-off rate)을 지키는 "무작위 기만 궤적"을 만들고,
      사용자 정책이 그 임의 기만 하에서도 진짜 목표를 추종하는지를 본다.
      (적대자 정책은 학습 단계에서 worst-case를 만들어 주는 역할만 한다.)

    사용자 행동은 노이즈 없이(add_noise=False) 결정론적으로 뽑는다.

    세 조건을 모두 평가한다:
        (1) 무작위 기만 조건  → eval_track_cost / eval_bias / eval_crash_rate
        (2) 기만 없음(μ=0)    → eval_clean_cost / eval_clean_bias / eval_clean_crash
            (1차 학습에서 "기만이 없으면 오히려 추락"하는 퇴화를 학습 중에
             포착하지 못했던 교훈 — 기본기 퇴화의 조기 경보)
        (3) 느린 드리프트     → eval_drift_cost / eval_drift_bias / eval_drift_crash
            (state-only critic의 aliasing이 최대화되는 조건 — critic_mode
             ablation의 이론적 분리 지점을 학습 중에도 추적)

    반환 dict 지표 의미:
        *_track_cost/_cost : 에피소드 평균 "추종 비용 c_user 합" (진짜 지표 —
                             −η²‖μ‖² 항을 빼고 순수 추종 성능만 측정)
        *_bias             : 에피소드 종료 시점 진짜 위치 오차 ‖e^p‖ 평균 [m]
                             ("조용한 실패" 포착 — 기만에 끌려가 비껴 호버링하는
                              tracking bias는 cost 평균만으로 놓칠 수 있음)
        *_crash*           : 추락(term) 종료 비율
    """
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()
    ctrl_freq = int(env_eval.CTRL_FREQ)
    spoofers = {
        "random": RandomSpoofer(ctrl_freq=ctrl_freq, rng=rng),
        "drift":  SlowDriftSpoofer(ctrl_freq=ctrl_freq, rng=rng),
        "clean":  None,   # 기만 없음 (μ=0)
    }

    def run_condition(kind: str):
        """한 조건(random/drift/clean)으로 n_episodes 롤아웃하고 지표 3개를 반환."""
        spoofer = spoofers[kind]
        track_costs, biases, crashes = [], [], 0
        for _ in range(n_episodes):
            _, obs, _ = env_eval.reset()   # 진짜 x 스택은 평가 행동 선택엔 불필요
            if spoofer is not None:
                spoofer.reset()
            tc   = 0.0
            term = trunc = False
            info = {}
            while not (term or trunc):
                # 사용자: 탐험 없이 현재 정책 그대로 — 관측 õ만 입력 (배포 조건).
                u  = agent.select_user_action(obs, add_noise=False)
                # 적대자: 학습된 신경망 대신 물리 제약을 지키는 기만 생성기.
                mu = (spoofer.step() if spoofer is not None
                      else np.zeros(3, dtype=np.float32))
                # ★스크립트 스푸퍼는 "μ를 여기로 옮기고 싶다"(위치)를 내놓는다.
                #   velocity 모드 환경은 행동을 μ̇로 해석하므로 변환이 필요하다.
                #   변환식은 position 모드의 rate clip과 수학적으로 동치다.
                if env_eval.adv_action_mode == "velocity":
                    mu = env_eval.mu_dot_from_target(mu)
                _, obs, _, term, trunc, info = env_eval.step(u, mu)
                tc += env_eval._last_c_user   # 추종 비용만 누적 (η²‖μ‖² 제외)
            track_costs.append(tc)
            # 종료 시점의 진짜 위치 오차 노름 = tracking bias.
            biases.append(float(np.linalg.norm(info["pos_error"])))
            if term:
                crashes += 1
        return (float(np.mean(track_costs)), float(np.mean(biases)),
                crashes / n_episodes)

    sp_cost, sp_bias, sp_crash = run_condition("random")  # (1) 무작위 기만
    cl_cost, cl_bias, cl_crash = run_condition("clean")   # (2) 기만 없음
    dr_cost, dr_bias, dr_crash = run_condition("drift")   # (3) 느린 드리프트
    return {
        "eval_track_cost":  sp_cost,
        "eval_bias":        sp_bias,
        "eval_crash_rate":  sp_crash,
        "eval_clean_cost":  cl_cost,
        "eval_clean_bias":  cl_bias,
        "eval_clean_crash": cl_crash,
        "eval_drift_cost":  dr_cost,
        "eval_drift_bias":  dr_bias,
        "eval_drift_crash": dr_crash,
    }


# ------------------------------------------------------------------ #

def main(args):
    # --- 로그/체크포인트 경로 준비 ---
    # run_name 미지정 시 critic 모드가 폴더 이름에 드러나게 자동 생성.
    run_name = args.run_name or f"phase2_{args.critic}"
    run_dir  = os.path.join(args.log_dir, run_name)          # 예: logs/phase2_both
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    logger = Logger(run_dir)

    # --- 시드 고정 (재현성 + 복수 seed 실험) --------------------------- #
    # 난수 소비처가 셋이므로 모두 고정해야 한다:
    #   numpy — 워밍업 무작위 행동, 탐험 노이즈, 리플레이 버퍼 샘플링
    #   torch — 신경망 가중치 초기화, 타깃 정책 스무딩 노이즈
    #   env   — 목표 무작위화 (gymnasium np_random; reset(seed=)로 주입)
    # 셋 중 하나라도 빠지면 "같은 seed = 같은 학습"이 성립하지 않는다.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 초기 목표 (randomize_target=True면 reset()마다 재샘플되므로 초기값일 뿐).
    # ── ζ 해석 ('auto' 면 과제 규모에서 유도) ─────────────────────────
    if isinstance(args.zeta, str):
        if args.zeta.lower() == "auto":
            args.zeta = JammingDroneEnv.derive_zeta(
                target_xy_range=args.target_xy_range,
                target_z_range=args.target_z_range,
                gamma=args.gamma,
                target_pos=(None if not args.fixed_target else [0.0, 0.0, 1.0]))
            print(f"[train] zeta=auto → {args.zeta:,.0f}  "
                  f"(alpha*d_rms^2/(1-gamma), gamma={args.gamma})")
        else:
            args.zeta = float(args.zeta)

    target_pos = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    randomize  = not args.fixed_target

    # --- 학습용/평가용 환경 (μ 제약은 물리 법칙이므로 두 환경이 동일) ---
    env      = make_env(target_pos, gui=args.gui, episode_len=args.episode_len,
                        eta=args.eta, zeta=args.zeta, randomize_target=randomize,
                        pull_rate=args.pull_rate,
                        mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                        adv_action_mode=args.adv_action_mode,
                        mu_barrier=args.mu_barrier,
                        mu_barrier_radius=args.mu_barrier_radius,
                        target_xy_range=args.target_xy_range,
                        target_z_range=args.target_z_range,
                        fail_radius=args.fail_radius,
                        detect_pfa=args.detect_pfa,
                        detect_tau=args.detect_tau)
    env_eval = make_env(target_pos, gui=False,    episode_len=args.episode_len,
                        eta=args.eta, zeta=args.zeta, randomize_target=randomize,
                        pull_rate=args.pull_rate,
                        mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                        adv_action_mode=args.adv_action_mode,
                        mu_barrier=args.mu_barrier,
                        mu_barrier_radius=args.mu_barrier_radius,
                        target_xy_range=args.target_xy_range,
                        target_z_range=args.target_z_range,
                        fail_radius=args.fail_radius,
                        detect_pfa=args.detect_pfa,
                        detect_tau=args.detect_tau)

    # 탐지 어닐링의 목표 문턱 (최종 P_FA 에 해당하는 c).
    c_final = (JammingDroneEnv.detect_gate(
                   args.detect_pfa, int(args.episode_len * env.CTRL_FREQ))
               if args.detect_pfa else float("inf"))
    if args.detect_pfa and args.detect_anneal > 0:
        print(f"[train] 탐지 어닐링: c {args.detect_c_start:.2f} -> {c_final:.2f} "
              f"(문턱 {args.detect_c_start*env._detect_tau:.3f} -> "
              f"{c_final*env._detect_tau:.3f} m/s), "
              f"warmup {args.detect_warmup:,} + anneal {args.detect_anneal:,} 스텝")

    # 환경 RNG(목표 무작위화) 시드 주입 — 한 번만 주면 이후 reset()들이 그 스트림을
    # 결정론적으로 이어간다. env_eval은 오프셋을 줘서 학습 과제와 평가 과제가
    # 같은 목표 순서를 밟지 않게 한다(평가가 학습 과제를 그대로 재방문하면
    # 일반화가 아니라 암기를 재는 셈이 된다).
    env.reset(seed=args.seed)
    env_eval.reset(seed=args.seed + 10_000)

    # --- 차원 정보 ---
    state_dim = env.observation_space.shape[0]  # 진짜 x 스택 52 (= 13차원 × 4프레임)
    obs_dim   = state_dim                       # 관측 õ 스택도 52 (같은 레이아웃)
    user_dim  = 4   # 프로펠러 4개
    adv_dim   = 3   # 위치 왜곡 3축

    # 적대자 축별 한계 = 환경의 μ 물리 제약과 반드시 일치해야 한다.
    # (액터 출력 스케일·노이즈 스케일·클리핑이 모두 이 벡터를 기준으로 동작)
    mu_box  = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z],
                       dtype=np.float32)
    # ★velocity 모드에서 "행동 한계"는 μ의 박스가 아니라 μ̇의 rate 한계다.
    #   이래야 탐험 노이즈 σ=0.2가 행동 범위의 20%로 정상 스케일된다
    #   (position 모드에서는 0.2×1.0=0.2 m 인데 한 스텝 허용이 0.033 m라 6배였다).
    if args.adv_action_mode == "velocity":
        adv_max = np.full(3, env._pull_rate, dtype=np.float32)
    else:
        adv_max = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z],
                       dtype=np.float32)

    # --- 비대칭 RDDPG 에이전트 생성 ---
    agent = RDDPGAsym(
        state_dim=state_dim,
        obs_dim=obs_dim,
        user_dim=user_dim,
        adv_dim=adv_dim,
        user_max_action=1.0,       # 정규화된 행동 범위
        adv_max_action=adv_max,    # 축별 왜곡 한계 [1.0, 1.0, 0.3] m
        critic_mode=args.critic,   # (a) obs / (b) true / (c) both — 3단 ablation
        twin_reduce=args.twin_reduce,
        actor_update=args.actor_update,  # min(기본) / max / none(단일 critic)
        adv_stochastic=args.adv_stochastic,        # 적대자 가우시안 재정식화
        adv_target_entropy=args.adv_target_entropy,
        adv_episode_z=args.adv_episode_z,          # 에피소드 단위 잠재변수 z
        adv_ep_target_entropy=args.adv_ep_target_entropy,
        critic_loss=args.critic_loss,  # mse(기본) / logbarrier
        eta_lb=args.eta_lb,
        lb_nu=args.lb_nu,
        critic_init_bias=args.critic_init_bias,
        lb_eps=args.lb_eps,
        # TD 타깃 μ̃ rate clip: 환경의 물리 제약(pull_rate×Δt)과 동일한 한계.
        adv_rate_step=(None if args.adv_action_mode == "velocity"
                       else env._pull_rate * env._ctrl_dt),
        adv_action_mode=args.adv_action_mode,
        dt=env._ctrl_dt,
        mu_box=mu_box,
        actor_delay=args.actor_delay,  # 크리틱 워밍업 (warm-start 보호)
        gamma=args.gamma,          # 할인율 (기본 0.99 = RDDPGAsym 기본값과 동일)
        lr_adv=args.lr_adv,        # 적대자 감속(two-timescale) — 아래 인자 설명 참조
    )

    # 체크포인트가 지정되면 이어서 학습.
    if args.load:
        agent.load(args.load)
    # Phase 1 정책 warm-start (--load와 배타적으로 쓰는 것이 자연스럽다):
    # from-scratch로는 기만 하에서 hover 습득에 실패했으므로(1차 학습 진단),
    # "hover는 이미 아는" Phase 1 사용자 액터에서 출발해 기만 대응에 집중시킨다.
    elif args.warmstart:
        agent.warmstart_user(args.warmstart)

    # ---- 워밍업: 버퍼 채우기 ---------------------------------------- #
    # 학습 초반 버퍼가 비어 있으면 배치를 못 만들므로, 먼저 경험을 쌓는다.
    # ★ 사용자 행동의 출처가 warm-start 여부에 따라 다르다:
    #   - warm-start 시: "현재(이식된) 정책 + 탐험 노이즈"로 수집.
    #     균등분포 무작위 RPM은 대부분 즉시 추락 데이터라, 그걸로 크리틱을
    #     초기화하면 hover 정책 근방의 Q를 전혀 모른 채 액터를 밀게 된다
    #     (2차 학습 실패 원인 중 하나). 정책 근방 데이터로 채워야
    #     actor_delay 구간의 policy evaluation이 의미를 갖는다.
    #   - from-scratch 시: 기존대로 균등분포 무작위 (탐험 커버리지 우선).
    # 적대자 쪽은 매 스텝 박스 안 균등분포 무작위 μ를 "요청"하고, 환경이 rate
    # 제약을 걸어 실제로는 부드러운 궤적이 된다 (실제 적용값은 info["mu"]).
    use_policy_warmup = bool(args.warmstart or args.load)
    print(f"[warmup] Collecting {args.warmup_steps} steps "
          f"({'정책+노이즈' if use_policy_warmup else '균등 무작위'}) …")
    state, obs, _ = env.reset()
    for _ in range(args.warmup_steps):
        if use_policy_warmup:
            u = agent.select_user_action(obs, add_noise=True)
        else:
            u = np.random.uniform(-1.0, 1.0, user_dim).astype(np.float32)
        mu_req = np.random.uniform(-adv_max, adv_max).astype(np.float32)
        next_state, next_obs, cost, term, trunc, info = env.step(u, mu_req)
        adv_a = np.array(info["mu_dot" if args.adv_action_mode == "velocity" else "mu"],
                         dtype=np.float32)
        mu_pv = np.array(info["mu_prev"], dtype=np.float32)
        # ★ 버퍼에는 요청값(mu_req)이 아닌 "실제 적용된" μ를 저장한다 —
        #   크리틱은 환경에 실제로 가해진 행동으로 학습해야 하기 때문.
        # 부트스트랩 마스크: 추락(term)일 때만 미래가치 차단. 시간초과(trunc)는 유지.
        agent.store(state, obs, u, adv_a, cost, next_state, next_obs, float(term),
                    adv_mu_prev=mu_pv)
        # 에피소드가 끝나면 리셋, 아니면 상태 이어가기.
        if term or trunc:
            state, obs, _ = env.reset()
        else:
            state, obs = next_state, next_obs

    # ---- 본 학습 루프 ---------------------------------------------- #
    print(f"[train] critic={args.critic}  "
          f"목표={'무작위' if randomize else '고정'}  "
          f"{args.max_episodes} episodes, "
          f"eval every {args.eval_freq}, save every {args.save_freq}")

    # ★예산은 "에피소드 수"가 아니라 "그래디언트 스텝"으로 정하는 편이 안전하다.
    #   학습이 붕괴하면 에피소드가 7~8스텝으로 짧아지는데, 예산이 에피소드 수로
    #   묶여 있으면 회복 전에 소진된다 (2026-08-12 실측: 20초 런이 회복 필요선
    #   205K 스텝의 40%인 72~86K만 밟고 종료). max_steps를 주면 붕괴해도 회복
    #   기회가 보장되고, max_episodes는 무한루프 방지용 상한으로만 작동한다.
    next_save = args.save_freq
    ep = -1
    while True:
        ep += 1
        # ── 탐지 게이트 어닐링 (2026-09-01) ────────────────────────────
        #   고정 문턱이면 적대자가 무작위 초기화 상태(‖μ̇‖≈1.0)에서 첫 스텝에
        #   100% 탐지돼 μ≡0 이 되고, 크리틱이 μ 방향 데이터를 한 번도 못 봐
        #   최대화자가 외삽 영역을 착취하며 발산한다
        #   (실측: 6/6 런 크리틱 손실 5×10¹⁰ · 에피길이 3. 같은 시점 탐지 없음
        #    조건은 1.3×10⁵ · 331 이었다).
        #   문턱을 높게 시작해 목표까지 내린다 — 적대자가 먼저 공격을 배우고,
        #   그 다음 은밀해지는 법을 배운다.
        #   ★평가 환경(env_eval)은 손대지 않는다 — 어닐링은 학습용이다.
        if args.detect_pfa and args.detect_anneal > 0:
            _t = agent._total_it
            _frac = (0.0 if _t <= args.detect_warmup else
                     min(1.0, (_t - args.detect_warmup) / args.detect_anneal))
            env.set_detect_gate(args.detect_c_start
                                + _frac * (c_final - args.detect_c_start))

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
        # 에피소드 단위 잠재변수 z 를 새로 뽑는다 (--adv_episode_z 일 때만 동작).
        # select_adv_action 이 μ=0 을 보고 자동으로도 부르지만, 여기서 명시해 두면
        # "에피소드마다 새 전략을 뽑는다"는 구조가 코드에 드러난다.
        agent.reset_episode()
        ep_cost = 0.0    # 이 에피소드 누적 비용
        n_steps = 0      # 이 에피소드 스텝 수
        done    = False

        # ★domain randomization: 확률 p로 이 에피소드 전체를 "무작위 박스 모서리
        #   스크립트 공격"으로 대체한다 (--dr_corner_prob).
        #   동기: 학습된 적대자는 에피소드마다 한 방향만 파고들어(실측: 30에피소드 중
        #   29번 같은 모서리) 나머지 방향이 무방비로 남는다. 8모서리 전수 조사에서
        #   최악/최선 비가 RDDPG 3.6배 vs TD3 1.4배였다.
        #   ★시작점만 흔드는 것으로는 부족하다 — 적대자가 1.7초면 자기 선호 방향으로
        #   되돌아가므로 20초 에피소드의 8%만 노출된다. 에피소드 전체를 바꿔야 한다.
        dr_ep = (args.dr_corner_prob > 0.0
                 and np.random.rand() < args.dr_corner_prob)
        if dr_ep:
            dr_spoofer = CornerSpoofer(mu_max_xy=env._mu_max_xy,
                                       mu_max_z=env._mu_max_z)
            dr_spoofer.reset()

        # --- 한 에피소드 진행 ---
        while not done:
            # ★ 비대칭 행동 선택 (탐험 노이즈 포함):
            #   사용자 → 관측 õ (배포 조건), 적대자 → 진짜 상태 x (god-view).
            u  = agent.select_user_action(obs, add_noise=True)
            if dr_ep:
                # 스크립트 스푸퍼는 "목표 μ"를 내므로 velocity 모드에서는 μ̇로 변환.
                # 버퍼에는 아래에서 info["mu_dot"](실제 실행값)을 저장하므로
                # 적대자 크리틱은 이 궤적도 올바르게 학습한다.
                tgt = dr_spoofer.step()
                mu  = (env.mu_dot_from_target(tgt)
                       if args.adv_action_mode == "velocity" else tgt)
            else:
                mu = agent.select_adv_action(state, add_noise=True,
                                             mu=env._mu.copy())
            next_state, next_obs, cost, term, trunc, info = env.step(u, mu)
            done = term or trunc

            # 실제 적용된 행동 (환경 제약 통과 후) — 모드에 따라 μ 또는 μ̇.
            mu_exec = np.array(info["mu_dot" if args.adv_action_mode == "velocity"
                                    else "mu"], dtype=np.float32)
            mu_pv   = np.array(info["mu_prev"], dtype=np.float32)

            # 경험 저장 후 그래디언트 1스텝.
            # 부트스트랩 마스크는 추락(term)만 사용. 시간초과(trunc)는 미래가치 유지.
            agent.store(state, obs, u, mu_exec, cost,
                        next_state, next_obs, float(term), adv_mu_prev=mu_pv)
            step_metrics = agent.train()

            # 적대자 왜곡 크기 ‖μ‖ 추이 기록 (검증 기준 4: clip 경계에 붙박이면
            # cost 부호/η 문제 신호, 0에 붙박이면 η 과대 신호. 전략적으로 변해야 정상).
            step_metrics["mu_norm"] = float(np.linalg.norm(mu_exec))
            logger.step(step_metrics)

            ep_cost += cost
            n_steps += 1
            state, obs = next_state, next_obs

        extra = {}   # 이 에피소드의 추가 기록(평가 지표 등)

        # --- 주기적 평가 (unseen 무작위 기만 + μ=0 기본기 점검) ---
        if (ep + 1) % args.eval_freq == 0:
            extra = evaluate(env_eval, agent, n_episodes=args.eval_episodes)
            print(f"  [eval]  ep={ep+1:5d}  "
                  f"기만: cost={extra['eval_track_cost']:+.2f} "
                  f"bias={extra['eval_bias']:.3f}m "
                  f"crash={extra['eval_crash_rate']*100:.0f}%  │  "
                  f"μ=0: cost={extra['eval_clean_cost']:+.2f} "
                  f"crash={extra['eval_clean_crash']*100:.0f}%  │  "
                  f"드리프트: bias={extra['eval_drift_bias']:.3f}m "
                  f"crash={extra['eval_drift_crash']*100:.0f}%")

        # --- 에피소드 지표 기록 (CSV 한 행) ---
        row = logger.episode_end(ep, ep_cost, n_steps,
                                 extra=extra if extra else None)

        # --- 주기적 콘솔 출력 ---
        if (ep + 1) % args.log_freq == 0:
            cl = row.get("mean_critic_loss", float("nan"))
            al = row.get("mean_actor_loss",  float("nan"))
            mn = row.get("mean_mu_norm",     float("nan"))
            print(f"[train] ep={ep+1:5d}  steps={n_steps:4d}  "
                  f"cost={ep_cost:+8.2f}  "
                  f"critic={cl:.4f}  actor={al:.4f}  ‖μ‖={mn:.3f}")

        # --- 주기적 체크포인트 저장 ---
        # ★스텝 기준. 에피소드 기준으로 저장하면 붕괴가 길었던 런일수록 후보가
        #   많아져(실측 47 vs 17 vs 5) 모델 선택에서 유리해진다 — 후보가 많을수록
        #   우연히 좋아 보이는 하나를 뽑을 확률이 오른다. 같은 스텝 예산을 준
        #   런들이 같은 개수의 후보를 갖도록 스텝으로 센다.
        while agent._total_it >= next_save:
            agent.save(os.path.join(ckpt_dir,
                                    f"rddpg_asym_s{next_save//1000}k.pt"))
            next_save += args.save_freq

    # --- 마무리: 최종 모델 저장 및 자원 정리 ---
    agent.save(os.path.join(ckpt_dir, "rddpg_asym_final.pt"))
    logger.close()
    env.close()
    env_eval.close()
    print("[train] Done.")


# ------------------------------------------------------------------ #

if __name__ == "__main__":
    # 커맨드라인 인자 정의 (모든 하이퍼파라미터를 실행 시 조절 가능).
    p = argparse.ArgumentParser()
    p.add_argument("--critic",        default="both", choices=["obs", "true", "both"],
                   help="크리틱 입력 (3단 ablation): obs=(a) 대칭 baseline / "
                        "true=(b) state-only 비대칭(biased baseline) / "
                        "both=(c) unbiased 비대칭 concat(x,õ) (본안, 기본값)")
    p.add_argument("--run_name",      default=None,            # 로그 폴더 이름
                   help="로그/체크포인트 하위 폴더 이름 (기본: phase2_<critic>)")
    p.add_argument("--fixed_target",  action="store_true",
                   help="목표 무작위화를 끄고 고정 목표 (0,0,1)로 학습 "
                        "(구 실험 재현용 — 기본은 무작위화 켜짐)")
    p.add_argument("--log_dir",       default="logs",          # 로그 루트
                   help="로그 최상위 디렉토리")
    p.add_argument("--max_episodes",  type=int,   default=3000,   # 총 학습 에피소드
                   help="총 학습 에피소드 수")
    # 그래디언트 스텝 기준 예산 (지정 시 max_episodes는 안전 상한으로만 작동).
    p.add_argument("--max_steps",     type=int,   default=None,
                   help="총 그래디언트 스텝 목표. 지정하면 이 값에 도달할 때까지 "
                        "학습하며 max_episodes는 상한으로만 쓰인다")
    p.add_argument("--dr_corner_prob", type=float, default=0.0,
                   help="확률 p로 에피소드 전체를 무작위 박스 모서리 스크립트 공격으로 "
                        "대체 (domain randomization). 0=사용 안 함")
    p.add_argument("--warmup_steps",  type=int,   default=1000,   # 워밍업 스텝
                   help="학습 전 무작위로 모을 전이 수")
    p.add_argument("--eval_freq",     type=int,   default=100,    # 평가 주기(에피소드)
                   help="몇 에피소드마다 평가할지")
    p.add_argument("--eval_episodes", type=int,   default=5,      # 평가 에피소드 수
                   help="평가 시 돌릴 에피소드 수")
    p.add_argument("--save_freq",     type=int,   default=50_000, # 체크포인트 주기[스텝]
                   help="몇 에피소드마다 체크포인트를 저장할지")
    p.add_argument("--log_freq",      type=int,   default=10,     # 콘솔 출력 주기
                   help="몇 에피소드마다 콘솔에 진행상황을 출력할지")
    p.add_argument("--episode_len",   type=float, default=8.0,    # 에피소드 길이[초]
                   help="에피소드 최대 길이(초)")
    p.add_argument("--gui",           action="store_true",        # GUI 표시 여부
                   help="PyBullet GUI 창 표시 (디버깅용, 느림)")
    p.add_argument("--load",          default=None,
                   help="이어서 학습할 체크포인트 경로")
    p.add_argument("--mu_barrier",        type=float, default=0.0,
                   help="적대자 배리어 η_b. 비용에 +η_b·log(1−‖μ‖²/R²) 추가. "
                        "0이면 OFF(기존 동작과 완전 동일). 내부해 m*=√(R²−η_b/(α−η²))")
    p.add_argument("--mu_barrier_radius", type=float, default=1.2,
                   help="배리어 반경 R = 이 값 × 박스 대각. ★1.0보다 커야 한다★ "
                        "(같으면 도달 가능 지점에서 log(0)=−∞)")
    p.add_argument("--eta",           type=float, default=10.0,   # H∞ 왜곡항 계수
                   help="비용의 η (−η²‖μ‖²). 논문 Table A.3 값 10 (기본)")
    p.add_argument("--warmstart",     default=None,
                   help="Phase 1 RDDPG 체크포인트 경로 — 사용자 액터만 가져와 "
                        "초기화 (from-scratch hover 습득 실패 대책)")
    p.add_argument("--actor_delay",   type=int, default=20000,
                   help="크리틱 워밍업: 처음 N 그래디언트 스텝은 크리틱만 학습 "
                        "(무작위 초기화 크리틱이 warm-start 액터를 파괴하는 것 "
                        "방지 — 2차 학습 진단). 기본 20000 ≈ 약 100 에피소드")
    p.add_argument("--twin_reduce",   default="min", choices=["min", "max", "none"],
                   help="TD 타깃의 쌍둥이 축약. min=기본(Phase 2와 동일) / "
                        "max=이 과제에선 파국적(ζ 초과 시 자살 유인, 2026-08-03 실증) / "
                        "none=단일 critic(Q1만)")
    p.add_argument("--gamma",         type=float, default=0.99,
                   help="할인율 γ (논문값 0.99). 유효 지평 1/(1−γ) = 100스텝 = 3.33초. "
                        "★비용이 거리에 대해 조밀·단조라 근시안의 해가 작다 — 매 스텝 "
                        "목표에 가까워지면 α‖e‖²가 즉시 줄어들므로 도착을 '볼' 필요가 "
                        "없다. 과제를 크게 키울 때만 재검토할 것. "
                        "--zeta auto 의 유도식에도 이 값이 들어간다")
    p.add_argument("--zeta",          default=None,
                   help="추락 페널티 ζ. 숫자 또는 'auto'. 미지정이면 환경 기본값(10000). "
                        "ζ가 작으면 '지금 추락'이 더 싸지는 자살 임계값이 생긴다 — "
                        "Phase 2는 1000으로 학습했으므로 그 재현 시에만 1000 지정. "
                        "'auto' = JammingDroneEnv.derive_zeta(과제 규모, γ) 로 유도한 "
                        "중립점 α·d_rms²/(1−γ) — 추락과 '포기'의 비용이 같아지는 값. "
                        "★과제 규모를 바꿀 때는 ζ 도 반드시 함께 바꿔야 한다: "
                        "비행 비용은 거리의 세제곱으로 커지는데 ζ 는 상수라, "
                        "그대로 두면 자살이 최적이 된다 (2026-08-28 실측: 8런 전부 미이륙)")
    p.add_argument("--critic_loss",   default="mse", choices=["mse", "logbarrier"],
                   help="critic 손실. mse=기존 Bellman MSE / "
                        "logbarrier=LP 정식화의 로그 배리어 (Phase 3)")
    p.add_argument("--eta_lb",        type=float, default=0.015,
                   help="log-barrier 가중치 η (논문 DDPG 설정 0.015). 스텝당 편향 = +η")
    p.add_argument("--lb_eps",        type=float, default=1e-6,
                   help="relaxed log-barrier의 선형 확장 임계값 ε. 실행불가능(z≤0) "
                        "영역의 복귀 기울기가 1/ε 이므로, 작을수록 강하게 밀어내지만 "
                        "소수의 위반 샘플이 전체 그래디언트를 지배할 수 있다")
    p.add_argument("--lb_nu",         type=float, default=100.0,
                   help="log-barrier 실행불가능 영역의 선형 기울기 ν (논문 설정 100)")
    p.add_argument("--critic_init_bias", type=float, default=None,
                   help="critic 출력 bias κ — 시작 시 Q≡κ 상수로 두어 log-barrier의 "
                        "strictly feasible 초기해를 만든다 (논문 Algorithm 2). "
                        "비용 설정에선 κ > ζ 필요. logbarrier 사용 시 반드시 지정")
    # ★μ 변화율 한계 [m/s]. 기본 1.0은 드론의 탐지 하한(실측 0.105 m/s)의 약 10배라
    #   실제 스푸퍼라면 EKF innovation test에 걸린다(Phase2_재검증 부록 B).
    #   낮추면 적대자가 약해지는 동시에 위협 모델이 현실화된다.
    # ★논문 Algorithm 1은 동시(simultaneous), Section 4 이론은 교대(alternating)로
    #   서로 다르다. 동시 GDA는 안장점 문제에서 순환·발산이 알려져 있다.
    p.add_argument("--adv_stochastic", action="store_true",
                   help="적대자 정책을 가우시안으로 재정식화 (SAC식 엔트로피 정규화). "
                        "결정론적 정책은 혼합전략을 표현할 수 없어 8모서리 중 하나로 "
                        "붕괴한다(집중도 0.71~0.89, 완전균등 0.125). η를 없애도 남는 "
                        "현상이므로 원인은 H∞ 항이 아니라 결정론성이다.")
    p.add_argument("--adv_episode_z", action="store_true",
                   help="에피소드 단위 잠재변수 z 를 μ̇ 평균에 더한다 (--adv_stochastic 필요). "
                        "스텝 단위 노이즈는 적분에서 √T 로 상쇄돼(T=43, √43=6.6) 평균이 "
                        "방향을 결정하지만, 에피소드당 한 번 뽑은 z 는 T 배로 누적돼 "
                        "평균과 대등해진다 — 에피소드마다 다른 방향에 커밋한다.")
    p.add_argument("--adv_ep_target_entropy", type=float, default=None,
                   help="z 성분의 목표 엔트로피. 기본은 σ_ep=0.5 에 해당하는 값 "
                        "(43스텝 누적에서 z 성분이 평균 성분과 대등해지는 지점).")
    p.add_argument("--adv_target_entropy", type=float, default=None,
                   help="목표 엔트로피. 기본 None이면 SAC 관례 −adv_dim(=−3). "
                        "α는 이 목표를 맞추도록 자동 조정된다.")
    p.add_argument("--actor_update",  default="simultaneous",
                   choices=["simultaneous", "alternating"],
                   help="액터 갱신: simultaneous=논문 알고리즘 / alternating=논문 이론")
    # ★기만 크기 상자 — ‖μ‖가 곧 드론의 정상상태 위치 오차가 된다.
    # ── 과제 규모 (2026-08-28) ─────────────────────────────────────────
    # 기존 기본값은 목표가 중앙 1.5 m 거리라 드론이 1.7초에 도달하고 20초의
    # 91%가 제자리 유지였다. 그 규모에서는 기만 상자 대각(1.446 m)이 임무 전체
    # 규모와 같아(0.94배) 공격자에게 "최대한 밀기"가 항상 최적이 된다 —
    # 내부 최적점이 생길 구조적 여지가 없다. 셋은 반드시 함께 움직인다.
    p.add_argument("--target_xy_range", type=float, default=None,
                   help="목표 |x|,|y| 상한 [m]. 미지정이면 환경 기본값 1.5")
    p.add_argument("--target_z_range", type=float, nargs=2, default=None,
                   metavar=("LO", "HI"),
                   help="목표 z 범위 [m]. 미지정이면 환경 기본값 (0.5, 1.5)")
    p.add_argument("--fail_radius", type=float, default=None,
                   help="실패 판정 반경 [m]. 미지정이면 환경 기본값 5.0. "
                        "★최대 초기 오차보다 반드시 커야 한다")
    # ── 스푸핑 탐지 (2026-09-01) ─────────────────────────────────────
    #   문턱은 τ(실측 1σ 잡음)와 에피소드 길이에서 산수로 따라오고, 우리가 고르는
    #   것은 "임무 한 번에 헛경보 몇 %를 허용할 것인가" 하나뿐이다.
    #   설계 지도(eval/pfa_map.py, 상자 제거 조건) 결과 0.001 이 3/3 정책에서
    #   유일하게 합격했다 — 최적 속도 0.15~0.20 m/s (τ의 1.4~1.9배).
    #   ★상자와 함께 쓰면 이중으로 묶여 공격이 과도하게 약해진다. 상자를 열 것.
    p.add_argument("--detect_pfa", type=float, default=None,
                   help="임무당 오탐률. None/0 이면 탐지 없음(기존 동작)")
    p.add_argument("--detect_tau", type=float, default=None,
                   help="μ̇ 추정의 1σ 잡음 [m/s]. None이면 실측값 0.105")
    p.add_argument("--detect_c_start", type=float, default=12.5,
                   help="탐지 어닐링 시작 문턱 c (τ 배수). 기본 12.5 = 문턱 1.31 m/s "
                        "로 적대자 행동 상한(1.0)보다 높아 사실상 탐지 없음")
    p.add_argument("--detect_warmup", type=int, default=300000,
                   help="이 스텝까지 시작 문턱 유지 — 적대자가 먼저 공격을 배운다")
    p.add_argument("--detect_anneal", type=int, default=700000,
                   help="warmup 이후 이 스텝에 걸쳐 목표 문턱까지 선형 하강. "
                        "0이면 어닐링 없이 처음부터 목표 문턱 (발산 위험)")
    p.add_argument("--adv_action_mode", default="position",
                   choices=["position", "velocity"],
                   help="적대자 행동의 의미: position=μ / velocity=μ̇ [m/s]. "
                        "velocity면 rate 제약이 행동 공간에 흡수돼 탐험 노이즈가 "
                        "정상 스케일되고 시간 상관이 자동으로 생긴다")
    p.add_argument("--mu_max_xy",     type=float, default=None,
                   help="수평 기만 한계 [m] (기본 None=환경값 1.0)")
    p.add_argument("--mu_max_z",      type=float, default=None,
                   help="수직 기만 한계 [m] (기본 None=환경값 0.3)")
    p.add_argument("--pull_rate",     type=float, default=None,
                   help="μ 변화율 한계 [m/s] (기본 None=환경 기본값 1.0)")
    p.add_argument("--seed",          type=int,   default=0,
                   help="학습 시드 (numpy/torch/환경 목표무작위화 모두 고정). "
                        "복수 seed 실험 시 이 값만 바꿔 재현 가능하게 반복할 것")
    p.add_argument("--lr_adv",        type=float, default=1e-4,
                   help="적대자 액터 학습률. 무작위 목표 과제에서 zero-sum 순환이 "
                        "수렴하지 않을 때(2026-07-13 파일럿 진단) 사용자보다 "
                        "느리게(예: 2.5e-5) 두는 two-timescale 감속이 안정화 수단 "
                        "— 적대자가 천천히 강해져 사용자가 따라갈 시간을 확보. "
                        "★ ablation 공정성: (a)/(b)/(c)에 반드시 같은 값 사용")
    main(p.parse_args())
