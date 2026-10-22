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
import hashlib
import json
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
from robust_uav_rl.training_dr import episode_spoofer
from robust_uav_rl.utils.run_manifest import write_run_manifest


# ------------------------------------------------------------------ #

def _parse_rho(v):
    """--spoof_velocity 를 환경이 받는 형태로.  "random" 은 그대로, 나머지는 실수.
       ★환경 쪽에 검증(문자열은 "random" 만, 실수는 [0,1])이 있으므로 오타는 거기서 걸린다."""
    if isinstance(v, str) and v.strip().lower() == "random":
        return "random"
    return float(v)


# ─────────────────────────────────────────────────────────────────────────── #
#  환경 센서·상자 인자의 단일 출처
#
#  ★왜 함수로 묶는가
#      같은 인자 묶음이 학습·평가 환경 6곳(train_phase2 ×2, train_phase2_td3 ×2,
#      train_best_response ×2)에 필요하다.  각 호출부에 손으로 쓰면 한 곳만
#      빠져도 **에러 없이** 다른 실험이 된다 — 이 저장소에서 두 번 발생했다
#      (load_policy / select_checkpoint 통합 누락).  출처를 하나로 만든다.
#
#  ★train_phase2 자신은 add_env_sensor_args 를 쓰지 않는다
#      이미 상세한 help 를 갖춘 정의를 인라인으로 갖고 있고, 그것을 옮기면
#      기존 동작을 건드릴 위험이 있다.  대신 두 정의가 어긋나지 않는지
#      확인하는 표류 시험(scratchpad/argdrift.py)을 둔다.
# ─────────────────────────────────────────────────────────────────────────── #

ENV_SENSOR_ARGS = (
    "eps_yaw_rate", "sensor_noise_p", "sensor_noise_v", "imu_noise",
    "imu_bias_sd", "baro_noise", "spoof_velocity", "kf_q_mudot",
    "estimator", "q_nu_ddot", "no_estimator_box", "estimator_clip",
    "no_fuse_position", "pos_window", "pos_ref_window",
    "baro_weight", "baro_window", "imu_bias_frame", "no_mu_clip",
)


def env_sensor_kwargs(args):
    """args → make_env 의 센서·상자 키워드.  6개 호출부가 모두 이것을 쓴다."""
    return dict(
        mu_clip=not args.no_mu_clip,
        eps_yaw_rate=args.eps_yaw_rate,
        sensor_noise_p=args.sensor_noise_p,
        sensor_noise_v=args.sensor_noise_v,
        imu_noise=args.imu_noise,
        imu_bias_sd=args.imu_bias_sd,
        baro_noise=args.baro_noise,
        spoof_velocity=_parse_rho(args.spoof_velocity),
        kf_q_mudot=args.kf_q_mudot,
        estimator=args.estimator,
        q_nu_ddot=args.q_nu_ddot,
        estimator_box=not args.no_estimator_box,
        estimator_clip=args.estimator_clip,
        fuse_position=not args.no_fuse_position,
        pos_window=args.pos_window,
        pos_ref_window=args.pos_ref_window,
        baro_weight=args.baro_weight,
        baro_window=args.baro_window,
        imu_bias_frame=args.imu_bias_frame,
    )


def add_env_sensor_args(p):
    """env_sensor_kwargs 와 짝을 이루는 argparse 등록 (TD3·BR 용).
       기본값은 train_phase2 의 정의와 반드시 같아야 한다 — 표류 시험이 확인한다."""
    p.add_argument("--no_mu_clip",        action="store_true",
                   help="★상자(축별 크기 한계) 제거. rate 한계만 남으므로 도달 "
                        "가능 최대는 pull_rate × episode_len. --mu_max_xy/z 는 "
                        "그대로 둘 것(대본 공격자 진폭 단위). 센서 모드와 함께 "
                        "쓰려면 --no_estimator_box 도 줄 것.")
    p.add_argument("--eps_yaw_rate",      type=float, default=0.0,
                   help="요 각속도 벌점 ε_ω. 비용에 ε_ω·ω_z² 를 더한다. "
                        "0=기존 동작, 물리 교정값 0.051. "
                        "★비교하는 모든 팔에 같은 값을 줄 것.")
    p.add_argument("--sensor_noise_p",    type=float, default=0.0,
                   help="GPS 위치 잡음 σ_p [m]. >0 이면 센서 모델·μ 추정기가 "
                        "켜지고 상태가 13→17 차원(관측 52→68)이 된다.")
    p.add_argument("--sensor_noise_v",    type=float, default=0.05,
                   help="GPS 속도(도플러) 잡음 σ_v [m/s]")
    p.add_argument("--imu_noise",         type=float, default=0.02,
                   help="관성 속도 백색잡음 σ_i [m/s]")
    p.add_argument("--imu_bias_sd",       type=float, default=0.02,
                   help="★가속도계 바이어스 표준편차 σ_b [m/s²] (에피소드 상수). "
                        "방해항 ν = ∫drift dt = σ_b × 200 [m] 를 정하므로 μ 추정 "
                        "가능성 자체를 결정한다. 0.02 = 공장 교정 후 원시 바이어스, "
                        "0.002 = GPS 보조로 온라인 추정·제거한 뒤의 잔여값. "
                        "0.02 에서는 방해항 4.0 m 가 신호(0.1~1.4 m)를 압도해 "
                        "추정기가 폐기보다 나쁘다(실측 2.448 vs 1.414).")
    p.add_argument("--baro_noise",        type=float, default=0.2,
                   help="기압계 고도 잡음 σ_a [m]")
    p.add_argument("--spoof_velocity",    default="1.0",
                   help="속도 채널 기만 비율 ρ ∈ [0,1], 또는 \"random\" "
                        "(에피소드마다 U[0,1]).")
    p.add_argument("--kf_q_mudot",        type=float, default=1e-2,
                   help="μ̇ 과정잡음. rhofree 에서는 1e0 이 튜닝 최적값.")
    p.add_argument("--estimator",         type=str,   default="kf",
                   choices=["kf", "rhofree", "int", "none"],
                   help="μ 추정기 종류. rhofree = ρ 무관 항등식 기반.")
    p.add_argument("--q_nu_ddot",         type=float, default=3e-1,
                   help="rhofree 방해항 ν̈ 의 과정잡음.")
    p.add_argument("--no_estimator_box",  action="store_true",
                   help="추정치 μ̂ clip 을 끈다. --no_mu_clip 과 함께 쓸 때 필수.")
    p.add_argument("--estimator_clip",    type=float, default=None,
                   help="μ̂ clip 반경 [m]. None 이면 기만 상자를 쓴다.")
    p.add_argument("--no_fuse_position",  action="store_true",
                   help="검사 B(위치 채널) 융합을 끈다.")
    p.add_argument("--pos_window",        type=int,   default=60,
                   help="검사 B 이동평균 창 [스텝]")
    p.add_argument("--pos_ref_window",    type=int,   default=10,
                   help="검사 B 기준점 구간 [스텝]. 1 ≤ W0 ≤ W")
    p.add_argument("--baro_weight",       type=float, default=1.0,
                   help="검사 C(기압계) 가중. 1.0 = z 를 통째로 대체")
    p.add_argument("--baro_window",       type=int,   default=60,
                   help="검사 C 이동평균 창 [스텝]")
    p.add_argument("--imu_bias_frame",    default="body", choices=["body", "nav"],
                   help="가속도계 바이어스 좌표계")
    return p


def make_env(target_pos, gui=False, episode_len=8.0, eta=10.0, eta_dot=0.0,
             randomize_target=True, zeta=None, pull_rate=None,
             mu_max_xy=None, mu_max_z=None, mu_clip=True,
             adv_action_mode="position",
             mu_barrier=0.0, mu_barrier_radius=1.2, eps_yaw_rate=0.0,
             sensor_noise_p=0.0, sensor_noise_v=0.05, imu_noise=0.02,
             imu_bias_sd=0.02, baro_noise=0.2,
             spoof_velocity=True, kf_q_mudot=1e-2,
             estimator="kf", q_nu_ddot=3e-1,
             estimator_box=True, estimator_clip=None,
             fuse_position=True, pos_window=60, pos_ref_window=10,
             baro_weight=1.0, baro_window=60, imu_bias_frame="body",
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
        eta_dot=eta_dot,   # μ̇ 벌점 (0 = 끔). 환경 생성자 주석 참조
        zeta=zeta,   # None이면 환경 기본값(ZETA)
        randomize_target=randomize_target,
        # ★적대자 약화/현실화 손잡이 — 탐지 하한 0.105 m/s 대비 배수를 정한다.
        pull_rate=pull_rate,
        # ★기만 크기 상자. 드론은 target+μ 에 정착하므로 ‖μ‖가 곧 정상상태
        #   위치 오차다. 기본 [±1.0,±1.0,±0.3](노름 1.446)은 실패 반경 5m의 29%로
        #   외란이 과도하다는 판단(2026-08-06). None이면 환경 기본값.
        mu_max_xy=mu_max_xy,
        mu_max_z=mu_max_z,
        # ★상자(축별 크기 한계) 적용 여부. False 면 rate 한계만 남는다
        #   (도달 가능 최대 = pull_rate × episode_len).
        #   mu_max_xy/z 는 지우지 않는다 — DR·평가의 대본 공격자 진폭 단위이자
        #   추정기 clip 한계로 계속 쓰이기 때문이다. 그것까지 키우면
        #   "상자 제거"가 아니라 "공격 증폭"이 된다.
        mu_clip=mu_clip,
        adv_action_mode=adv_action_mode,
        # ★적대자 배리어 (기본 0 = OFF, 기존 동작과 완전 동일).
        #   경계해가 만드는 세 병리(η 스위치화 / clip 야코비안 0 / tanh 포화)를
        #   최적해를 내부로 옮겨 해소한다. 환경 docstring 참조.
        mu_barrier=mu_barrier,
        mu_barrier_radius=mu_barrier_radius,
        eps_yaw_rate=eps_yaw_rate,
        sensor_noise_p=sensor_noise_p,
        # ★센서 잡음 모수 — 지금까지 CLI 에 없어서 실험에서 바꿀 수 없었다.
        #   특히 imu_bias_sd 가 방해항 ν = ∫drift dt = σ_b × 200 [m] 를 정한다:
        #     σ_b=0.02  → 4.0 m  (신호 μ 는 0.1~1.4 m → 식별 불가)
        #     σ_b=0.002 → 0.4 m  (GPS 보조로 바이어스를 추정·제거한 뒤의 잔여값)
        #   즉 이 한 모수가 μ 추정 가능성 자체를 결정한다.
        sensor_noise_v=sensor_noise_v,
        imu_noise=imu_noise,
        imu_bias_sd=imu_bias_sd,
        baro_noise=baro_noise,
        spoof_velocity=spoof_velocity,
        kf_q_mudot=kf_q_mudot,
        # ★추정기 종류. "rhofree" 는 ρ(속도채널 반영 비율)에 무관한 항등식
        #   w ≡ ∫r_v dt + Z = μ + ν + 잡음 을 측정으로 쓰므로 ρ 를 몰라도 된다
        #   (실측: kf 는 ρ 에 따라 램프 오차가 127.1% 변하고, rhofree 는 1.1%).
        estimator=estimator,
        q_nu_ddot=q_nu_ddot,
        estimator_box=estimator_box,
        estimator_clip=estimator_clip,
        fuse_position=fuse_position,
        pos_window=pos_window,
        pos_ref_window=pos_ref_window,
        baro_weight=baro_weight,
        baro_window=baro_window,
        imu_bias_frame=imu_bias_frame,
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
                        eta=args.eta, eta_dot=args.eta_dot,
                        zeta=args.zeta, randomize_target=randomize,
                        pull_rate=args.pull_rate,
                        mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                        adv_action_mode=args.adv_action_mode,
                        mu_barrier=args.mu_barrier,
                        mu_barrier_radius=args.mu_barrier_radius,
                        # ★환경 센서·상자 인자는 단일 출처에서 온다.
                        #   손으로 나열하면 한 곳만 빠져도 조용히 다른 실험이 된다.
                        **env_sensor_kwargs(args),
                        target_xy_range=args.target_xy_range,
                        target_z_range=args.target_z_range,
                        fail_radius=args.fail_radius,
                        detect_pfa=args.detect_pfa,
                        detect_tau=args.detect_tau)
    env_eval = make_env(target_pos, gui=False,    episode_len=args.episode_len,
                        eta=args.eta, eta_dot=args.eta_dot,
                        zeta=args.zeta, randomize_target=randomize,
                        pull_rate=args.pull_rate,
                        mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                        adv_action_mode=args.adv_action_mode,
                        mu_barrier=args.mu_barrier,
                        mu_barrier_radius=args.mu_barrier_radius,
                        # ★환경 센서·상자 인자는 단일 출처에서 온다.
                        #   손으로 나열하면 한 곳만 빠져도 조용히 다른 실험이 된다.
                        **env_sensor_kwargs(args),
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
    write_run_manifest(run_dir, args, env)

    # --- 차원 정보 ---
    state_dim = env.observation_space.shape[0]  # 진짜 x 스택 52 (= 13차원 × 4프레임)
    obs_dim   = state_dim                       # 관측 õ 스택도 52 (같은 레이아웃)
    user_dim  = 4   # 프로펠러 4개
    adv_dim   = 3   # 위치 왜곡 3축

    # 적대자 축별 한계 = 환경의 μ 물리 제약과 반드시 일치해야 한다.
    # (액터 출력 스케일·노이즈 스케일·클리핑이 모두 이 벡터를 기준으로 동작)
    # ★--no_mu_clip 이면 환경이 크기 상한을 걸지 않으므로 에이전트의 TD 타깃
    #   clip 도 걸려서는 안 된다(걸리면 에이전트가 환경보다 좁은 게임을 푼다).
    #   rate 한계만 남으므로 도달 가능 최대는 pull_rate × episode_len 이다.
    #   유한한 값을 주는 이유: torch.clamp 에 inf 를 넣으면 이후 연산에서
    #   0×inf = NaN 이 생길 수 있다.
    if args.no_mu_clip:
        mu_box = np.full(3, float(env._pull_rate) * float(args.episode_len),
                         dtype=np.float32)
    else:
        mu_box = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z],
                          dtype=np.float32)
    # ★velocity 모드에서 "행동 한계"는 μ의 박스가 아니라 μ̇의 rate 한계다.
    #   이래야 탐험 노이즈 σ=0.2가 행동 범위의 20%로 정상 스케일된다
    #   (position 모드에서는 0.2×1.0=0.2 m 인데 한 스텝 허용이 0.033 m라 6배였다).
    if args.adv_action_mode == "velocity":
        adv_max = np.full(3, env._pull_rate, dtype=np.float32)
    else:
        # position 모드에서는 행동이 곧 μ 이므로 mu_box 와 반드시 같아야 한다.
        # (기본 설정에서는 위 else 분기와 같은 값 → 기존 동작 그대로)
        adv_max = mu_box.copy()

    # --- 비대칭 RDDPG 에이전트 생성 ---
    agent = RDDPGAsym(
        state_dim=state_dim,
        obs_dim=obs_dim,
        buffer_size=args.buffer_size,
        device=args.device,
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
        critic_adv_projection=args.critic_adv_projection,
        dt=env._ctrl_dt,
        mu_box=mu_box,
        actor_delay=args.actor_delay,  # 크리틱 워밍업 (warm-start 보호)
        lr_actor=args.lr_actor,
        policy_freq=args.policy_freq,
        actor_anchor_coef=args.actor_anchor_coef,
        actor_grad_clip=args.actor_grad_clip,
        actor_residual_scale=args.actor_residual_scale,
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
        # ★프레임 수를 넘긴다 — 센서 모드에서 52 → 68 로 늘어난 입력을
        #   프레임 단위로 0 채워 확장할 때 필요하다 (프레임 수는 형상만으로
        #   유일하게 정해지지 않는다).
        agent.warmstart_user(args.warmstart, n_frames=env._n_frames)
        if args.warmstart_critic:
            agent.warmstart_critic(args.warmstart_critic)

    # Candidate zero: preserves the exact common actor before any critic gradient.
    # Validation may select this if fine-tuning only damages nominal flight.
    agent.save(os.path.join(ckpt_dir, "rddpg_asym_init.pt"))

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
    if args.matched_warmup_rng and use_policy_warmup:
        raise ValueError("--matched_warmup_rng diagnostic requires from-scratch warmup")
    if args.matched_warmup_rng:
        user_seed = np.random.SeedSequence([int(args.seed), 7101]).generate_state(1)[0]
        attack_seed = np.random.SeedSequence([int(args.seed), 7102]).generate_state(1)[0]
        warmup_user_rng = np.random.RandomState(user_seed)
        warmup_attack_rng = np.random.RandomState(attack_seed)
    else:
        warmup_user_rng = warmup_attack_rng = np.random
    warmup_hashes = {k: hashlib.sha256() for k in ("user_action", "attack_request", "transition")}
    warmup_terms = 0
    warmup_request_norm = warmup_executed_norm = 0.0
    print(f"[warmup] Collecting {args.warmup_steps} steps "
          f"({'정책+노이즈' if use_policy_warmup else '균등 무작위'}) …")
    state, obs, _ = env.reset()
    for _ in range(args.warmup_steps):
        if use_policy_warmup:
            u = agent.select_user_action(obs, add_noise=True)
        else:
            u = warmup_user_rng.uniform(-1.0, 1.0, user_dim).astype(np.float32)
        mu_req = (np.zeros(3, dtype=np.float32) if args.warmup_attack == "none" else
                  warmup_attack_rng.uniform(-adv_max, adv_max).astype(np.float32))
        next_state, next_obs, cost, term, trunc, info = env.step(u, mu_req)
        adv_a = np.array(info["mu_dot" if args.adv_action_mode == "velocity" else "mu"],
                         dtype=np.float32)
        mu_pv = np.array(info["mu_prev"], dtype=np.float32)
        warmup_hashes["user_action"].update(u.tobytes())
        warmup_hashes["attack_request"].update(mu_req.tobytes())
        for value in (state, obs, u, adv_a, np.asarray([cost, float(term)], np.float32),
                      next_state, next_obs, mu_pv):
            warmup_hashes["transition"].update(np.asarray(value, np.float32).tobytes())
        warmup_terms += int(term)
        warmup_request_norm += float(np.linalg.norm(mu_req))
        warmup_executed_norm += float(np.linalg.norm(adv_a))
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

    warmup_audit = dict(steps=args.warmup_steps, attack=args.warmup_attack,
                        matched_rng=bool(args.matched_warmup_rng),
                        user_rng_stream=7101 if args.matched_warmup_rng else None,
                        attack_rng_stream=7102 if args.matched_warmup_rng else None,
                        user_action_sha256=warmup_hashes["user_action"].hexdigest(),
                        attack_request_sha256=warmup_hashes["attack_request"].hexdigest(),
                        transition_sha256=warmup_hashes["transition"].hexdigest(),
                        terminations=warmup_terms,
                        mean_request_norm=warmup_request_norm/max(args.warmup_steps, 1),
                        mean_executed_rate_norm=warmup_executed_norm/max(args.warmup_steps, 1))
    with open(os.path.join(run_dir, "warmup_audit.json"), "x", encoding="utf-8") as f:
        json.dump(warmup_audit, f, ensure_ascii=False, indent=2)
    if args.matched_warmup_rng:
        # Attack-dependent warmup episode lengths consume different numbers of
        # target samples. Restart the training target stream so W0/W1 differ in
        # replay warmup content, not in all subsequent target sequences as well.
        env.reset(seed=args.seed + 20_000)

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
        dr_spoofer = episode_spoofer(
            env, args.seed, ep, args.dr_corner_prob, args.dr_uniform)
        dr_ep = dr_spoofer is not None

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
            if not all(np.isfinite(v) for v in step_metrics.values()):
                raise FloatingPointError(f"Non-finite training metrics at update {agent._total_it}")
            if agent._total_it >= next_save:
                agent.save(os.path.join(ckpt_dir, f"rddpg_asym_s{next_save//1000}k.pt"))
                next_save += args.save_freq

            # 적대자 왜곡 크기 ‖μ‖ 추이 기록 (검증 기준 4: clip 경계에 붙박이면
            # cost 부호/η 문제 신호, 0에 붙박이면 η 과대 신호. 전략적으로 변해야 정상).
            # ★주의: velocity 모드에서 mu_exec 은 μ̇ 이므로 이 값은 ‖μ̇‖ 이고
            #   rate 한계(pull_rate)에서 포화한다. 아래 mu_abs_norm 이 진짜 ‖μ‖ 다.
            step_metrics["mu_norm"] = float(np.linalg.norm(mu_exec))
            # ★누적 기만 크기 ‖μ‖ — --no_mu_clip(상자 제거) 의 핵심 관측량이다.
            #   상자가 없어도 rate 한계가 μ 를 묶는다는 주장을 학습 중에 확인한다
            #   (도달 가능 최대 = pull_rate × episode_len).  로깅 전용이므로
            #   실험 자체에는 영향이 없다.
            step_metrics["mu_abs_norm"] = float(
                np.linalg.norm(np.asarray(info["mu"], dtype=np.float64)))
            step_metrics.update(c_user=float(env._last_c_user), c_game=float(cost),
                                dr_episode=float(dr_ep),
                                mu_request_norm=float(np.linalg.norm(mu)),
                                mu_executed_rate_norm=float(np.linalg.norm(info["mu_dot"])),
                                z_box_hit=float(abs(info["mu"][2]) >= env._mu_max_z - 1e-5))
            logger.step(step_metrics)

            ep_cost += cost
            n_steps += 1
            state, obs = next_state, next_obs
            if args.max_steps is not None and agent._total_it >= args.max_steps:
                break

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
            ma = row.get("mean_mu_abs_norm", float("nan"))
            print(f"[train] ep={ep+1:5d}  steps={n_steps:4d}  "
                  f"cost={ep_cost:+8.2f}  "
                  f"critic={cl:.4f}  actor={al:.4f}  "
                  f"‖μ̇‖={mn:.3f}  ‖μ‖={ma:.3f}")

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
    p.add_argument("--buffer_size", type=int, default=1_000_000)
    p.add_argument("--warmup_attack", default="random", choices=["random", "none"],
                   help="Use none for a common clean warmup across the matched ablations")
    p.add_argument("--matched_warmup_rng", action="store_true",
                   help="Use independent user/attack warmup RNGs and reseed the training target stream afterward")
    p.add_argument("--critic_adv_projection", default="projected",
                   choices=["legacy", "projected"],
                   help="Diagnostic Q action semantics: historical requested rate or environment-executed rate")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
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
                   help="확률 p로 에피소드 전체를 스크립트 공격으로 대체 "
                        "(domain randomization). 0=사용 안 함. 방향은 "
                        "--dr_uniform 으로 고른다")
    p.add_argument("--dr_uniform", action="store_true",
                   help="DR 방향을 8개 모서리가 아니라 **구면 균등**으로 뽑는다. "
                        "'왜 하필 모서리인가' 라는 임의성 비판을 없애고, 평가(방향×속도 "
                        "격자)와 학습이 같은 분포를 쓰지 않게 해 순환을 끊는다. "
                        "실측: 모서리 학습 정책은 모서리 평가에서 TD3 대비 4.1배, "
                        "구면 균등 평가에서 1.26배 우세 — 평가가 학습을 보상하고 있었다")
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
    # ── 센서 모델 (Phase 7).  sensor_noise_p=0 이면 통째로 꺼지고 Phase 6 와 동일 ──
    p.add_argument("--sensor_noise_p",    type=float, default=0.0,
                   help="GPS 위치 잡음 σ_p [m]. ★0 이면 센서 모델 OFF (Phase 6 동일). "
                        "Phase 7 기본 실험값 1.0")
    p.add_argument("--spoof_velocity",    default="1.0",
                   help='속도채널 반영 비율 ρ. 실수[0,1] 또는 "random"(=U[0,1]). '
                        '학습은 "random" 권장 — 공격자의 채널 선택에 로버스트해야 한다')
    p.add_argument("--kf_q_mudot",        type=float, default=1e-2,
                   help="칼만 μ̇ 과정잡음. 140개 격자에서 정한 값 (기존 1e-4 는 100배 오조율)")
    p.add_argument("--sensor_noise_v",    type=float, default=0.05,
                   help="GPS 속도(도플러) 잡음 σ_v [m/s]")
    p.add_argument("--imu_noise",         type=float, default=0.02,
                   help="관성 속도 백색잡음 σ_i [m/s]")
    p.add_argument("--imu_bias_sd",       type=float, default=0.02,
                   help="★가속도계 바이어스 표준편차 σ_b [m/s²]. 방해항 "
                        "ν = ∫drift dt = σ_b × 200 [m] 를 정한다. "
                        "0.02=원시 바이어스, 0.002=GPS 보조 추정 후 잔여값. "
                        "0.02 에서는 방해항이 신호를 압도해 추정기가 무력하다.")
    p.add_argument("--baro_noise",        type=float, default=0.2,
                   help="기압계 고도 잡음 σ_a [m]")
    p.add_argument("--estimator",         type=str,   default="kf",
                   choices=["kf", "rhofree", "int", "none"],
                   help="μ 추정기 종류. kf(기본)=속도채널 칼만+위치/기압 융합, "
                        "rhofree=ρ(속도채널 반영 비율) 무관 항등식 기반 4상태 "
                        "칼만 [μ,μ̇,ν,ν̇], int=단순 적분, none=추정기 없음. "
                        "★rhofree 를 쓰면 --kf_q_mudot 1e0 --q_nu_ddot 3e-1 이 "
                        "환경 내 튜닝 최적값이다(최악 오차 0.823 vs kf 1.080).")
    p.add_argument("--q_nu_ddot",         type=float, default=3e-1,
                   help="rhofree 방해항 ν̈ 의 과정잡음. ν = e^p(0) − ∫drift dt 는 "
                        "초기 위치오차와 IMU 드리프트를 합친 미지항이다. "
                        "estimator=rhofree 가 아니면 무시된다.")
    p.add_argument("--no_estimator_box",  action="store_true",
                   help="추정치 μ̂ 의 clip 을 끈다. ★--no_mu_clip 과 함께 쓸 때 "
                        "필수 — 안 끄면 μ 는 20 m 까지 가는데 μ̂ 이 상자(1 m)에서 "
                        "포화해 드론이 큰 기만을 원리적으로 보상할 수 없다 "
                        "(환경이 assert 로 막는다).")
    p.add_argument("--estimator_clip",    type=float, default=None,
                   help="μ̂ clip 반경 [m] (스칼라 → 3축 공통). None 이면 기만 "
                        "상자를 그대로 쓴다. --no_estimator_box 를 주면 무시된다.")
    p.add_argument("--no_fuse_position",  action="store_true",
                   help="검사 B(위치 채널) 융합을 끈다 — 절제실험용. "
                        "끄면 최악의 경우 이득이 유의하지 않아진다 (t=1.01)")
    p.add_argument("--pos_window",        type=int,   default=60,
                   help="검사 B 이동평균 창 [스텝]")
    p.add_argument("--pos_ref_window",    type=int,   default=10,
                   help="검사 B 기준 구간 [스텝].  1 ≤ W0 ≤ W 여야 한다")
    p.add_argument("--baro_weight",       type=float, default=1.0,
                   help="z축을 검사 C(창평균 기압계)로 대체하는 비중")
    p.add_argument("--baro_window",       type=int,   default=60,
                   help="검사 C 이동평균 창 [스텝]")
    p.add_argument("--imu_bias_frame",    default="body", choices=["body","nav"],
                   help="가속도계 바이어스를 고정하는 좌표계. body 가 물리적으로 옳다")
    p.add_argument("--eps_yaw_rate",      type=float, default=0.0,
                   help="요 각속도 벌점 ε_ω. 비용에 ε_ω·ω_z² 를 더한다. "
                        "0=기존 동작. 물리 교정값 0.051 (Crazyflie 최대 요 "
                        "회전율 800°/s 를 위치오차 1 m 와 같게 놓은 값)")
    p.add_argument("--mu_barrier",        type=float, default=0.0,
                   help="적대자 배리어 η_b. 비용에 +η_b·log(1−‖μ‖²/R²) 추가. "
                        "0이면 OFF(기존 동작과 완전 동일). 내부해 m*=√(R²−η_b/(α−η²))")
    p.add_argument("--mu_barrier_radius", type=float, default=1.2,
                   help="배리어 반경 R = 이 값 × 박스 대각. ★1.0보다 커야 한다★ "
                        "(같으면 도달 가능 지점에서 log(0)=−∞)")
    p.add_argument("--eta",           type=float, default=10.0,   # H∞ 왜곡항 계수
                   help="비용의 η (−η²‖μ‖²). 논문 Table A.3 값 10 (기본)")
    p.add_argument("--eta_dot",       type=float, default=0.0,    # μ̇ 벌점 계수
                   help="비용의 η_d (−η_d²‖μ̇‖²). 0=끔(기존 동작). η 와 달리 "
                        "**내부 최적**을 만든다 — η 는 피해와 같은 적분이라 "
                        "계수의 부호만 남지만(항상 최대 속도 or 포기), η_d 는 "
                        "상자 포화 덕에 v* = B·√(2α/3)/η_d 에서 봉우리가 생긴다. "
                        "η_d=3.7→v*=1.0, 12.4→0.30, 24.9→0.15, ≥38.7→공격 포기. "
                        "velocity 모드에서 적대자 행동이 곧 μ̇ 이므로 w=μ̇ 인 "
                        "정규 H∞ 게임이 된다(η 는 적분기 상태를 벌하던 것)")
    p.add_argument("--warmstart",     default=None,
                   help="Phase 1 RDDPG 체크포인트 경로 — 사용자 액터만 가져와 "
                        "초기화 (from-scratch hover 습득 실패 대책)")
    p.add_argument("--warmstart_critic", default=None,
                   help="clean checkpoint의 critic도 이식. 새 적대자 입력 열은 0으로 확장")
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
    p.add_argument("--no_mu_clip",     action="store_true",
                   help="★상자(축별 크기 한계) 제거. μ 에 크기 상한을 걸지 않는다. "
                        "무제한이 아니다 — rate 한계(pull_rate·Δt)가 남으므로 "
                        "도달 가능 최대는 pull_rate × episode_len (기본 1.0×20=20 m) "
                        "이고, 임무는 fail_radius 에서 먼저 끝난다. "
                        "★--mu_max_xy/z 는 그대로 둘 것 — 그것은 DR·평가의 대본 "
                        "공격자 진폭 단위다. 함께 키우면 '상자 제거'가 아니라 "
                        "'공격 증폭'이 되어 옛 결과와 비교가 불가능해진다. "
                        "★센서 모드와 함께 쓰려면 --estimator_box 를 끌 것 "
                        "(안 끄면 환경이 assert 로 막는다).")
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
    p.add_argument("--lr_actor", type=float, default=1e-4,
                   help="사용자 actor 학습률. 모든 대조군에 동일하게 적용")
    p.add_argument("--policy_freq", type=int, default=2,
                   help="actor/target 갱신 간격. 기본 2는 기존 동작")
    p.add_argument("--actor_anchor_coef", type=float, default=0.0,
                   help="warm-start 초기 정책 행동에 대한 MSE 고정 항 계수. 0=끔")
    p.add_argument("--actor_grad_clip", type=float, default=0.0,
                   help="사용자 actor gradient global-norm clip. 0=끔")
    p.add_argument("--actor_residual_scale", type=float, default=1.0,
                   help="초기 정책에서 허용할 residual 행동 비율 [0,1]. 1=기존 동작")
    main(p.parse_args())
