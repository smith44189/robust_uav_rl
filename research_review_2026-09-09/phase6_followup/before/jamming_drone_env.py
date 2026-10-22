"""
Phase 2 위치 기만(GPS spoofing) 드론 환경 — 비대칭 RDDPG 학습용.

■ Phase 1과의 차이 (핵심)
    Phase 1: 적이 드론의 "몸"을 공격 (물리적 force 외란). 관측은 진짜. → MDP.
    Phase 2: 적이 드론의 "눈"을 공격 (위치 관측에 왜곡 벡터 μ 가산).
             몸은 건드리지 않는다 (dynamics 불변, applyExternalForce 없음). → POMDP.

■ 관측 기만 모델 (Phase2 수행계획서 Section 2)
    진짜 상태:   x = [e^p(3), e^v(3), q(4), ω(3)]          (13차원, Phase 1과 동일)
    관측:   õ = [e^p + μ, e^v, q, ω]                  (위치오차 3칸에만 μ 가산)
    물리적 근거: 속도(e^v)·자세(q)·각속도(ω)는 IMU(관성센서) 기반이라
                GPS 스푸핑과 무관하게 깨끗하다. 위치(e^p)만 GPS 의존 → 스푸핑 대상.
    둘 다 4-timestep 스태킹 → 각각 52차원.
    (사용자 액터가 시간적 대조로 왜곡을 추론할 수 있게 õ도 스태킹.)

■ 타이밍 규약 (중요 — 구현 전 반드시 이해)
    시각 t에서: 사용자는 õ_t 를 보고 u_t 결정, 적대자는 진짜 x_t 를 보고(god-view)
    μ_t 를 결정 → step(u_t, μ_t) → 물리 진행 → 다음 관측 õ_{t+1} = x_{t+1} + μ_t.
    즉 μ_t 는 "다음에 사용자가 볼 관측"을 오염시킨다. Phase 1에서 force w_t가
    다음 상태 x_{t+1}에 영향을 주던 것과 정확히 같은 인과 구조이며,
    크리틱 Q(x_t, u_t, μ_t)의 정의와도 일치한다.

■ μ의 물리 제약 (임의 벡터가 아닌 "물리적으로 그럴듯한 기만" — 핵심)
    1) 크기 clip (축별, 최대 위치 오차):
         수평 |μ_x|,|μ_y| ≤ MU_MAX_XY (기본 1.0 m)   ← covert 스푸핑 미탐지 한계
                                                        ~1.79 m (arXiv:2510.10766)
         수직 |μ_z|       ≤ MU_MAX_Z  (기본 0.3 m)   ← 위성 기하가 수직 성분을 분리
                                                        + 드론은 기압계로 고도 확인
    2) 변화량 clip (pull-off rate):
         ‖μ_t − μ_{t−1}‖ ≤ PULL_RATE·Δt (기본 1.0 m/s, Δt = 1/ctrl_freq)
         수신기 추적 루프 대역폭 한계 — 급변하면 락을 놓쳐 스푸핑 실패
         (covert 실측 "0.1 m per 0.1 s", arXiv:2506.08445).
    적용 순서: 크기 clip 먼저 → rate clip. 두 점(μ_{t−1}, clip된 목표) 모두
    박스 안이면 그 사이 볼록결합도 박스 안이므로 순서상 안전하다.

■ 비용 (진짜 상태로 채점 — "절대 원칙")
    c = c_user(진짜 e^p, e^v, ρ) − η²·‖μ‖²
    적이 눈을 속여도 채점은 절대 안 속는다. c_user의 e^p는 μ가 없는 진짜 값.
    −η²‖μ‖² 항: 적이 크게 속일수록 스스로 손해 → H∞/TZDG 정규화 (Phase 1의
    −η²‖w‖²에서 w(force)→μ(위치왜곡)로 교체된 것뿐, 부호·역할 동일).

■ step() 반환이 Phase 1과 다르다 (비대칭 학습의 재료)
    (진짜 x 스택, 관측 õ 스택, cost, term, trunc, info)
    - 진짜 x  : 크리틱 학습용 (훈련 특권 — 시뮬레이터라 알 수 있음)
    - 관측 õ  : 액터 입력용 (배포 시 드론이 실제로 보는 것)
"""

import numpy as np
import pybullet as p          # 쿼터니언→회전행렬 (기체 좌표계 바이어스)
from collections import deque  # 프레임 스태킹용 고정 길이 큐

from gymnasium import spaces   # 관측/행동 공간 정의(Box)

# gym-pybullet-drones의 강화학습용 기반 클래스. 물리 시뮬레이션·드론 모델을 제공.
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import (
    DroneModel, Physics, ActionType, ObservationType,
)


class JammingDroneEnv(BaseRLAviary):
    """
    단일 드론 위치 기만(GPS spoofing) 2인 제로섬 게임 환경.

    Phase 1의 AdversarialDroneEnv를 복사해 다음 세 가지만 수정했다
    (Phase2 수행계획서 Section 2):
      1. `applyExternalForce` 제거 — dynamics는 이제 불변 (몸이 아닌 눈 공격).
      2. step() 반환 직전, 관측의 위치오차 성분에 왜곡 벡터 μ를 가산.
      3. 진짜 상태 x와 관측 õ를 "둘 다" 반환 (비대칭 버퍼 저장용).
    """

    # ------------------------------------------------------------------ #
    # 클래스 상수
    # (비용 가중치는 Phase 1 = RDDPG 논문 Section 5.3 그대로. 진짜 상태로 채점.)
    # ------------------------------------------------------------------ #
    STATE_DIM  = 13   # 한 시점의 RDDPG 상태 차원 (Phase 1과 동일)
    NUM_FRAMES = 4    # 쌓을 프레임 수 (DQN식 프레임 스태킹)

    ALPHA = 10.0    # 위치 오차 가중치 (가장 중요 → 큰 값)
    BETA  =  1.0    # 속도 오차 가중치
    EPS   =  1.0    # 자세(roll/pitch/yaw) 오차 가중치
    # 추종 실패(추락) 시 부과하는 페널티.
    # ★ζ는 "자살 임계값"을 결정한다 (2026-08-03 진단)★
    #   추락 = ζ를 한 번 내고 에피소드 종료(비용 누적 중단)
    #   생존 = 남은 비용 G_t (≈ 스텝당 비용 × 유효지평 91)
    #   따라서 G_t > ζ 인 상태에서는 "지금 추락"이 실제로 더 싸고, 정확한 critic일수록
    #   이를 정확히 학습해 actor가 즉시 추락을 택한다.
    #   실측: 목표 무작위화 과제에서 warm-start 정책의 t=0 남은 비용은 평균 824,
    #   최대 1370 — ζ=1000이면 에피소드의 23%가 시작부터 함정에 들어간다.
    #   (ζ=1000은 RDDPG 논문의 고정 호버링 과제에 맞춰진 값이고, 목표 무작위화로
    #    초기 오차가 커지면서 보정이 깨졌다.)
    #   ζ=10000 → 임계 스텝비용 110 (warm-start 평균 6.3의 17배) 로 여유 확보.
    ZETA = 10000.0

    # H∞ 왜곡항 계수 η (비용에서 −η²‖μ‖²로 빠짐).
    # ★ 수행계획서가 "재확인 대상"으로 못박은 값이며, 실제로 재조정이 필요했다:
    #   Phase 1에선 η=10이어도 힘 clip이 0.1N이라 패널티 최대 η²·0.01 = 1/step로
    #   추종 비용(수 ~수십/step)과 균형이 맞았다. 그러나 Phase 2의 μ는 최대
    #   ‖μ‖² ≈ 2.09 m² → 패널티 최대 209/step로 게임 비용을 지배해 버린다.
    #   (2026-07-09 1차 학습 진단: 적대자가 μ를 0 근처로 접고, 크리틱 신호가
    #    μ 패널티 예측에 잠식되어 사용자 hover 습득까지 실패.)
    #   1m 기만이 유발하는 추종 손상이 α·1² = 10/step 수준이므로, 패널티가
    #   같은 자릿수가 되려면 η² ≈ 1~5, 즉 η ≈ 1~2가 적정. 기본값은 논문값
    #   10을 유지하되 생성자 인자로 조절한다 (train_phase2.py가 2.0을 넘김).
    ETA = 10.0

    # --- μ의 물리 제약 기본값 (수행계획서 Section 2 "물리 제약") ---
    MU_MAX_XY = 1.0   # 수평(x,y) 위치 왜곡 한계 [m]  (실측 covert 한계 ~1.79 m 이하)
    MU_MAX_Z  = 0.3   # 수직(z) 위치 왜곡 한계 [m]    (위성 기하·기압계 때문에 수평보다 엄격)
    PULL_RATE = 1.0   # 왜곡 벡터 최대 변화 속도 [m/s] (수신기 추적 루프 대역폭 한계)

    # ------------------------------------------------------------------ #

    # --- 목표 무작위화 기본 범위 (randomize_target=True일 때 사용) ---
    # 매 에피소드 목표를 이 박스에서 균등 샘플 → 고정 목표 과적합 방지 + 이동
    # (transit) 구간 자동 포함. 최대 초기 오차 √(1.5²+1.5²+1.5²) ≈ 2.6 m로
    # 실패 판정 반경(‖e^p‖ ≥ 5 m)보다 충분히 안쪽에서 시작하도록 잡았다.
    TARGET_XY_RANGE = 1.5          # 목표 |x|, |y| ≤ 1.5 m
    TARGET_Z_RANGE  = (0.5, 1.5)   # 목표 z ∈ [0.5, 1.5] m (지면 근접 회피)

    # 실패 판정 반경 [m] — 목표에서 이만큼 벗어나면 추락으로 간주한다.
    # ★목표 무작위화 범위와 함께 움직여야 한다 (2026-08-28 인자화).
    #   초기 오차가 이 값을 넘으면 에피소드가 시작하자마자 실패하므로,
    #   먼 목표 실험에서는 반드시 함께 키울 것.
    FAIL_RADIUS = 5.0

    # 드론 초기 고도 [m] — 부모 클래스 기본 initial_xyzs 의 z. derive_zeta 에서
    # "출발점에서 목표까지의 거리"를 계산할 때 기준점으로 쓴다.
    INIT_Z = 0.1125

    # --- 스푸핑 탐지 (2026-09-01) ---
    # μ̇ 추정의 1σ 잡음 [m/s]. 실측값이다 (Phase2_재검증 부록 B.1):
    #   관측 위치오차는 오염되지만(o[0:3] += μ) 속도오차는 IMU 유래라 깨끗하다.
    #   목표 속도가 0이므로  Δẽᵖ/Δt = eᵛ + μ̇  →  μ̂̇ = Δẽᵖ/Δt − eᵛ.
    #   이 추정의 오차가 평균 0.105 m/s, 중앙값 0.071 m/s.
    #   (같은 실측에서 μ 자체는 관측 불가 — 선형 프로브 R² 0.894(μ̇) vs 0.115(μ).
    #    미분은 되고 적분은 안 된다. 그래서 rate 제약에는 근거가 있고 상자에는 없다.)
    DETECT_TAU = 0.105

    def __init__(
        self,
        target_pos=None,        # 목표 위치 [x, y, z]. 기본값 [0, 0, 1] (지면 1m 상공)
        target_vel=None,        # 목표 속도. 기본값 [0, 0, 0] (제자리 hover)
        randomize_target: bool = False,  # True면 매 에피소드 목표를 무작위 샘플
                                         # (target_pos는 첫 에피소드 전 초기값으로만 사용)
        drone_model: DroneModel = DroneModel.CF2X,  # Crazyflie 2.0 X형 프레임
        initial_xyzs=None,      # 초기 위치 (None이면 부모 클래스 기본값)
        initial_rpys=None,      # 초기 자세 roll/pitch/yaw (None이면 부모 기본값)
        physics: Physics = Physics.PYB,  # 순수 PyBullet 물리
        pyb_freq: int = 240,    # 물리 시뮬레이션 주파수 [Hz]
        adv_action_mode: str = "position",  # "position"=μ / "velocity"=μ̇
        ctrl_freq: int = 30,    # 제어(=step) 주파수 [Hz]. rate clip의 Δt = 1/30 s.
        gui: bool = False,      # PyBullet GUI 창 표시 여부 (디버깅용, 느림)
        record: bool = False,   # 시뮬레이션 녹화 여부
        episode_len_sec: float = 8.0,  # 에피소드 최대 길이 [초]
        mu_max_xy: float = None,  # 수평 왜곡 한계. None이면 MU_MAX_XY
        mu_max_z: float  = None,  # 수직 왜곡 한계. None이면 MU_MAX_Z
        # ★상자(축별 크기 한계) 적용 여부 — 2026-09-08 추가. 기본 True = 기존 동작.
        #   False 면 적대자의 μ 에 **크기 상한을 걸지 않는다.** 다만 무제한이 아니다:
        #   rate 한계(pull_rate·Δt)가 그대로 살아 있으므로
        #     도달 가능 최대 = pull_rate × episode_len_sec  (기본 1.0×20 = 20 m),
        #   그리고 임무 자체가 fail_radius 에서 먼저 끝난다.
        #   ★mu_max_xy/z 는 그대로 남는다 — 대본 공격자(RandomSpoofer /
        #     SlowDriftSpoofer / CornerSpoofer / IntermittentSpoofer)의 진폭
        #     단위이자 추정기 clip 한계로 계속 쓰인다. 이 둘을 분리하지 않고
        #     mu_max 를 키우면 평가 공격까지 같은 배율로 세져서 "상자 제거"가
        #     아니라 "공격 증폭"이 된다 (실제로 SlowDriftSpoofer 는 상자가 곧
        #     진폭이고, CornerSpoofer 는 target = sign × 상자다).
        mu_clip: bool = True,
        pull_rate: float = None,  # 왜곡 변화 속도 한계. None이면 PULL_RATE
        eta: float       = None,  # H∞ 왜곡항 계수. None이면 ETA(=10, 논문값).
                                  # μ 스케일에선 과대하므로 학습 시 2.0 권장 (위 주석 참조)
        # ★μ̇ 벌점 (2026-09-01 추가, 기본 0 = 기존 동작과 완전 동일) ─────────
        #   비용에서 −η_d²‖μ̇‖² 를 뺀다. η(μ 벌점)와 달리 **내부 최적**을 만든다.
        #
        #   ■ 왜 필요한가 — η 는 크기를 정하지 못한다 (실측, 5 seed)
        #       피해   ≈ α·∫‖μ‖²dt        벌점 = η²·∫‖μ‖²dt   ← **같은 적분**
        #       J_adv = (α − η²)·∫‖μ‖²dt  → 계수의 부호만 남는다.
        #       η<√α 면 항상 최대 속도, 넘으면 공격 포기. 중간이 없다.
        #       요청 ‖μ̇‖ 중앙값 1.73, 1.0 미만이 0%.
        #
        #   ■ μ̇ 를 벌하면 왜 중간이 생기나 — 상자 포화 덕분이다
        #       등속 v 로 밀면 t_s = B/v 에 상자에 닿고 그 뒤 μ̇ = 0 이다.
        #           피해 = α[B²T − (2/3)B³/v]   v↑ → **포화**(상자가 상한)
        #           벌점 = η_d²·v·B             v↑ → **선형 증가**
        #       하나는 포화하고 하나는 아니므로 사이에 봉우리가 생긴다:
        #           v* = B·k·√(2α/3) / η_d          (수치해와 4자리까지 일치)
        #       η_d =  3.7 → v*=1.00      η_d = 24.9 → v*=0.15 (포화 9.7초)
        #       η_d = 12.4 → v*=0.30      η_d ≥ 38.7 → 공격 포기
        #
        #   ■ 이론적으로도 이쪽이 표준이다
        #       velocity 모드에서 적대자의 **행동이 곧 μ̇** 이다. H∞ 는 외란
        #       입력의 에너지 ∫‖w‖²dt 를 구속하는 이론인데, η 는 적분기의
        #       *상태* μ 를 벌하고 있었다. η_d 는 w = μ̇ 인 정규 H∞ 게임이 된다.
        #
        #   ■ 한계 (정직하게)
        #       ⓐ 상자가 여전히 필요하다 — 상자가 없으면 J ∝ v² 로 다시 부호
        #         문제가 된다. 내부 최적은 상자 포화가 만든다.
        #       ⓑ μ 는 결국 상자에 도달한다(늦게). η_d=25 에서 시간평균
        #         ‖μ‖ = 0.76×B. "μ 가 적당히" 는 절반만 달성이다.
        #       ⓒ μ 벌점(η)을 함께 키워도 ⓑ 는 안 풀린다 — η 는 피해와 같은
        #         적분이라 α 를 깎을 뿐이고, η²≥α 에서 포기 절벽이 돌아온다.
        #       ⓓ 은밀 속도 0.05 m/s 는 도달 불가(η_d≈75 필요, 38.7 에서 포기).
        eta_dot: float   = 0.0,   # μ̇ 벌점 계수 η_d. 0 이면 항 자체가 없다.
        # ★적대자 에너지 예산 (2026-09-02 추가, 기본 0 = 무제한 = 기존 동작)
        #   ∫‖μ̇‖²dt ≤ E 를 【벌점이 아니라 한도】로 강제한다.
        #   소진되면 μ̇ = 0 으로 강제되어 μ 가 그자리에 얼어붙는다.
        #
        #   ■ 왜 벌점이 아니라 한도인가
        #     벌점(η, η_d)은 "비쌀도 사면 그만" 이라 RL 이 교환점을 못 찾으면
        #     그냥 최대로 밀어버린다(실측: η_d=10,25 에서 v*=1.000, 0.961).
        #     한도는 구조적으로 막는다 — E=0.105 에서 최대속도(1.0)로 밀면
        #     0.13초 만에 예산이 끝나 기만이 0.133 m 에서 멈춘다(피해 106).
        #     최적 v*=0.084 의 피해 4739 의 1/45 다. 못 찾아도 최대는 배제된다.
        #
        #   ■ 해석해 (주차는 공짜이므로 "d 까지 등속 후 정지" 가 최적)
        #       피해(d) = α d² (T − 2d²/(3E))
        #       d* = √(3ET/4),   v* = √(4E/(3T))
        #     실측 검증: E=0.105, T=20 → 해석해 v*=0.084, 시뮬레이션 v*=0.084 일치.
        #
        #   ■ ★상자를 가정할 필요가 없어진다
        #     Cauchy-Schwarz:  ‖μ(t)‖ ≤ √(t·∫‖μ̇‖²) ≤ √(TE)
        #     예산이 크기의 상한을 자동으로 준다. E=0.105 면 √(TE)=1.449 로
        #     현재 상자 대각(1.446)과 같다 — 상자가 가정이 아니라 결과가 된다.
        #
        #   ■ 소진 후 μ 를 0 으로 돌리지 않고 【얼린다】
        #     스푸퍼가 멈춰도 수신기가 이미 가짜 신호를 추적 중이므로 오프셋은
        #     남는다는 해석. 해석해의 "주차는 공짜" 가정과도 일치한다.
        adv_budget: float = 0.0,  # ∫‖μ̇‖²dt 의 한도 E. 0 = 무제한(기존 동작)
        # ★관측 모델 자기정합화 (2026-09-04 추가, 기본 OFF = 기존 동작과 완전 동일)
        #   Phase4_사양 §8 의 1·2·4·5 를 **묶어서** 도입한다. 따로 넣으면 무의미하다:
        #     1만  → 증거가 0 이 되어 k ≡ 1, 지금보다 나빠진다
        #     2만  → μ 가 이미 관측 가능하므로 추정기가 압도, 게임이 반대로 붕괴
        #     4만  → 새 정보 없음        5만  → 드론이 그냥 못 난다
        #
        #   ■ 무엇이 바뀌나
        #     지금  õ = [e^p+μ, e^v(깨끗), q, ω]                     13차원
        #     이후  õ = [e^p+μ+n_p, e^v+μ̇+n_v, q, ω, μ̂]            16차원
        #                            ^^^^^^^^^        ^^^
        #                            ①속도 기만       ②추정기 출력
        #
        #   ■ 기압계·IMU 는 관측에 넣지 않는다
        #     환경 내부에서 추정기가 쓰고, 정책은 결과 μ̂ 만 본다.
        #     실제 오토파일럿도 EKF 출력을 제어기에 주지 원시 센서를 주지 않는다.
        #     그리고 4프레임(0.1초) MLP 는 적분을 못 하므로 원시 채널을 줘봐야
        #     쓰지 못한다 — 순환망을 도입하지 않으려면 이 구조가 필요하다.
        #
        #   ■ 왜 μ̂ 만으로 충분한가 (산술)
        #       (e^p + μ) − μ̂ = e^p + (μ − μ̂)
        #     남는 오차가 정확히 추정기 오차다. 기억 없는 정책도 추정기의 거부율을
        #     그대로 달성한다.
        #
        #   ■ 사후 분석으로 미리 잰 거부율 k = ‖μ−μ̂‖/‖μ‖  (분기점 0.632)
        #     추정기        v=0.05  v=0.15  v=1.0   기울기
        #     적분          2.729   1.332   1.268   2.2배
        #     적분+상자     1.543   0.622   0.542   2.8배
        #     칼만+상자     1.348   0.451   0.123   11배   ← 0.632 를 가로지른다
        #     → 느린 공격은 못 잡고 빠른 공격은 잡으므로 **속도에 봉우리가 생긴다**.
        #       η_d(속도 벌점)·에너지 예산이 억지로 만들려다 실패한 구조가
        #       벌점 설계 없이 물리에서 나온다.
        sensor_noise_p: float = 0.0,   # GPS 위치 잡음 σ_p [m].   0 = 센서 모델 OFF
        sensor_noise_v: float = 0.05,  # GPS 속도(도플러) 잡음 σ_v [m/s]
        imu_noise:      float = 0.02,  # 관성 속도 백색잡음 σ_i [m/s]
        imu_bias_sd:    float = 0.02,  # 가속도계 바이어스 표준편차 [m/s²] (에피소드 상수)
        imu_bias_frame: str   = "body",# ★바이어스를 어느 좌표계에 고정하는가
                                       #   "body" : 기체 좌표계 (물리적으로 옳다.
                                       #            가속도계는 기체에 나사로 고정되어
                                       #            있으므로 결함도 기체와 함께 회전한다)
                                       #   "nav"  : 항법 좌표계 상수 (옛 구현. 드론이
                                       #            자세를 전혀 안 바꿀 때만 참이다)
        baro_noise:     float = 0.2,   # 기압계 고도 잡음 σ_a [m]
        spoof_velocity=True,           # 속도 채널 기만 비율 ρ.  bool | float[0,1] | "random"
        estimator:      str   = "kf",  # "kf" | "rhofree" | "int" | "none"
                                       # ★"rhofree" — ρ 를 관측 모형에서 없앤 필터.
                                       #   w ≡ ∫r_v dt + Z 를 **하나의 측정**으로 쓴다:
                                       #     ∫r_v dt = ρ·μ − ∫드리프트 dt + ∫(n_v−n_i)
                                       #     Z       = e^p(0) + (1−ρ)·μ + n_p − ∫n_v
                                       #     w       = μ + [e^p(0) − ∫드리프트 dt] + 잡음
                                       #               └─ ρ 가 완전히 상쇄된다 ─┘
                                       #   실측 확증: w−μ 가 ρ=0 과 ρ=1 에서 소수점까지
                                       #   동일하고(2.891/2.891 … 5.008/5.008) 공격 종류에도
                                       #   무관하다.  단 방해항 ν=e^p(0)−∫드리프트 dt 는
                                       #   바이어스의 **이중적분**이라 t² 로 자라 3~5 m 에
                                       #   이르므로 2차([ν, ν̇])로 모형화해야 한다.
                                       #   상태 [μ, μ̇, ν, ν̇],  측정 w = μ + ν + n_p
        q_nu_ddot:      float = 3e-1, # rhofree 방해항 ν̈ 의 과정잡음
                                       # ★(q_μ̇, q_ν̈) = (1e0, 3e-1) 이 환경 안 2차원
                                       #   조율의 최적이다 (공격 4종 × n=40, 최악 0.823).
                                       #   내부 최적점이며 3e0 은 0.873 으로 더 나쁘다.
                                       #   ※rhofree 는 kf 와 다른 q_μ̇ 를 쓴다 —
                                       #     kf 는 1e-2, rhofree 는 1e0.  런처에서
                                       #     --kf_q_mudot 을 함께 지정할 것.
        estimator_box:  bool  = True,  # 추정치를 clip 할지
        estimator_clip=None,           # ★clip 반경 [m].  None 이면 기만 상자를 그대로 씀.
                                       #   숫자를 주면 위협 상자와 **분리**된다 —
                                       #   "항법 필터의 타당성 한계" 로 정당화되며
                                       #   공격자의 상자를 아는 것과 무관해진다.
        kf_q_mudot:     float = 1e-2,  # ★칼만 μ̇ 공정잡음.  기존 1e-4 는 3자리수 오조율이었다
        fuse_position:  bool  = True,  # ★검사 B(위치 채널)를 융합할지.  끄면 이득이 0 이 된다
        pos_window:     int   = 60,    # 검사 B 이동평균 창 [스텝]  (60 = 2.0초)
        pos_ref_window: int   = 10,    # 검사 B 기준 구간 [스텝]    (μ≈0 으로 보는 초반)
        baro_weight:    float = 1.0,   # ★z축을 창평균 기압계 잔차로 대체하는 비중
        baro_window:    int   = 60,    # ★기압계 잔차 이동평균 창 [스텝] (60 = 2.0초)
        # ★적대자 배리어 (2026-08-19 추가, 기본 OFF — 0이면 기존 동작과 완전 동일)
        #   비용에 + η_b·log(1 − ‖μ‖²/R²) 를 더한다 (R = mu_barrier_radius × 박스대각).
        #   적대자는 비용 최대화자이므로 이 항(≤0, 경계에서 −∞)을 피해 안으로 들어온다.
        #
        #   ■ 왜 필요한가 — 경계해가 세 병리를 연쇄시킨다 (실측)
        #     현재 비용은 c_user − η²‖μ‖² 이고, naive 피해자 상대로는
        #       J(m) = (α − η²)m²  ← m에 대해 단조. 내부해가 원리적으로 없다.
        #     따라서 적대자 최적은 박스(η²<α) 아니면 0(η²>α)뿐이고,
        #     (i)  η가 연속 조절자가 아니라 임계 스위치로 퇴화한다
        #          (실측: TD3 상대로 η=0.5~3.0 전 구간에서 최적이 1.446 고정)
        #     (ii) μ가 clip 경계에 앉으면 ∂clip(μ_prev+μ̇Δt)/∂μ̇ = 0 —
        #          적대자 정책 그래디언트가 **정확히 소멸**한다 (수치 확인)
        #     (iii) 그 고원 위에서 액터 로짓이 신호 없이 표류해 tanh가 포화하고,
        #          실효 학습률(=lr×(1−tanh²))이 사용자의 1/13까지 떨어진다
        #          (실측 500k~1M: 적대자 0.028 vs 사용자 0.36)
        #     결과: 학습된 적대자의 J가 5점 격자 최선에 12~36% 미달 (eval/adv_J.py)
        #
        #   ■ 배리어가 고치는 것
        #     내부해가 생긴다:  m* = √(R² − η_b/(α − η²))
        #     → μ가 clip 경계에 앉지 않으므로 ∂μ_next/∂μ̇ = Δt 가 항상 살아 있고,
        #       정상상태 유지가 "최대 속도로 밀기"에서 "μ̇≈0"으로 바뀌어
        #       tanh의 중심(선형 영역)에서 작동한다.
        #     하드 박스는 도달하지 않는 안전망으로 강등된다 (제거하지 않는다 —
        #     탐험 노이즈가 경계를 넘으면 log의 인자가 음수가 되어 NaN이 된다).
        #
        #   ■ R > 박스대각 이어야 한다
        #     R = 박스대각이면 μ가 실제로 도달 가능한 지점에서 log(0) = −∞다.
        #     기본 1.2배로 두어 도달 가능 최대점에서 log(0.306) = −1.18 (유한).
        #
        #   ■ H∞ 이차항은 그대로 둔다
        #     −η²‖μ‖²를 배리어로 *대체*하면 L2 노름이 사라져 H∞ 해석을 잃는다.
        #     두 항을 함께 두면 역할이 분리된다:
        #       η   = 감쇠 수준 (이론적 의미 유지)
        #       η_b = 적대자가 경계에서 떨어져 작동할 거리
        #     하드 박스는 배리어를 무한히 날카롭게 한 극한이므로 이는 일반화다.
        #
        #   ★평가 지표는 영향받지 않는다★ — 배리어는 _last_c_bar에 따로 담고
        #   _last_c_user(= cp+cv+cro+ctr)에는 넣지 않는다. η와 같은 규약이므로
        #   기존 매트릭스·스윕 수치와 그대로 비교 가능하다.
        eps_yaw_rate: float      = 0.0,   # ★요 각속도 벌점 ε_ω.  0 = 기존 동작
                                          #   비용에 ε_ω·ω_z² 를 더한다.
                                          # ■ 새 선호가 아니라 기존 항의 결함 수정이다.
                                          #   비용에 이미 자세 항 ε‖rpy‖² 가 있는데 rpy[2]=yaw
                                          #   가 [−π,π] 로 wrap 되어, 초당 10회전과 90° 틀어져
                                          #   정지한 것의 비용이 같다 (Phase3.5 §8 실측 3.55
                                          #   대 0.16).  자세 항이 의도한 것을 못 담는다.
                                          # ■ 실측(2026-09-07): long5_* 정책 14개 전부
                                          #   1,900~5,300 °/s 로 자전한다.  1초 안에 평형이므로
                                          #   무한적분이 아니라 잔여 요 토크 대 pybullet 기본
                                          #   감쇠의 균형점이다.  BaseAviary._drag 는 힘만 가하고
                                          #   토크를 안 가해 요 감쇠가 없다.
                                          # ■ 값 교정: Crazyflie 최대 요 회전율 ≈800°/s=14 rad/s
                                          #   를 위치오차 1 m(α=10) 와 같게 놓으면 10/14²=0.051
                                          # ■ 한계: 진짜 이유는 실제 비행제어기가 요 각속도를
                                          #   제한한다는 것이고, 우리 행동공간(모터 RPM 4개)이
                                          #   그 제어기를 우회한다.  이 벌점은 그 대리물이다.
        mu_barrier: float        = 0.0,   # η_b. 0이면 배리어 없음 (기본)
        mu_barrier_radius: float = 1.2,   # R = 이 값 × 박스 대각
        zeta: float      = None,  # 추락 페널티. None이면 ZETA(=10000). ★Phase 2 모델을
                                  # 평가할 때는 그때 학습에 쓴 1000을 명시할 것★
                                  # (ζ가 다르면 비용 함수가 달라 수치가 비교 불가)
        num_frames: int  = None,  # 스택 프레임 수. None이면 NUM_FRAMES
        # --- 과제 규모 (2026-08-28 인자화) ---
        # 기본값을 그대로 두면 기존 동작과 완전히 동일하다.
        target_xy_range=None,     # 목표 |x|,|y| 상한 [m]. None이면 TARGET_XY_RANGE
        target_z_range=None,      # 목표 z 범위 (lo, hi) [m]. None이면 TARGET_Z_RANGE
        fail_radius: float = None,# 실패 판정 반경 [m]. None이면 FAIL_RADIUS
        # --- 스푸핑 탐지 (2026-09-01 신설, 기본 OFF) ---
        # detect_pfa: 임무 한 번에 허용할 오탐률. None/0 이면 탐지 없음(기존 동작).
        # detect_tau: μ̇ 추정의 1σ 잡음 [m/s]. None이면 DETECT_TAU(실측 0.105).
        detect_pfa: float = None,
        detect_tau: float = None,
    ):
        # --- 목표 상태 저장 (float32로 통일) ---
        self.target_pos = np.array(
            [0.0, 0.0, 1.0] if target_pos is None else target_pos,
            dtype=np.float32,
        )
        self.target_vel = (np.zeros(3, dtype=np.float32) if target_vel is None
                           else np.array(target_vel, dtype=np.float32))
        # 목표 무작위화 여부. True면 reset()마다 아래 범위에서 새로 샘플.
        self._randomize_target = bool(randomize_target)
        # 과제 규모 — 인스턴스 속성으로 두어 클래스 기본값을 가린다.
        if target_xy_range is not None:
            self.TARGET_XY_RANGE = float(target_xy_range)
        if target_z_range is not None:
            self.TARGET_Z_RANGE = tuple(float(v) for v in target_z_range)
        self._fail_radius = (self.FAIL_RADIUS if fail_radius is None
                             else float(fail_radius))

        # --- 스푸핑 탐지 게이트 ---
        self._detect_pfa = 0.0 if detect_pfa is None else float(detect_pfa)
        self._detect_tau = (self.DETECT_TAU if detect_tau is None
                            else float(detect_tau))
        # 문턱 c 는 "임무 전체 오탐 예산"에서 역산한다 — detect_gate 참조.
        # ★self.CTRL_FREQ 는 super().__init__ 이후에야 생기므로 인자를 직접 쓴다.
        self._detect_c = (self.detect_gate(self._detect_pfa,
                                           int(episode_len_sec * ctrl_freq))
                          if self._detect_pfa > 0.0 else float("inf"))
        self._detected = False          # 이번 에피소드에 이미 들켰는가

        # --- μ 제약 파라미터 ---
        self._mu_max_xy = self.MU_MAX_XY if mu_max_xy is None else float(mu_max_xy)
        self._mu_max_z  = self.MU_MAX_Z  if mu_max_z  is None else float(mu_max_z)
        self._mu_clip   = bool(mu_clip)   # False 면 축별 크기 clip 을 건너뛴다
        self._pull_rate = self.PULL_RATE if pull_rate is None else float(pull_rate)
        self._eta       = self.ETA       if eta       is None else float(eta)
        self._eta_dot   = float(eta_dot)
        self._adv_budget  = float(adv_budget)
        self._budget_used = 0.0
        # --- 센서 모델 (sensor_noise_p > 0 이면 켜진다) ---
        self._sensor_on   = float(sensor_noise_p) > 0.0
        self._sig_p       = float(sensor_noise_p)
        self._sig_v       = float(sensor_noise_v)
        self._sig_i       = float(imu_noise)
        self._sig_b       = float(imu_bias_sd)
        assert estimator in ("kf", "rhofree", "int", "none"), estimator
        assert imu_bias_frame in ("body", "nav"), imu_bias_frame
        self._bias_frame  = str(imu_bias_frame)
        self._sig_a       = float(baro_noise)
        # ★조용한 오설정 방지 — 문자열은 "random" 만 허용한다.  아니면 오타가
        #   말없이 무작위 모드가 되어 다른 실험이 된다 (전례 있음).
        if isinstance(spoof_velocity, str):
            assert spoof_velocity == "random", (
                f'spoof_velocity 문자열은 "random" 만 허용 — 받은 값: {spoof_velocity!r}')
        else:
            assert 0.0 <= float(spoof_velocity) <= 1.0, (
                f"spoof_velocity(ρ) 는 [0,1] 이어야 한다 — 받은 값: {spoof_velocity!r}")
        self._spoof_cfg   = spoof_velocity     # 원본 설정 (bool | float | "random")
        self._spoof_vel   = (1.0 if isinstance(spoof_velocity, str)
                             else float(spoof_velocity))   # 에피소드별 실제 ρ
        self._estimator   = str(estimator)
        self._est_box     = bool(estimator_box)
        self._est_clip    = (None if estimator_clip is None
                             else np.asarray(np.broadcast_to(
                                 np.asarray(estimator_clip, dtype=np.float32), (3,)),
                                 dtype=np.float32).copy())
        self._kf_q_mudot  = float(kf_q_mudot)
        self._q_nudd      = float(q_nu_ddot)
        self._fuse_pos    = bool(fuse_position)
        self._pos_W       = int(pos_window)
        self._pos_W0      = int(pos_ref_window)
        self._baro_w      = float(baro_weight)
        self._baro_W      = int(baro_window)
        # ★조용한 오설정 방지 — _Zbuf 의 maxlen 이 W 이므로 W0 > W 면 기준점이
        #   영원히 안 잡히고 위치 채널이 소리 없이 꺼진다(실측 확인).
        #   과거 인자 누락으로 조용히 다른 실험이 된 전례가 두 번 있어 막는다.
        # ★옛 확률적 탐지(detect_pfa)와 센서 모델은 "드론이 기만을 알아챈다"는
        #   같은 현상의 두 모형이다. 동시에 켜면 이중 계산이 된다.
        assert not (self._sensor_on and self._detect_pfa > 0.0), (
            "sensor_noise_p>0 (센서 모델) 과 detect_pfa>0 (확률적 탐지) 을 "
            "동시에 켤 수 없다 — 같은 현상을 두 번 세게 된다")
        if self._sensor_on and self._fuse_pos:
            assert 1 <= self._pos_W0 <= self._pos_W, (
                f"pos_ref_window({self._pos_W0}) 는 1 이상이고 "
                f"pos_window({self._pos_W}) 이하여야 한다 — 아니면 위치 채널이 꺼진다")
        # ★조용한 오설정 방지 — 상자를 껐는데(mu_clip=False) 추정기 clip 한계를
        #   그 상자로 두면 μ 는 20 m 까지 가는데 μ̂ 는 1 m 에서 포화한다(실측).
        #   그러면 드론은 큰 기만을 원리적으로 보상할 수 없고, "추정기가 무력하다"는
        #   결론이 설정 탓인지 모델 탓인지 구분되지 않는다.
        if self._sensor_on and not self._mu_clip:
            assert not (self._est_box and self._est_clip is None), (
                "mu_clip=False (상자 제거) 인데 estimator_box=True 이고 "
                "estimator_clip 이 None 이다 — 추정기가 제거된 상자에서 포화한다. "
                "estimator_box=False 로 두거나 estimator_clip 을 명시할 것")
        # ★STATE_DIM 을 인스턴스 값으로 승격한다 — 센서 모드면 μ̂ 3칸이 붙어 16.
        #   모든 평가 스크립트가 env.observation_space.shape[0] 을 읽으므로
        #   **다른 파일은 하나도 고칠 필요가 없다.**
        # 센서 모드면 μ̂ 3칸 + 속도채널 기만비율 ρ 1칸이 붙어 17.
        # ★ρ 는 **진짜 상태 x 에만** 들어가고 관측 õ 에서는 0 으로 가려진다
        #   (드론은 속도 채널이 기만됐는지 알 수 없다).  적대자·크리틱만 본다.
        # ★기호 주의: 이 파일에서 s 는 **상태 벡터**를 가리킨다(step 참조).
        #   기만 비율은 ρ 로 쓴다 — 두 뜻으로 겹쳐 쓰지 않는다.
        self.STATE_DIM    = 17 if self._sensor_on else 13
        self._imu_bias    = np.zeros(3, dtype=np.float64)
        self._mu_hat      = np.zeros(3, dtype=np.float32)
        self._est_t       = 0.0
        self._kf_x        = np.zeros((3, 3))   # 축별 상태 [μ, μ̇, b]
        self._kf_P        = np.zeros((3, 3, 3))
        self._zeta      = self.ZETA      if zeta      is None else float(zeta)
        # 축별 크기 한계 벡터 [xy, xy, z] — np.clip이 배열 경계를 지원하므로 벡터로 보관.
        self._mu_max_vec = np.array(
            [self._mu_max_xy, self._mu_max_xy, self._mu_max_z], dtype=np.float32)

        # --- 적대자 배리어 (기본 OFF) ---
        self._eps_yaw    = float(eps_yaw_rate)
        self._mu_barrier = float(mu_barrier)
        box_diag = float(np.linalg.norm(self._mu_max_vec))
        # R² 를 미리 계산해 보관 (매 스텝 제곱근을 피한다).
        self._mu_bar_r2 = (float(mu_barrier_radius) * box_diag) ** 2
        if self._mu_barrier > 0.0:
            # 배리어 반경 R 은 박스 대각의 배수로 정의된다 → 박스를 끄면 근거가 없다.
            assert self._mu_clip, (
                "mu_barrier>0 과 mu_clip=False 는 함께 쓸 수 없다 — 배리어 반경 R 이 "
                "박스 대각의 배수로 정의되므로 박스를 끄면 R 의 정의가 사라진다")
            # 도달 가능 최대점(박스 대각)에서 배리어가 유한한지 확인 — R > 박스대각 필수.
            assert self._mu_bar_r2 > box_diag ** 2 + 1e-9, (
                f"배리어 반경 R({np.sqrt(self._mu_bar_r2):.3f})이 박스 대각"
                f"({box_diag:.3f}) 이하다 → μ가 도달 가능한 지점에서 log(0)=−∞")
            # naive 피해자 기준 예측 최적 ‖μ‖ (검증용 로그).
            #   J(m) = (α−η²)m² + η_b·log(1 − m²/R²)  →  m* = √(R² − η_b/(α−η²))
            eff = self.ALPHA - self._eta ** 2
            m2 = self._mu_bar_r2 - (self._mu_barrier / eff if eff > 0 else float("inf"))
            pred = np.sqrt(m2) if m2 > 0 else 0.0
            print(f"[env] μ 배리어 η_b={self._mu_barrier:g}, "
                  f"R={np.sqrt(self._mu_bar_r2):.3f} (박스대각 {box_diag:.3f}) → "
                  f"naive 피해자 기준 예측 최적 ‖μ‖ = {min(pred, box_diag):.3f}"
                  + ("  ★예측이 박스를 넘음 → 배리어가 사실상 무효★"
                     if pred >= box_diag else ""))

        # --- 왜곡/프레임 관련 내부 상태 ---
        self._n_frames = self.NUM_FRAMES if num_frames is None else int(num_frames)
        # 이번 스텝에 실제 적용된(제약 통과 후) 왜곡 벡터. 비용 계산·info에 사용.
        self._mu      = np.zeros(3, dtype=np.float32)
        # 직전 스텝의 μ — rate clip의 기준점. reset 시 0으로 초기화.
        self._mu_prev = np.zeros(3, dtype=np.float32)
        self._budget_used = 0.0
        # 마지막 스텝 비용 성분 (평가에서 추종 비용만 따로 읽기 위함 — Phase 1과 동일).
        self._last_c_user  = 0.0
        self._last_c_track = 0.0   # ζ를 뺀 순수 추종 비용 (평가 지표 분해용)
        self._last_c_dist  = 0.0
        self._last_c_bar   = 0.0   # 적대자 배리어 항 (배리어 OFF면 항상 0)
        self._last_fail    = False
        # 진짜 상태 프레임 큐(크리틱용)와 관측 프레임 큐(액터용)를 "따로" 유지.
        self._state_queue: deque = deque(maxlen=self._n_frames)  # 진짜 x 프레임들
        self._obs_queue:   deque = deque(maxlen=self._n_frames)  # 관측 õ 프레임들

        # --- 부모(BaseRLAviary) 초기화 ---
        # 주의: super().__init__() 내부에서 _observationSpace()가 호출되므로,
        #       그 시점엔 아래 self.observation_space 재정의가 아직 안 되어 있다.
        #       (그래서 _observationSpace()는 단일프레임 13차원을 반환하도록 해 둠)
        super().__init__(
            drone_model=drone_model,
            num_drones=1,                 # Phase 2도 단일 드론
            initial_xyzs=initial_xyzs,
            initial_rpys=initial_rpys,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=ObservationType.KIN,      # 운동학(kinematic) 관측 사용
            act=ActionType.RPM,           # 행동을 RPM(프로펠러 회전수)으로 해석
        )

        # 에피소드 길이를 부모 속성에 반영 (_computeTruncated에서 사용).
        self.EPISODE_LEN_SEC = episode_len_sec

        # 제어 1스텝의 실제 시간 [s]. rate clip 한 스텝 허용치 = pull_rate * dt.
        # (ctrl_freq=30 → dt≈0.033s → 스텝당 최대 약 0.033 m 이동 가능)
        self._ctrl_dt = 1.0 / ctrl_freq

        # ★적대자 행동의 의미 (2026-08-12 추가)
        #   "position": adv_action = μ 자체. 환경이 박스·rate clip을 걸어 잘라낸다.
        #               → 기존 동작. 저장된 모델·스푸퍼가 그대로 작동한다.
        #   "velocity": adv_action = μ̇ [m/s]. 환경이 rate clip 후 적분한다.
        #               → rate 제약이 행동 공간의 정의로 흡수되므로 매 스텝
        #                 잘라낼 일이 없다. 탐험 노이즈가 행동 범위 기준으로
        #                 정상 스케일되고, 백색 노이즈의 적분이 시간 상관을
        #                 만들어 OU 노이즈를 따로 쓸 필요가 없다.
        #   두 모드는 수학적으로 동치다 — μ̇=(μ_desired−μ_prev)/Δt 로 변환하면
        #   position 모드의 rate clip과 같은 결과가 나온다(mu_dot_from_target 참조).
        assert adv_action_mode in ("position", "velocity")
        self.adv_action_mode = adv_action_mode

        # --- 관측 공간을 스택 차원(STATE_DIM * n_frames)으로 최종 재정의 ---
        # 진짜 x 스택과 관측 õ 스택은 차원이 같으므로 공간 정의는 하나로 충분.
        obs_dim = self.STATE_DIM * self._n_frames
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

    # ------------------------------------------------------------------ #
    # 외부 공개 인터페이스 (학습 루프에서 직접 호출)
    # ------------------------------------------------------------------ #

    def reset(self, seed=None, options=None):
        """
        환경을 초기화하고 (진짜 스택, 관측 스택, info)를 반환한다.

        리셋 직후엔 적이 아직 행동하지 않았으므로 μ = 0, 즉 õ_0 = x_0.
        (두 큐가 같은 프레임으로 채워지며, 첫 step부터 갈라진다.)
        """
        # 부모 reset은 (obs, info)를 주지만, obs는 우리가 안 쓰므로 버린다(_ 처리).
        _, info = super().reset(seed=seed, options=options)

        # --- 목표 무작위화: 새 에피소드의 목표를 박스에서 균등 샘플 ---
        # 부모 reset 이후에 샘플해야 seed 인자가 self.np_random에 반영된 뒤라
        # 재현 가능하다. 상태가 오차 기반(e^p = target − p)이므로 정책 입장에선
        # "목표가 바뀐다"가 아니라 "다양한 초기 오차에서 시작한다"로 나타난다.
        if self._randomize_target:
            self.target_pos = np.array([
                self.np_random.uniform(-self.TARGET_XY_RANGE, self.TARGET_XY_RANGE),
                self.np_random.uniform(-self.TARGET_XY_RANGE, self.TARGET_XY_RANGE),
                self.np_random.uniform(*self.TARGET_Z_RANGE),
            ], dtype=np.float32)

        # μ 상태 초기화 — rate clip 기준점도 0에서 시작.
        self._mu      = np.zeros(3, dtype=np.float32)
        self._mu_prev = np.zeros(3, dtype=np.float32)
        self._budget_used = 0.0
        self._detected = False       # 탐지 상태도 에피소드마다 초기화
        if self._sensor_on:
            self._sensor_reset()

        # 초기 상태 13차원을 구해, 두 큐를 같은 상태 4개로 가득 채운다.
        # (시작 시점엔 과거 프레임이 없으므로 현재 상태를 복제해 채우는 관례.)
        s0 = self._rddpg_state()
        o0 = s0.copy()
        if self._sensor_on:
            o0[16] = 0.0                 # ★관측에서는 s 를 가린다 (step 과 동일 규약)
        for _ in range(self._n_frames):
            self._state_queue.append(s0.copy())  # copy로 참조 공유 방지
            self._obs_queue.append(o0.copy())    # 아직 기만 전이므로 나머지는 õ = x

        return self._stacked_state(), self._stacked_obs(), info

    def step(self, user_action: np.ndarray, adv_action: np.ndarray):
        """
        제어 1스텝 진행. (사용자 프로펠러 명령 + 적대자 왜곡 벡터를 모두 받음)

        Parameters
        ----------
        user_action : (4,) [-1, 1]로 정규화된 프로펠러 명령
        adv_action  : (3,) 적대자가 "원하는" 위치 왜곡 벡터 μ [m].
                      내부에서 크기 clip + rate clip을 거친 값이 실제 적용된다.

        Returns
        -------
        state_stack : (52,) 진짜 상태 스택   → 크리틱 학습용
        obs_stack   : (52,) 관측 스택   → 액터 입력용
        cost        : float  게임 비용 (진짜 상태로 채점, 낮을수록 사용자 유리)
        terminated  : bool   실패로 인한 종료 여부
        truncated   : bool   시간 초과로 인한 종료 여부
        info        : dict   (실제 적용 μ 등 — 버퍼에는 info["mu"]를 저장할 것)
        """
        # --- μ 갱신 (행동의 의미는 adv_action_mode가 결정) ---
        # ★순서 주의: _mu_prev를 먼저 "직전 μ"로 갱신한 뒤 제약을 적용한다.
        #   _constrain_mu()는 self._mu_prev를, _integrate_mu()는 self._mu를 기준점으로
        #   쓰는데, 이 시점에서는 둘 다 "직전 μ"를 가리켜야 한다.
        self._mu_prev = self._mu.copy()      # 적대자가 행동을 고를 때의 μ
        if self._detected:
            # 이미 들켰다 — 수신기가 진짜 신호를 재획득했으므로 스푸핑은 없다.
            self._mu = np.zeros(3, dtype=np.float32)
        elif self._adv_budget > 0.0 and self._budget_used >= self._adv_budget:
            # 예산 소진 — μ̇=0 강제. μ 는 그자리에 얼어붙는다(주차는 공짜).
            pass                              # self._mu 를 그대로 둔다
        elif self.adv_action_mode == "velocity":
            self._mu = self._integrate_mu(np.asarray(adv_action, dtype=np.float32))
        else:
            self._mu = self._constrain_mu(np.asarray(adv_action, dtype=np.float32))

        # 예산 차감은 **실제 실행된** μ̇ 로 한다 (상자 clip 을 통과한 뒤 값).
        if self._adv_budget > 0.0:
            _md = (self._mu - self._mu_prev) / self._ctrl_dt
            self._budget_used += float(np.dot(_md, _md)) * self._ctrl_dt

        # --- 스푸핑 탐지 (기본 OFF: detect_pfa=0 이면 아래가 통째로 건너뛴다) ---
        # ■ 왜 필요한가
        #   c_user ≈ αk²‖μ‖² 와 벌점 η²‖μ‖² 가 **같은 차수**라, 적대자 목적함수는
        #       J_adv = (αk² − η²)‖μ‖²
        #   가 되어 계수의 부호만 남는다 — 무한히 밀거나 아예 포기하거나, 중간이 없다.
        #   실측(2026-09-01, 5 seed): 요청 ‖μ̇‖ 중앙 1.73, **1.0 미만이 0%**.
        #   η 를 무엇으로 두든 argmax 가 경계다. H∞ 가 크기를 정하지 못한다.
        #
        # ■ 탐지가 그 대칭을 깬다
        #   들키면 공격이 끊기므로 피해가 ‖μ‖² 로 계속 자라지 못한다(포화).
        #   빠르게 밀면 초당 피해는 크지만 금방 끝나고, 느리면 오래 가지만 약하다
        #   → 중간에 봉우리가 생긴다. 벌점을 키우는 방식(로그 배리어)과 반대 방향이며,
        #   배리어는 이미 8런×2M 으로 기각됐다(게임이 쉬워져 거부를 못 배움).
        #
        # ■ 무엇을 끊는가 — ★적대자만. 에피소드는 끝내지 않는다.
        #   에피소드를 끝내면 조기 종료가 다시 보상이 되어 ζ 문제가 재발한다
        #   (rddpg_asym.py:676 의 (1−done) 부트스트랩 차단). 물리적으로도
        #   "스푸퍼가 들키면 수신기가 진짜 신호를 재획득한다"가 맞다.
        if self._detect_pfa > 0.0 and not self._detected:
            v = float(np.linalg.norm(self._mu - self._mu_prev) / self._ctrl_dt)
            if self.np_random.random() < self.detect_hazard(v):
                self._detected = True
                self._mu = np.zeros(3, dtype=np.float32)

        # 부모 step은 (NUM_DRONES, 4) 형태의 행동을 기대하므로 형태를 맞춘다.
        gym_action = user_action.reshape(1, 4)

        # 부모 step 실행 → 내부에서 _preprocessAction, _physics가 서브스텝만큼 돈다.
        # Phase 1과 달리 외력 주입이 없으므로 dynamics는 순수 프로펠러 추력만으로 진행.
        # 반환되는 obs/reward는 우리가 직접 다시 계산하므로 버린다.
        _, _, term, trunc, info = super().step(gym_action)

        # --- 진행 후의 새 프레임을 두 큐에 각각 push ---
        s = self._rddpg_state()          # 진짜 상태 x_{t+1}
        if not self._sensor_on:
            o = s.copy()
            o[0:3] += self._mu           # 기존: 위치오차 3칸에만 μ_t 가산
        else:
            # 센서 모드: 잡음·속도기만을 넣고 추정기를 갱신한다.
            # ★_sensor_update 가 μ̂ 를 갱신하므로 반드시 _rddpg_state() **뒤에**
            #   불러야 s 와 o 의 μ̂ 칸이 같은 시점 값이 된다.
            obs_ep, obs_ev = self._sensor_update(s[0:3], s[3:6])
            o = s.copy()
            o[0:3] = obs_ep              # e^p + μ + n_p
            o[3:6] = obs_ev              # e^v + μ̇ + n_v   ← ①속도 기만
            o[13:16] = self._mu_hat      # ②추정기 출력
            s[13:16] = self._mu_hat      # x 도 같은 값 (차원 일치)
            o[16]    = 0.0               # ★ρ 는 드론에게 숨긴다 (x 에만 남는다)
        self._state_queue.append(s)      # (copy 불필요 — s는 새로 만든 배열)
        self._obs_queue.append(o)

        # 이번 스텝의 비용을 계산 (진짜 상태 + 실제 적용된 μ 기준).
        cost = self._rddpg_cost()

        return (self._stacked_state(), self._stacked_obs(),
                cost, bool(term), bool(trunc), info)

    # ------------------------------------------------------------------ #
    # 내부 헬퍼
    # ------------------------------------------------------------------ #

    def _constrain_mu(self, mu_raw: np.ndarray) -> np.ndarray:
        """
        적대자가 원하는 왜곡 벡터를 물리적으로 가능한 값으로 제한한다.

        1) 축별 크기 clip: 수평 ±mu_max_xy, 수직 ±mu_max_z.
        2) rate clip: 직전 μ에서 한 스텝에 pull_rate·Δt 이상 못 움직인다.
           (요청 방향은 유지한 채 이동 거리만 줄이는 "방향 보존" 스케일링.)
        두 endpoint가 모두 박스 안이므로, 그 사이를 잇는 볼록결합인 결과도
        박스 안에 있다 → 크기 clip을 다시 할 필요가 없다.
        """
        # 1) 축별 크기 clip (np.clip은 배열 경계를 지원).
        #    mu_clip=False 면 이 단계를 건너뛴다 (rate 한계만 남는다).
        mu = (np.clip(mu_raw, -self._mu_max_vec, self._mu_max_vec)
              if self._mu_clip else np.asarray(mu_raw, dtype=np.float32))

        # 2) rate clip: 직전 μ로부터의 변위를 한 스텝 허용치로 제한.
        delta    = mu - self._mu_prev            # 이번 스텝 요청 변위
        max_step = self._pull_rate * self._ctrl_dt   # 한 스텝 최대 이동 거리 [m]
        norm     = float(np.linalg.norm(delta))
        if norm > max_step:
            # 방향은 유지하고 크기만 max_step으로 축소.
            mu = self._mu_prev + delta * (max_step / norm)

        return mu.astype(np.float32)

    def _integrate_mu(self, mu_dot_raw: np.ndarray) -> np.ndarray:
        """
        adv_action_mode="velocity" 용 — 요청된 μ̇를 rate 한계 안으로 넣고 적분한다.

        1) rate 한계: ‖μ̇‖ ≤ pull_rate (방향 보존 스케일링)
        2) 적분 후 박스 clip: μ ← clip(μ + μ̇·Δt, ±상자)

        position 모드와 달리 매 스텝 "요청과 실행이 어긋나는" 일이 거의 없다 —
        액터 출력이 이미 [−pull_rate, pull_rate] 범위이므로 1)은 대각선 방향
        요청에서만 걸리고, 2)는 경계에 닿았을 때만 걸린다.
        """
        md = np.asarray(mu_dot_raw, dtype=np.float32)
        n  = float(np.linalg.norm(md))
        if n > self._pull_rate:
            md = md * (self._pull_rate / n)
        mu = self._mu + md * self._ctrl_dt
        if self._mu_clip:            # mu_clip=False 면 크기 상한 없음 (rate 만 남음)
            mu = np.clip(mu, -self._mu_max_vec, self._mu_max_vec)
        return mu.astype(np.float32)

    # ------------------------------------------------------------------ #
    # 센서 모델과 μ 추정기 (sensor_noise_p > 0 일 때만 동작)
    # ------------------------------------------------------------------ #

    def _sensor_reset(self):
        """에피소드 시작: 가속도계 바이어스를 새로 뽑고 추정기를 비운다."""
        self._imu_bias = (self.np_random.normal(0.0, self._sig_b, 3)
                          if self._sig_b > 0 else np.zeros(3))
        # 속도 채널 기만 비율 ρ.  "random" 일 때만 난수를 소비한다 —
        # 고정값이면 RNG 스트림이 종전과 완전히 같아 재현성이 유지된다.
        if isinstance(self._spoof_cfg, str):
            self._spoof_vel = float(self.np_random.uniform(0.0, 1.0))
        self._mu_hat = np.zeros(3, dtype=np.float32)
        self._est_t = 0.0
        self._kf_x = np.zeros((3, 3))
        for ax in range(3):
            self._kf_P[ax] = np.diag([1e-4, 1.0, 1e-2])
        # --- 검사 B(위치 채널) 상태 -------------------------------------
        self._Vint     = np.zeros(3)              # ∫ẽ^v dt (관측 속도의 누적)
        self._Zbuf     = deque(maxlen=self._pos_W)
        self._Zref     = None                     # 초반 W0 스텝 평균 (μ≈0 기준점)
        self._Zref_acc = np.zeros(3)
        self._last_pos_hat = np.zeros(3, dtype=np.float32)
        self._RZbuf = deque(maxlen=self._baro_W)  # 검사 C(기압계) 창
        self._imu_drift = np.zeros(3)             # ∫R(t)·b_기체 dt  (항법 좌표계)
        # --- ρ 무관 필터 상태 ---------------------------------------------
        self._rv_int = np.zeros(3)                # ∫r_v dt
        self._rf_x   = np.zeros((3, 4))           # 축별 [μ, μ̇, ν, ν̇]
        self._rf_P   = np.zeros((3, 4, 4))
        self._rf_init = False                     # 첫 스텝에 x0·P0 를 잡는다

    def _sensor_update(self, ep_true, ev_true):
        """관측 잔차를 만들고 μ̂ 를 한 스텝 갱신한다.

        드론이 실제로 계산할 수 있는 두 잔차만 쓴다:
            r_v = GPS속도 − 관성속도 = μ̇ − b·t + (n_v − n_i)
            r_z = GPS고도 − 기압고도 = μ_z + (n_p − n_a)     ← z 는 뺄셈 한 번
        반환: (관측용 위치오차, 관측용 속도오차)
        """
        dt = self._ctrl_dt
        t  = self._est_t
        mu = self._mu.astype(np.float64)
        mud = (self._mu - self._mu_prev) / dt

        n_p = self.np_random.normal(0.0, self._sig_p, 3) if self._sig_p > 0 else np.zeros(3)
        n_v = self.np_random.normal(0.0, self._sig_v, 3) if self._sig_v > 0 else np.zeros(3)
        n_i = self.np_random.normal(0.0, self._sig_i, 3) if self._sig_i > 0 else np.zeros(3)
        n_a = self.np_random.normal(0.0, self._sig_a)    if self._sig_a > 0 else 0.0

        obs_ep = ep_true + mu + n_p                              # GPS 위치오차
        obs_ev = ev_true + self._spoof_vel * mud + n_v            # GPS 속도오차 ①
        # ── 관성 속도오차 ④ ────────────────────────────────────────
        #   ★가속도계는 기체에 고정되어 있으므로 결함(바이어스)도 기체 좌표계에
        #     고정이다. 항법 좌표계로 본 오차 벡터는 상수가 아니라 자세에 따라
        #     회전한다:   드리프트(t) = ∫ R(τ)·b_기체 dτ
        #     R = getMatrixFromQuaternion(q) 는 기체→세계 변환이다
        #     (BaseAviary.py:594 에서 기체 전방 [1000,0,0] 을 세계 목표점으로
        #      바꾸는 데 쓰고, :774 에서 전치로 세계→기체 를 쓴다).
        #   ★왜 중요한가: "nav" 로 두면 드리프트가 b·t 로 시간에 정비례하고,
        #     시간에 정비례하는 기만 속도(μ̇ = c·t)와 **수학적으로 구별 불가**가
        #     된다. 즉 칼만의 바이어스 상태가 그 공격을 통째로 흡수해 눈이 먼다.
        #     기체 좌표계면 자세와 함께 흔들리므로(드론은 자기 자세를 안다)
        #     두 원인이 분리된다 — 항법 분야의 "바이어스는 기동 중에만
        #     관측 가능하다" 는 사실 그대로다.
        #   ★이름 주의: 이 함수 아래쪽 칼만 블록이 측정잡음을 R 로 쓴다.
        #     회전 행렬은 R_bw (body→world) 로 구분해 이름 충돌을 피한다.
        #   ★한 스텝 차이: "body" 는 이번 스텝의 증분을 포함하므로 첫 측정에서
        #     drift ≈ b·dt 이고, "nav" 는 t=0 이라 0 이다. 측정은 물리가 dt 만큼
        #     진행된 **뒤에** 일어나므로 "body" 쪽이 옳다. "nav" 는 옛 거동을
        #     그대로 재현하기 위한 절제용이므로 고치지 않고 남긴다.
        if self._bias_frame == "body":
            q = self._getDroneStateVector(0)[3:7]
            R_bw = np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)
            self._imu_drift = self._imu_drift + (R_bw @ self._imu_bias) * dt
            drift = self._imu_drift
        else:
            drift = self._imu_bias * t          # 옛 거동 (한 스텝 늦음)
        imu_ev = ev_true + drift + n_i
        baro_z = ep_true[2] + n_a                                 # 기압 고도오차 ④

        r_v = obs_ev - imu_ev
        r_z = obs_ep[2] - baro_z
        # 진단용 노출 — 대입만 하므로 거동에 영향이 없다.  Q 조율 등
        # 외부 추정기 실험이 같은 잔차 스트림을 쓸 수 있게 한다.
        self._last_r_v = r_v.copy()
        self._last_r_z = float(r_z)

        # ── 검사 B(위치 채널) ───────────────────────────────────────
        #   Z ≡ ẽ^p − ∫ẽ^v dt
        #     = [e^p(t) − ∫e^v dt] + (1−ρ)·μ(t) + n_p(t) − ∫n_v
        #     = e^p(0) + (1−ρ)·μ(t) + 잡음        ← 궤적 항이 상쇄된다
        #   (이산화 오차는 실측 RMS 0.017~0.025 m 로 무시 가능)
        #   따라서 초반 W0 스텝 평균(그때 μ≈0)을 빼면 (1−ρ)·μ 가 남는다.
        #   검사 A(r_v)가 ρ·μ̇ 를 주므로 **둘을 더하면 ρ 와 무관하게 μ 가 된다.**
        #   위치 잡음(σ_p)이 커서 창 W 이동평균이 필수다.
        # ★(Q_μ̇, W, W0) 는 140개 격자를 훑어 정했다 — 공격자가 (파형 6 × 속도기만
        #   비율 ρ 3) 중 최악을 고르고 방어자가 신뢰도 λ 를 최적화한 뒤의 최악 잔차².
        #     기준선(추정기 폐기) 2.0900
        #     융합 (1e-2, 60, 10)  1.3292  이득 36.4%   ← 채택
        #     융합 (3e-2, 60,  5)  1.4872  이득 28.8%
        #     속도채널 단독        2.0822~2.0897  이득 0.0~0.4%  (Q 1e-4~1e0 전 구간)
        #   최악 공격은 일관되게 "램프 + 속도 무기만(ρ=0)" 이다.
        self._Vint = self._Vint + obs_ev * dt
        Z = obs_ep - self._Vint
        self._Zbuf.append(Z)
        if self._Zref is None:
            self._Zref_acc = self._Zref_acc + Z
            if len(self._Zbuf) >= self._pos_W0:
                self._Zref = self._Zref_acc / float(self._pos_W0)
        pos_hat = (np.mean(self._Zbuf, axis=0) - self._Zref
                   if self._Zref is not None else np.zeros(3))
        self._last_pos_hat = pos_hat.astype(np.float32)

        # ── 검사 C(기압계) ─────────────────────────────────────────
        #   r_z = ẽ^p_z − 기압고도 = μ_z + (n_p,z − n_a)
        #   ★μ_z 를 **직접** 준다 — ρ 와 완전히 무관하다(실측: ρ=0/0.5/1.0 에서
        #     r_z − μ_z 의 표준편차가 1.0162 로 동일). 즉 공격자의 채널 선택에
        #     면역인 제3의 채널이다.  단 z 축에 한한다.
        #   잡음은 hypot(σ_p, σ_a)=1.02 로 **GPS 위치잡음이 지배**하므로
        #   한 스텝 원값은 쓸 수 없고 창평균이 필수다.
        #   실측(λ 최적화 후 최악 잔차², 기준선 2.0900):
        #     기압계 안 씀            1.3292  36.4%
        #     원값 0.05 혼합(구버전)   1.3275  36.5%
        #     창평균 W=60 만 사용     1.2655  39.4%   ← 채택
        #     창평균 W=120 만 사용    1.2624  39.6%   (차이 0.3%, 창을 길게 안 잡음)
        self._RZbuf.append(float(r_z))
        baro_z_hat = float(np.mean(self._RZbuf))

        if self._estimator == "rhofree":
            # w = ∫r_v dt + Z.   Z 는 위 검사 B 의 원값(창평균 전) 이어야 한다 —
            # 항등식이 원값 수준에서 성립하므로 여기서 평활하면 μ 까지 뭉갠다.
            self._rv_int = self._rv_int + r_v * dt
            w = self._rv_int + Z                       # (3,)  = μ + ν + 잡음
            Rw = max(self._sig_p, 1e-3) ** 2
            Rz = max(float(np.hypot(self._sig_p, self._sig_a)), 1e-3) ** 2
            A = np.array([[1.0, dt, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0, dt], [0.0, 0.0, 0.0, 1.0]])
            Q = np.diag([1e-10, self._kf_q_mudot, 1e-10, self._q_nudd])
            Hw = np.array([1.0, 0.0, 1.0, 0.0])
            if not self._rf_init:
                # μ(0)=0 은 확실(에피소드 시작에 기만이 없다) → P[μ,μ] 작게.
                # ν 는 e^p(0) 을 포함해 전혀 모른다 → 크게.
                for ax in range(3):
                    self._rf_x[ax] = np.array([0.0, 0.0, float(w[ax]), 0.0])
                    self._rf_P[ax] = np.diag([1e-6, 1.0, self._sig_p ** 2 * 3.0, 0.5])
                self._rf_init = True
            for ax in range(3):
                x = A @ self._rf_x[ax]
                P = A @ self._rf_P[ax] @ A.T + Q
                S = float(Hw @ P @ Hw) + Rw
                K = (P @ Hw) / S
                x = x + K * (float(w[ax]) - float(Hw @ x))
                P = P - np.outer(K, Hw @ P)
                if ax == 2 and self._baro_w > 0.0:
                    # 검사 C 를 z 축의 **두 번째 측정**으로.  ρ 와 무관하다.
                    Hz = np.array([1.0, 0.0, 0.0, 0.0])
                    S = float(Hz @ P @ Hz) + Rz
                    K = (P @ Hz) / S
                    x = x + K * (float(r_z) - float(Hz @ x))
                    P = P - np.outer(K, Hz @ P)
                self._rf_x[ax] = x
                self._rf_P[ax] = P
            self._mu_hat = self._rf_x[:, 0].astype(np.float32)
        elif self._estimator == "int":
            self._mu_hat = (self._mu_hat + (r_v * dt)).astype(np.float32)
        elif self._estimator == "kf":
            # 축별 [μ, μ̇, b],  관측 r_v = μ̇ − b·t
            R = max(float(np.hypot(self._sig_v, self._sig_i)), 1e-3) ** 2
            A = np.array([[1.0, dt, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            Q = np.diag([1e-10, self._kf_q_mudot, 1e-8])
            H = np.array([0.0, 1.0, -t])
            for ax in range(3):
                x = A @ self._kf_x[ax]
                Pm = A @ self._kf_P[ax] @ A.T + Q
                S = float(H @ Pm @ H) + R
                K = (Pm @ H) / S
                x = x + K * (float(r_v[ax]) - float(H @ x))
                self._kf_P[ax] = Pm - np.outer(K, H @ Pm)
                self._kf_x[ax] = x
            self._mu_hat = self._kf_x[:, 0].astype(np.float32)
        # ── 두 채널 융합 ────────────────────────────────────────────
        #   μ̂ = KF(r_v)  +  위치채널(pos_hat)
        #      → ρ·μ     +   (1−ρ)·μ        = μ    (ρ 와 무관)
        # ★단일 채널만 쓰면 공격자가 ρ 를 바꿔 무력화한다.
        #   실측(이 환경의 내부 추정기, n=60, 같은 seed 로 짝지음,
        #        ζ포함 임무총비용의 **최악 공격** 값 ± 표준오차):
        #     추정기 폐기      25450 ± 803   (최악 = 기만 램프)
        #     속도채널 단독    24202 ± 1026  차이 1248 ± 1303,  t=0.96  → **유의하지 않음**
        #     두 채널 융합     20600 ±  708  차이 4850 ± 1070,  t=4.53  → 19.1% ★유의
        #   조건별 대응비교(기준선 − 융합)를 보면 구조가 분명하다:
        #     기만 램프  +8312 ± 336 (t=24.8)   무기만 램프 +4546 ± 492 (t=9.3)
        #     기만 P8      +38 ± 356 (t=0.1)    무기만 P8    +969 ± 350 (t=2.8)
        #     공격없음   −1737 ± 411 (t=−4.2)  ← 평상시 비용은 오히려 는다
        #   즉 융합은 P8(진동)을 덜 아프게 만드는 것이 아니라 **램프를 무력화**해서
        #   공격자의 최선을 램프에서 P8 로 밀어내고, 그 결과 최악값이 내려간다.
        #   오프라인 잔차² 기준으로도 단일 채널은 Q 1e-4~1e0 전 구간에서 0.0~0.4%.
        if self._estimator == "rhofree":
            # ★검사 B·C 를 이미 필터 **안에서** 측정으로 썼다.  밖에서 또 더하면
            #   같은 정보를 두 번 세게 된다.  clip 만 적용한다.
            if self._est_box:
                lim = (self._mu_max_vec if self._est_clip is None else self._est_clip)
                self._mu_hat = np.clip(self._mu_hat, -lim, lim).astype(np.float32)
        elif self._estimator != "none":
            if self._fuse_pos:
                self._mu_hat = (self._mu_hat + pos_hat).astype(np.float32)
            # z 축: 검사 C(창평균 기압계 잔차)로 대체·혼합한다.
            # baro_weight=1.0 이면 z 를 통째로 검사 C 로 바꾼다(실측 최선).
            if self._baro_w > 0.0:
                self._mu_hat[2] = np.float32(
                    (1.0 - self._baro_w) * self._mu_hat[2]
                    + self._baro_w * baro_z_hat)
            if self._est_box:
                lim = (self._mu_max_vec if self._est_clip is None else self._est_clip)
                self._mu_hat = np.clip(self._mu_hat, -lim, lim).astype(np.float32)
        self._est_t = t + dt
        return obs_ep.astype(np.float32), obs_ev.astype(np.float32)

    def adv_aux(self) -> np.ndarray:
        """적대자 신경망 입력에 붙일 보조 벡터 — 환경이 유일한 출처다.

        예산이 꺼져 있으면 μ(3차원) 만, 켜져 있으면 [μ, 잔량비](4차원).

        ★왜 환경이 만드는가
            호출부(train_phase2 / train_best_response / evaluation_matrix /
            mu_rate …)가 각자 조립하면 한 곳만 놓쳐도 조용히 다른 실험이 된다.
            실제로 로더 통합 지점을 두 번 놓친 전례가 있다. 여기 한 곳만 보면
            되도록 만든다. 차원은 adv_aux_dim() 로 물어본다.
        """
        if self._adv_budget <= 0.0:
            return self._mu.copy()
        frac = max(0.0, 1.0 - self._budget_used / self._adv_budget)
        return np.concatenate([self._mu, [frac]]).astype(np.float32)

    def adv_aux_dim(self) -> int:
        """adv_aux() 가 내는 벡터의 차원 (에이전트 생성 시 필요)."""
        return 3 if self._adv_budget <= 0.0 else 4

    def mu_dot_from_target(self, mu_desired: np.ndarray) -> np.ndarray:
        """
        "μ를 여기로 옮기고 싶다"를 velocity 모드용 μ̇로 변환.

        스크립트 스푸퍼(RandomSpoofer/SlowDriftSpoofer)는 μ 위치를 내놓으므로,
        velocity 모드 환경에서 쓰려면 이 변환이 필요하다. rate clip은 환경이
        적용하므로 여기서는 나누기만 한다 — 결과는 position 모드와 동치다.
        """
        return ((np.asarray(mu_desired, dtype=np.float32) - self._mu)
                / self._ctrl_dt).astype(np.float32)

    @classmethod
    def derive_zeta(cls, target_xy_range=None, target_z_range=None,
                    gamma: float = 0.99, alpha: float = None,
                    target_pos=None) -> float:
        """과제 규모로부터 ζ 를 유도한다 (2026-08-29 신설).

        ■ 왜 유도해야 하나 — ζ 는 손으로 고를 값이 아니다
            추락하면 done=1 이라 부트스트랩이 잘린다(rddpg_asym.py:676):
                target_q = cost + (1 - done) * gamma * q_next
            즉 "추락 이후의 가치 = 0" 이다. 비용을 **합산**하는 문제에서
            "미래 비용 0" 은 최고의 결과이므로, ζ 가 없으면 **자살이 항상 최적**이다.
            ζ 는 그 구멍을 막는 장치이고, 따라서 크기에 정답이 있다.

            이 기제는 2026-08-03 에 이미 진단돼 있었다(위 ZETA 주석: "ζ는 자살
            임계값을 결정한다 … 남은 비용 G_t > ζ 인 상태에서는 지금 추락이 더 싸다").
            이 함수는 그때의 경험적 처방(ζ=1000→10000)을 해석적으로 일반화한 것이다.

        ■ 유도 — "추락 ≡ 포기" 가 되는 중립점
            추락한 드론은 실패 반경에 떠 있는 것이 아니라 **떨어진 자리**에 영원히
            누워 있다. 그 자리는 대략 임무 거리 d̄ 만큼 목표에서 떨어져 있으므로,
            그 상태의 할인 계속비용은

                ζ* = α · d̄² / (1 − γ)

            이고, 이것은 **"이륙을 아예 안 한 정책"의 비용과 정확히 같다.**
            따라서 ζ* 는 추락에 상도 벌도 주지 않는 유일한 지점이다:

                ζ ≪ ζ*  →  추락이 포기보다 싸다        →  자살 (2026-08-28 실측: 8런 전부)
                ζ  = ζ* →  추락 ≡ 포기                 →  중립
                ζ ≫ ζ*  →  추락이 포기보다 훨씬 비싸다  →  위험회피로 미이륙 (과거 관측)

            검증: 기존 과제(목표 ±1.5 m)에 적용하면 ζ* = 2,370 이고 실제로 쓰던
            값이 1,000 이었다 — 같은 자릿수다. 반면 "실패 반경에 갇힌다"고 보는
            α·R²/(1−γ) 는 25,000 으로 25배 과대해 기각했다.

        ■ d̄ (RMS 거리) 는 해석적으로 구한다
            목표가 [-R,R]² × [zlo,zhi] 균등, 드론이 (0, 0, INIT_Z) 출발이므로
                E[x²] = E[y²] = R²/3
                E[(z−z0)²] = (zhi−zlo)²/12 + ((zlo+zhi)/2 − z0)²
            (고정 목표면 그냥 그 목표까지의 거리를 쓴다.)

        ■ 한계
            "떨어진 자리 = 임무 거리" 는 근사다. 실제 추락 지점 분포는 정책에
            따라 다르다. 그래서 이 값은 **파일럿 스윕의 중심**으로 쓰고, 주변
            {0.5×, 1×, 2×, 4×} 를 훑어 두 병리 사이의 창을 실측할 것.
        """
        a = cls.ALPHA if alpha is None else float(alpha)
        z0 = cls.INIT_Z
        if target_xy_range is None and target_pos is not None:
            d2 = float(np.sum((np.asarray(target_pos, dtype=np.float64)
                               - np.array([0.0, 0.0, z0])) ** 2))
        else:
            R = cls.TARGET_XY_RANGE if target_xy_range is None \
                else float(target_xy_range)
            lo, hi = (cls.TARGET_Z_RANGE if target_z_range is None
                      else tuple(float(v) for v in target_z_range))
            d2 = 2.0 * R * R / 3.0 + (hi - lo) ** 2 / 12.0 \
                + ((lo + hi) / 2.0 - z0) ** 2
        return a * d2 / (1.0 - float(gamma))

    @staticmethod
    def detect_gate(pfa: float, n_steps: int) -> float:
        """임무 전체 오탐률 P_FA 로부터 스텝당 탐지 문턱 c (단위: τ의 배수) 를 구한다.

        ■ 왜 스텝 단위로 고르면 안 되나
            통계에서 흔한 c=3 을 그냥 쓰면 스텝당 오탐이 1.35e-3 인데, 임무가
            600스텝이면 누적 오탐이 **55%** 다. 공격이 없어도 임무의 절반에서
            경보가 울리는 탐지기는 쓸 수 없다.

        ■ 유도
            스텝당 오탐 h0 가 임무 전체에서 한 번도 안 울릴 확률이 1−P_FA 여야 한다:
                (1 − h0)^N = 1 − P_FA   →   h0 = 1 − (1−P_FA)^(1/N)
            (근사적으로 h0 ≈ P_FA / N — 600번 검사하니 한 번당 600으로 나눈 것.)
            그 확률이 되는 정규분포 상측 분위점이 c 다:  c = Q⁻¹(h0).

        ■ 값 (N=600)
            P_FA   10%   →  h0 1.76e-4  →  c 3.57  →  cτ 0.375 m/s
            P_FA    1%   →  h0 1.68e-5  →  c 4.15  →  cτ 0.436 m/s
            P_FA  0.1%   →  h0 1.67e-6  →  c 4.65  →  cτ 0.488 m/s

        ★남는 임의성은 P_FA 하나이고, 결과가 그 선택에 둔감하다 —
          100배를 바꿔도 적대자의 최적 속도가 2배(0.075→0.159)만 변한다.
          상자([1,1,0.3] 세 숫자)와 결정적으로 다른 점이다.
        """
        if pfa <= 0.0:
            return float("inf")
        h0 = 1.0 - (1.0 - float(pfa)) ** (1.0 / max(int(n_steps), 1))
        # Q⁻¹(h0) — scipy 없이 쓰기 위해 이분법으로 구한다 (한 번만 계산되므로 충분).
        import math
        lo, hi = 0.0, 12.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            q = 0.5 * math.erfc(mid / math.sqrt(2.0))    # 상측 꼬리
            if q > h0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def set_detect_gate(self, c: float):
        """탐지 문턱 c 를 학습 중에 바꾼다 (어닐링용, 2026-09-01).

        ■ 왜 어닐링이 필요한가 — 고정 문턱으로는 게임이 시작되지 못한다
            적대자는 무작위 초기화 상태에서 ‖μ̇‖ ≈ 1.0 을 낸다. 목표 문턱
            cτ = 4.65 × 0.105 = 0.488 m/s 의 2배이므로 **첫 스텝에 100% 탐지**되고
            μ ≡ 0 이 된다. 그러면 크리틱이 μ 방향 데이터를 한 번도 못 보고,
            최대화자인 적대자가 그 외삽 영역으로 Q 를 밀어올려 발산한다.
            (실측 2026-09-01: 6/6 런이 크리틱 손실 5×10¹⁰, 에피길이 3 으로 붕괴.
             같은 시점 상자 유지·탐지 없음 조건은 1.3×10⁵ / 331 이었다.)

        ■ 스케줄
            c 를 크게(= 문턱을 높게) 시작해 목표값까지 낮춘다.
            c=12.5 면 문턱 1.31 m/s 로 적대자 행동 상한(1.0)보다 높아 사실상
            탐지가 없다 — 적대자가 먼저 공격을 배우고, 그 다음 은밀해지는 법을 배운다.
        """
        self._detect_c = float(c)

    def detect_hazard(self, mu_dot_norm: float) -> float:
        """이번 스텝에 스푸핑이 탐지될 확률  h(v) = Q(c − v/τ).

        추정치 = 참 속도 v + 잡음(σ=τ) 이므로, 그것이 문턱 cτ 를 넘을 확률이다.
            v = 0    → h = h0 (오탐률 그 자체)
            v = cτ   → h = 0.5
            v ≫ cτ   → h → 1
        """
        if self._detect_pfa <= 0.0:
            return 0.0
        import math
        z = self._detect_c - float(mu_dot_norm) / self._detect_tau
        return 0.5 * math.erfc(z / math.sqrt(2.0))

    def _rddpg_state(self) -> np.ndarray:
        """
        현재 드론의 13차원 RDDPG "진짜" 상태 벡터를 만든다. (Phase 1과 동일)

        _getDroneStateVector(0)의 20차원 레이아웃:
            [0:3]=위치, [3:7]=쿼터니언, [7:10]=rpy, [10:13]=선속도,
            [13:16]=각속도, [16:20]=직전 RPM
        """
        sv    = self._getDroneStateVector(0)   # 0번(유일한) 드론 상태
        ep    = self.target_pos - sv[0:3]      # 위치 오차 (3)
        ev    = self.target_vel - sv[10:13]    # 속도 오차 (3)
        q     = sv[3:7]                         # 자세 쿼터니언 (4)
        omega = sv[13:16]                       # 각속도 (3)
        base = np.concatenate([ep, ev, q, omega]).astype(np.float32)
        if not self._sensor_on:
            return base
        # 센서 모드: 진짜 상태 x 에도 같은 자리를 만들어 차원을 맞춘다.
        # x 는 크리틱·적대자 전용이므로 μ̂(드론의 추정치)를 그대로 넣는다 —
        # 적대자가 "드론이 무엇을 믿는지" 를 아는 것은 god-view 규약과 일관된다.
        return np.concatenate([base, self._mu_hat,
                               [self._spoof_vel]]).astype(np.float32)

    def _stacked_state(self) -> np.ndarray:
        """진짜 상태 큐를 이어 붙여 (52,) 크리틱용 스택 생성."""
        return np.concatenate(list(self._state_queue), axis=0)

    def _stacked_obs(self) -> np.ndarray:
        """관측 큐를 이어 붙여 (52,) 액터용 스택 생성."""
        return np.concatenate(list(self._obs_queue), axis=0)

    def _rddpg_cost(self) -> float:
        """
        스텝 비용:  c = c_user − η²‖μ‖²   (진짜 상태로 채점 — 절대 원칙)

        Phase 1의 비용에서 외란 항만 w(force) → μ(위치왜곡)로 바뀌었다.
        여기의 e^p는 μ가 섞이지 않은 진짜 위치 오차임에 주의
        (액터가 보는 õ의 e^p+μ와 절대 혼동 금지 — 수행계획서 Section 2).
        """
        sv  = self._getDroneStateVector(0)
        ep  = self.target_pos - sv[0:3]   # 진짜 위치 오차 (μ 없는 값)
        ev  = self.target_vel - sv[10:13] # 속도 오차
        rpy = sv[7:10]                    # roll, pitch, yaw

        # 각 항: 오차의 제곱 노름 * 가중치.  np.dot(x, x) == ‖x‖².
        cp  = self.ALPHA * float(np.dot(ep, ep))    # 위치 오차 비용
        cv  = self.BETA  * float(np.dot(ev, ev))    # 속도 오차 비용
        cro = self.EPS   * float(np.dot(rpy, rpy))  # 자세 오차 비용

        # 실패 조건: 목표에서 _fail_radius 이상 벗어나거나, 롤/피치가 90도 이상이면 추락.
        fail = (np.linalg.norm(ep) >= self._fail_radius
                or abs(rpy[0]) >= np.pi / 2
                or abs(rpy[1]) >= np.pi / 2)
        ctr = self._zeta if fail else 0.0   # 실패 시 큰 페널티 부과

        # ★요 각속도 벌점 (기본 0 = 기존 동작). wrap 된 yaw 각도가 못 보는 것을 본다.
        c_yaw = self._eps_yaw * float(sv[15] ** 2) if self._eps_yaw > 0.0 else 0.0
        c_user = cp + cv + cro + c_yaw + ctr

        # η²‖μ‖² 항 (음부호로 빠짐 → 적의 과도한 왜곡을 스스로 억제하게 함).
        mu2    = float(np.dot(self._mu, self._mu))
        c_dist = (self._eta ** 2) * mu2

        # η_d²‖μ̇‖² 항 (기본 OFF). 생성자 주석 참조 — 이 항이 내부 최적을 만든다.
        # ★_mu_prev 는 이 스텝의 적대자 행동을 적용하기 **전** 값으로 이미
        #   갱신돼 있다(step 앞부분). 따라서 아래는 실제 실행된 μ̇ 다.
        if self._eta_dot > 0.0:
            md = (self._mu - self._mu_prev) / self._ctrl_dt
            c_ddot = (self._eta_dot ** 2) * float(np.dot(md, md))
            c_dist = c_dist + c_ddot
        else:
            c_ddot = 0.0

        # 배리어 항 (기본 OFF). 비용에 그대로 **더한다** — 값이 ≤0이고 경계에서
        # −∞이므로 최대화자인 적대자가 경계를 피해 안쪽으로 들어온다.
        # R > 박스대각이 보장되어 있으므로 로그 인자는 항상 양수다(생성자에서 assert).
        if self._mu_barrier > 0.0:
            c_bar = self._mu_barrier * float(np.log1p(-mu2 / self._mu_bar_r2))
        else:
            c_bar = 0.0

        # 성분을 따로 보관 → 평가 시 "추종 비용(c_user)"만 순수하게 측정 가능.
        # ★c_bar는 c_user에 넣지 않는다★ — η와 같은 규약. 그래서 기존 평가 지표
        #   (evaluation_matrix의 ep_cost·track_cost 등)가 배리어와 무관하게 유지되고
        #   배리어 유무 실험을 같은 자로 비교할 수 있다.
        self._last_c_user  = c_user          # 추종 비용 + 추락 페널티
        self._last_c_track = cp + cv + cro + c_yaw   # ★ζ 제외한 순수 추종 비용
        # 진단용 분해 노출 (대입만 — 거동 영향 없음). β·ε 재조정 검토용.
        self._last_cp, self._last_cv, self._last_cro = cp, cv, cro
        self._last_c_dist  = c_dist          # 적대자 페널티 = η²‖μ‖² + η_d²‖μ̇‖²
        self._last_c_ddot  = c_ddot          # 그 중 μ̇ 몫 (진단용)
        self._last_c_bar   = c_bar           # 적대자 배리어 항 η_b·log(1−‖μ‖²/R²)
        self._last_fail    = bool(fail)

        return c_user - c_dist + c_bar

    # ------------------------------------------------------------------ #
    # BaseRLAviary 오버라이드 (부모의 훅 함수들을 재정의)
    # ------------------------------------------------------------------ #

    def _preprocessAction(self, action):
        """
        정규화된 행동([-1,1])을 실제 프로펠러 RPM으로 변환. (Phase 1과 동일)

        RDDPG 논문 정의에 맞춰, 각 모터 RPM을 [0, MAX_RPM] 전체 구간으로 매핑한다.
            action ∈ [-1, 1]  →  rpm = (action + 1)/2 * MAX_RPM ∈ [0, MAX_RPM]
        공중정지는 정책이 action ≈ 0.33을 출력할 때 얻어진다.
        (좁은 ±5% 범위로는 교란 대응 추력 여력이 없어 Phase 1에서 전 구간으로 개방.)
        """
        rpm = (action + 1.0) / 2.0 * self.MAX_RPM
        return np.clip(rpm, 0.0, self.MAX_RPM)  # 물리적 한계로 제한(안전망)

    # 주의: Phase 1과 달리 _physics()를 오버라이드하지 않는다.
    #       적의 공격이 관측(step 반환값 가공)에서 일어나므로,
    #       물리는 부모의 순수 프로펠러 추력 그대로다 (수행계획서 Section 2-1).

    def _observationSpace(self):
        """
        관측 공간 정의. super().__init__() 도중 호출된다.

        이 시점엔 아직 스택 차원을 못 잡으므로 단일프레임 13차원을 반환하고,
        __init__ 말미에서 self.observation_space를 52차원으로 덮어쓴다.
        """
        return spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.STATE_DIM,),
            dtype=np.float32,
        )

    def _computeObs(self):
        """
        부모 step()/reset() 내부에서 호출되는 관측 계산 훅.
        우리는 이 반환값을 쓰지 않고(외부에서 _stacked_state/_stacked_obs로
        직접 만듦), 형식상 단일프레임 진짜 상태를 돌려준다.
        """
        return self._rddpg_state()

    def _computeReward(self):
        """
        gym 관례상 보상(reward) 훅. 우리는 비용(cost) 기반이므로 reward = -cost.
        외부 학습 루프에선 step()이 반환하는 cost를 직접 쓰므로 여기 값은 미사용.
        """
        return -self._rddpg_cost()

    def _computeTerminated(self):
        """실패로 인한 종료 판정 (비용의 fail 조건과 동일 — 진짜 상태 기준)."""
        sv  = self._getDroneStateVector(0)
        ep  = self.target_pos - sv[0:3]
        rpy = sv[7:10]
        return bool(
            np.linalg.norm(ep) >= self._fail_radius   # 목표에서 너무 멀어짐
            or abs(rpy[0]) >= np.pi / 2      # 롤 90도 이상
            or abs(rpy[1]) >= np.pi / 2      # 피치 90도 이상
        )

    def _computeTruncated(self):
        """시간 초과로 인한 종료 판정 (실패는 아니고 에피소드 길이 도달)."""
        return bool(self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC)

    def _computeInfo(self):
        """디버깅/로깅용 부가 정보 딕셔너리."""
        sv = self._getDroneStateVector(0)
        return {
            "pos":       sv[0:3].tolist(),                     # 현재 진짜 위치
            "pos_error": (self.target_pos - sv[0:3]).tolist(), # 진짜 위치 오차
            "rpy":       sv[7:10].tolist(),                    # 자세
            "target":    self.target_pos.tolist(),             # 이번 에피소드 목표
            # 적대자가 행동을 고를 때의 μ (velocity 모드에서 적대자 입력·크리틱용).
            "mu_prev": self._mu_prev.tolist(),
            # 실제 적용된 μ̇ [m/s] — 박스에 걸리면 요청보다 작다. 버퍼에 저장할 값.
            "mu_dot": ((self._mu - self._mu_prev) / self._ctrl_dt).tolist(),
            "budget_frac": (1.0 if self._adv_budget <= 0.0 else
                            max(0.0, 1.0 - self._budget_used / self._adv_budget)),
            # 이번 스텝에 "실제 적용된"(제약 통과 후) 왜곡 벡터.
            # ★ 학습 루프는 버퍼에 네트워크 출력이 아닌 이 값을 저장해야 한다
            #   (크리틱은 환경에 실제로 가해진 행동으로 학습해야 하므로).
            "mu":        self._mu.tolist(),
            # 이번 에피소드에서 스푸핑이 이미 탐지됐는가 (탐지 OFF면 항상 False).
            "detected":  bool(self._detected),
        }


class RandomSpoofer:
    """
    "학습 때 한 번도 못 본" 무작위 위치 기만 생성기 — 강건성 평가 전용.

    Phase 1 평가에서 매 스텝 균등분포 무작위 외력을 쓰던 것의 Phase 2 대응물.
    단, μ는 rate 제약이 있으므로 매 스텝 독립 샘플은 물리적으로 불가능하다.
    대신 "박스 안 무작위 목표점을 향해 pull_rate로 기어가고, 도달하면(또는
    낮은 확률로 수시로) 목표를 다시 뽑는" 무작위 걷기(random walk)를 쓴다.
    → 물리 제약을 지키면서도 학습된 적대자와 무관한 임의 기만 궤적이 나온다.

    사용법:
        spoofer = RandomSpoofer(rng=np.random.RandomState(seed))
        spoofer.reset()
        while ...:
            mu = spoofer.step()      # 이번 스텝 왜곡 벡터 (제약 내)
            env.step(u, mu)
    """

    def __init__(self, mu_max_xy: float = JammingDroneEnv.MU_MAX_XY,
                 mu_max_z: float  = JammingDroneEnv.MU_MAX_Z,
                 pull_rate: float = JammingDroneEnv.PULL_RATE,
                 ctrl_freq: int   = 30,
                 switch_prob: float = 0.02,   # 매 스텝 목표를 새로 뽑을 확률 (약 1.7초에 1번)
                 rng: np.random.RandomState = None):
        # 축별 크기 한계 벡터 (환경과 동일한 규약: [xy, xy, z]).
        self._mu_max_vec = np.array([mu_max_xy, mu_max_xy, mu_max_z],
                                    dtype=np.float32)
        self._max_step   = pull_rate / ctrl_freq   # 한 스텝 최대 이동 거리 [m]
        self._switch_prob = switch_prob
        self._rng = np.random.RandomState() if rng is None else rng
        self.reset()

    def reset(self):
        """에피소드 시작: μ는 0에서 출발 (환경의 reset 규약과 일치)."""
        self._mu = np.zeros(3, dtype=np.float32)
        self._resample_target()

    def _resample_target(self):
        """박스 안에서 새 목표 왜곡 지점을 균등분포로 샘플."""
        self._target = self._rng.uniform(
            -self._mu_max_vec, self._mu_max_vec).astype(np.float32)

    def step(self) -> np.ndarray:
        """
        이번 스텝의 왜곡 벡터를 반환한다.

        목표까지 남은 변위를 한 스텝 허용치(max_step)로 잘라 이동.
        목표에 도달했거나 switch_prob에 걸리면 목표를 새로 뽑는다.
        (반환값은 이미 제약을 만족하지만, 환경이 한 번 더 제약을 걸어 이중 안전.)
        """
        delta = self._target - self._mu          # 목표까지 남은 변위
        norm  = float(np.linalg.norm(delta))
        if norm <= self._max_step:
            # 이번 스텝에 목표 도달 → 도달 후 다음 목표를 새로 뽑음.
            self._mu = self._target.copy()
            self._resample_target()
        else:
            # 방향 유지, 한 스텝 허용치만큼만 전진.
            self._mu = (self._mu + delta * (self._max_step / norm)).astype(np.float32)
            # 낮은 확률로 목표 변경 → 예측 불가능성 부여.
            if self._rng.rand() < self._switch_prob:
                self._resample_target()
        return self._mu.copy()


class SlowDriftSpoofer:
    """
    "느린 드리프트" 기만 생성기 — state-only critic의 aliasing이 가장 커지는 공격.

    RandomSpoofer(무작위 걷기)는 목표가 자주 바뀌어 기만이 누적되지 않는다.
    반면 이 spoofer는 에피소드 시작에 무작위 방향 하나를 잡고, 수신기 추적 루프
    한계(pull_rate)보다 훨씬 느린 속도(drift_rate)로 박스 경계까지 "기어간다".
    → 진짜 상태 x와 관측 õ의 괴리가 단조 누적되는데, 이 누적량은 x 스택
    어디에도 없다 (rddpg_asym.py의 크리틱 입력 이론 참조). 따라서
      (a) 대칭 / (b) state-only 비대칭 / (c) unbiased 비대칭
    의 이론적 차이가 실험적으로 가장 크게 갈릴 것으로 예상되는 조건이며,
    실측 covert 스푸핑("0.1 m per 0.1 s" 이하로 몰래 끌기)과도 부합한다.

    ■ 이 spoofer가 곧 "방향성 기만(directional spoofing)"이다
        실제 전자전에서 쓰이는 지오펜싱 트랩(meaconing) — 드론의 가짜 위치를
        비행금지구역 좌표로 서서히 끌어 강제 착륙을 유발하는 전술 — 의 *기제*가
        바로 이것이다. 즉 "한 방향으로 은밀히 누적 견인"이 트랩의 작동 원리이며,
        별도의 TrapSpoofer를 두지 않는다.

        ★ 별도 클래스를 두지 않는 이유: 우리 비용 함수는 방향에 무관하다
          (c = α‖e^p‖² + …, 실패 조건도 ‖e^p‖ ≥ 5 — 목표로부터의 거리만 본다).
          따라서 드론을 목표에서 d만큼 떨어진 "특정 지점"으로 끌든 "아무 방향"으로
          밀든 비용이 완전히 동일하다. "특정 위치"라는 정보가 비용에 반영될 통로가
          없으므로, 트랩용 spoofer를 따로 만들어도 이 spoofer와 같은 실험이 된다.

        ⇒ 모델링되는 것: 방향성 기만의 *기제* (선택한 방향으로 항로에서 밀어내기)
           모델링되지 않는 것: 트랩의 *결과* (특정 위치에서의 노획).
           후자를 다루려면 비용에 공간 구조가 필요하다 — 지오펜스 영역 + 노획
           종료조건, 또는 위치에 따라 변하는 비용, 또는 강제착륙 펌웨어 반응 모델.
           추락과 구별되는 새 실패 유형이 생기므로 평가 지표 체계도 재설계해야
           한다. 향후 과제.

    인터페이스는 RandomSpoofer와 동일 (reset/step).
    """

    def __init__(self, mu_max_xy: float = JammingDroneEnv.MU_MAX_XY,
                 mu_max_z: float   = JammingDroneEnv.MU_MAX_Z,
                 drift_rate: float = 0.1,    # 드리프트 속도 [m/s] — pull_rate(1.0)의 1/10
                 ctrl_freq: int    = 30,
                 direction=None,             # 방향 고정 (None이면 매 에피소드 무작위)
                 rng: np.random.RandomState = None):
        # 축별 크기 한계 벡터 (환경과 동일한 규약: [xy, xy, z]).
        self._mu_max_vec = np.array([mu_max_xy, mu_max_xy, mu_max_z],
                                    dtype=np.float32)
        self._step_len = drift_rate / ctrl_freq   # 한 스텝 이동 거리 [m]
        self._rng = np.random.RandomState() if rng is None else rng
        # ★방향 고정 옵션 (2026-09-01). None이면 기존대로 매 에피소드 무작위.
        #   (방향 × 속도) 2D 격자 평가에서 방향을 축으로 쓰기 위해 추가했다 —
        #   무작위로 두면 8방향을 평균해버려 최악을 과소평가한다
        #   (CornerSpoofer 주석의 "4배 과소평가" 와 같은 문제).
        self._fixed_dir = None
        if direction is not None:
            d = np.asarray(direction, dtype=np.float32)
            self._fixed_dir = d / (np.linalg.norm(d) + 1e-12)
        self.reset()

    def reset(self):
        """에피소드 시작: μ는 0에서 출발, 이번 에피소드의 드리프트 방향을 샘플."""
        self._mu = np.zeros(3, dtype=np.float32)
        if self._fixed_dir is not None:
            self._dir = self._fixed_dir.copy()
        else:
            # 3차원 표준정규를 정규화 → 구면 위 균등 방향.
            d = self._rng.normal(size=3)
            self._dir = (d / (np.linalg.norm(d) + 1e-12)).astype(np.float32)

    def step(self) -> np.ndarray:
        """한 스텝 전진. 박스 경계에 닿은 축은 그 값에서 포화(더 못 감)."""
        self._mu = np.clip(self._mu + self._dir * self._step_len,
                           -self._mu_max_vec, self._mu_max_vec).astype(np.float32)
        return self._mu.copy()


class CornerSpoofer:
    """
    "박스 모서리 주차" 기만 생성기 — 방향 비대칭을 드러내는 가장 단순한 공격.

    ■ 왜 만들었는가 (2026-08-13)
        20초 조건에서 학습된 BR이 drift보다 훨씬 큰 손상을 냈다(피해자
        RDDPG_true 기준 추종cost 37.77 vs 22.06). 원인을 분해해 보니
        속도도, 진동도 아니었다:
          · "모서리 직행 + 벽에서 진동" 재현  → 23.6~24.3  (진동은 오히려 해로움)
          · "모서리에 정적으로 주차"만        → 최대 40.23  (BR을 넘어섬)
        BR의 우위는 전부 **어느 모서리를 고르느냐**에서 나왔다.

    ■ 정책은 등방적이지 않다 (실측, 60에피소드)
        모서리        RDDPG_true   plainTD3
        (+1,−1,+1)      40.23       12.41
        (−1,+1,+1)       9.94       28.71
        최강/최약 비      4.0x        2.4x
        두 정책의 취약 방향이 정반대다. 비용 함수 c = α‖e^p‖² + … 는 방향에
        무관하지만 **학습된 정책은 그렇지 않다** — SlowDriftSpoofer 주석의
        "방향 무관하므로 방향성 공격은 같은 실험" 논리는 비용에 대해서는 맞고
        정책에 대해서는 틀렸다.

    ■ 왜 이런 구멍이 생기나 — 적대자 과적합
        v20_true의 학습 중 적대자는 30에피소드 중 29번 (−1,−1,+1) 한 모서리만
        갔다. 정책은 그 방향에 단련되고(20.57, 8개 중 강한 쪽) 한 번도 공격받지
        않은 (+1,−1) 방향은 무방비로 남았다(40.23). BR은 그 구멍을 찾아낸 것뿐이다.

    ■ 쓰는 법
        8개 모서리를 전수 조사해 **최악을 보고**한다(evaluation_matrix의
        worst_corner). drift처럼 방향을 무작위화하면 8개를 평균해버려 최악을
        4배까지 과소평가한다. 학습 없이 BR과 같거나 더 나쁜 결과를 얻으므로
        BR(600K 스텝·45분)의 값싼 대체재이기도 하다.

    ■ 램프업
        μ=0에서 시작해 매 스텝 모서리를 요청하면 환경의 pull-off rate가 깎아
        약 1.45초(=박스 대각 1.446 m ÷ 1.0 m/s)에 걸쳐 직선으로 올라간다.
        BR 실측 도달 시각 1.77±0.69초와 부합한다.

    인터페이스는 RandomSpoofer/SlowDriftSpoofer와 동일 (reset/step).
    """

    # 8개 모서리의 부호 조합 — worst_corner 스윕이 이 순서로 돈다.
    SIGNS = [(sx, sy, sz) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]

    def __init__(self, sign=None,
                 mu_max_xy: float = JammingDroneEnv.MU_MAX_XY,
                 mu_max_z: float  = JammingDroneEnv.MU_MAX_Z,
                 rng: np.random.RandomState = None):
        """sign=None이면 에피소드마다 무작위 모서리 (방향을 모르는 공격자)."""
        self._mu_max_vec = np.array([mu_max_xy, mu_max_xy, mu_max_z],
                                    dtype=np.float32)
        self._fixed = None if sign is None else np.asarray(sign, dtype=np.float32)
        self._rng   = np.random.RandomState() if rng is None else rng
        self.reset()

    def reset(self):
        s = (self._fixed if self._fixed is not None
             else self._rng.choice([-1.0, 1.0], size=3).astype(np.float32))
        self._target = (s * self._mu_max_vec).astype(np.float32)

    def step(self) -> np.ndarray:
        """항상 모서리를 요청한다 — 실제 이동은 환경의 rate clip이 결정한다."""
        return self._target.copy()


class IntermittentSpoofer:
    """간헐 스푸핑 — 켰다 껐다 하는 공격. Phase 5 의 새 worst-case 후보.

    ■ 왜 이 공격인가
        학습 중 적대자는 **한 번도 꺼진 적이 없다.** 연속 공격만 본 정책이
        켜짐/꺼짐 전환을 처리할 수 있는지는 완전히 미검증이다. 그리고 실제
        스푸퍼는 탐지 회피를 위해 간헐적으로 작동한다.

        기존 worst_corner 는 새 위협 모델에서 의미를 잃었다 — 모서리로 최대
        속도로 미는 공격은 실측상 **0.03초에 탐지된다**(P_FA=0.1% 기준).
        그 자리를 대신할 후보다.

    ■ 꺼지면 μ 가 0 으로 '돌아간다'
        스푸퍼가 송신을 멈추면 수신기가 진짜 신호를 재획득하므로 μ 는 0 으로
        수렴한다. **μ 를 그냥 얼려두면 그건 간헐 공격이 아니라 느린 공격이다.**

        되돌아가는 속도도 rate 제한을 받는다(기본은 같은 rate). 이것이 중요한데:
        갑자기 0 으로 점프시키면 Δμ 가 ‖μ‖ 만큼 튀어 innovation 게이트에 즉시
        걸린다. 즉 **영리한 간헐 공격자는 켤 때도 끌 때도 부드럽게 해야 한다.**
        release_rate 를 크게 주면 그 '허술한' 판을 시험할 수 있다.

    ■ 탐지와의 관계 — 간헐이 공짜가 아니다
        innovation 은 μ 가 아니라 μ̇ 를 본다. 되돌아가는 구간에서도 ‖μ̇‖ = rate
        이므로 탐지 위험은 켤 때와 같다. 즉 간헐 공격은 **같은 위험을 감수하면서
        μ 가 큰 시간은 짧다** — 공격자에게 불리한 거래다.
        그런데도 아프다면, 그것은 '시간 구조' 자체가 만드는 취약점이다.

    인터페이스는 다른 스푸퍼와 동일 (reset/step, 절대 위치 μ 를 반환).
    """

    def __init__(self,
                 direction=None,             # 밀 방향. None이면 매 에피소드 무작위
                 rate: float = 0.15,         # 켜졌을 때 μ̇ 크기 [m/s]
                 period: float = 3.0,        # 한 주기 [초]
                 duty: float = 0.5,          # 그중 켜져 있는 비율
                 release_rate: float = None, # 꺼졌을 때 0으로 돌아가는 속도.
                                             # None이면 rate 와 동일(부드러운 해제)
                 mu_max_xy: float = JammingDroneEnv.MU_MAX_XY,
                 mu_max_z: float  = JammingDroneEnv.MU_MAX_Z,
                 ctrl_freq: int   = 30,
                 rng: np.random.RandomState = None):
        self._mu_max_vec = np.array([mu_max_xy, mu_max_xy, mu_max_z],
                                    dtype=np.float32)
        self._on_len  = float(rate) / ctrl_freq
        self._off_len = float(rate if release_rate is None
                              else release_rate) / ctrl_freq
        self._n_period = max(int(round(period * ctrl_freq)), 1)
        self._n_on     = max(int(round(self._n_period * duty)), 1)
        self._rng = np.random.RandomState() if rng is None else rng
        self._fixed_dir = None
        if direction is not None:
            d = np.asarray(direction, dtype=np.float32)
            self._fixed_dir = d / (np.linalg.norm(d) + 1e-12)
        self.reset()

    def reset(self):
        """에피소드 시작: μ=0, 방향 결정, 위상 0 (켜진 상태로 시작)."""
        self._mu = np.zeros(3, dtype=np.float32)
        self._k = 0
        if self._fixed_dir is not None:
            self._dir = self._fixed_dir.copy()
        else:
            d = self._rng.normal(size=3)
            self._dir = (d / (np.linalg.norm(d) + 1e-12)).astype(np.float32)

    def is_on(self) -> bool:
        """현재 스텝에 스푸퍼가 송신 중인가."""
        return (self._k % self._n_period) < self._n_on

    def step(self) -> np.ndarray:
        """한 스텝 전진. 켜졌으면 방향으로, 꺼졌으면 0 쪽으로."""
        if self.is_on():
            nxt = self._mu + self._dir * self._on_len
        else:
            n = float(np.linalg.norm(self._mu))
            if n <= self._off_len:
                nxt = np.zeros(3, dtype=np.float32)   # 0을 지나치지 않도록
            else:
                nxt = self._mu * (1.0 - self._off_len / n)
        self._mu = np.clip(nxt, -self._mu_max_vec,
                           self._mu_max_vec).astype(np.float32)
        self._k += 1
        return self._mu.copy()
