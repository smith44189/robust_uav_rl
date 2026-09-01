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
        pull_rate: float = None,  # 왜곡 변화 속도 한계. None이면 PULL_RATE
        eta: float       = None,  # H∞ 왜곡항 계수. None이면 ETA(=10, 논문값).
                                  # μ 스케일에선 과대하므로 학습 시 2.0 권장 (위 주석 참조)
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
        self._pull_rate = self.PULL_RATE if pull_rate is None else float(pull_rate)
        self._eta       = self.ETA       if eta       is None else float(eta)
        self._zeta      = self.ZETA      if zeta      is None else float(zeta)
        # 축별 크기 한계 벡터 [xy, xy, z] — np.clip이 배열 경계를 지원하므로 벡터로 보관.
        self._mu_max_vec = np.array(
            [self._mu_max_xy, self._mu_max_xy, self._mu_max_z], dtype=np.float32)

        # --- 적대자 배리어 (기본 OFF) ---
        self._mu_barrier = float(mu_barrier)
        box_diag = float(np.linalg.norm(self._mu_max_vec))
        # R² 를 미리 계산해 보관 (매 스텝 제곱근을 피한다).
        self._mu_bar_r2 = (float(mu_barrier_radius) * box_diag) ** 2
        if self._mu_barrier > 0.0:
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
        self._detected = False       # 탐지 상태도 에피소드마다 초기화

        # 초기 상태 13차원을 구해, 두 큐를 같은 상태 4개로 가득 채운다.
        # (시작 시점엔 과거 프레임이 없으므로 현재 상태를 복제해 채우는 관례.)
        s0 = self._rddpg_state()
        for _ in range(self._n_frames):
            self._state_queue.append(s0.copy())  # copy로 참조 공유 방지
            self._obs_queue.append(s0.copy())    # 아직 기만 전이므로 õ = x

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
        elif self.adv_action_mode == "velocity":
            self._mu = self._integrate_mu(np.asarray(adv_action, dtype=np.float32))
        else:
            self._mu = self._constrain_mu(np.asarray(adv_action, dtype=np.float32))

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
        o = s.copy()
        o[0:3] += self._mu               # 관측 õ_{t+1}: 위치오차 3칸에만 μ_t 가산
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
        mu = np.clip(mu_raw, -self._mu_max_vec, self._mu_max_vec)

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
        mu = np.clip(self._mu + md * self._ctrl_dt,
                     -self._mu_max_vec, self._mu_max_vec)
        return mu.astype(np.float32)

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
        return np.concatenate([ep, ev, q, omega]).astype(np.float32)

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

        c_user = cp + cv + cro + ctr

        # η²‖μ‖² 항 (음부호로 빠짐 → 적의 과도한 왜곡을 스스로 억제하게 함).
        mu2    = float(np.dot(self._mu, self._mu))
        c_dist = (self._eta ** 2) * mu2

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
        self._last_c_track = cp + cv + cro   # ★ζ 제외한 순수 추종 비용
        self._last_c_dist  = c_dist          # 적대자 페널티 항 η²‖μ‖²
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
