"""
Phase 1 적대적(Adversarial) 드론 환경 — RDDPG 학습용.

■ 개요
    단일 드론(Crazyflie 2.0)이 목표 위치를 추종(hover/tracking)하는 동안,
    적대자가 기체에 외력(바람/교란)을 가해 추종을 방해하는 2인 제로섬 게임.
        - 사용자(user)  : 비용(cost)을 "최소화"하려 함  → 잘 추종하려 함
        - 적대자(adversary): 비용(cost)을 "최대화"하려 함 → 방해하려 함

■ 상태(State) — 한 시점당 13차원, 이를 num_frames(=4)개 쌓아 관측(obs)을 만든다.
        [ e^p(3), e^v(3), q(4), omega(3) ]
        e^p   : 위치 오차 (목표위치 - 현재위치),         3차원
        e^v   : 속도 오차 (목표속도 - 현재속도),         3차원
        q     : 기체 자세 쿼터니언(quaternion),          4차원
        omega : 각속도(angular velocity),               3차원
    → DQN식 프레임 스태킹으로 과거 4스텝을 이어 붙여 총 13*4 = 52차원 관측.
      (명시적 순환신경망 없이 시간적 동역학 정보를 담기 위함.)

■ 행동(Action)
        u ∈ R^4 : 사용자 행동. [-1, 1]로 정규화된 4개 프로펠러 명령.
        w ∈ R^3 : 적대자 행동. 기체 좌표계(body frame) 외력, [-adv_max, adv_max]로 제한.

■ 비용(Cost) — RDDPG 논문 Section 4.1 + 5.3
        c = c_user - η²·‖w‖²
        c_user = α‖e^p‖² + β‖e^v‖² + ε‖ρ‖² + ζ·I[실패]
    여기서 "-η²‖w‖²"의 음(-)부호가 핵심이다. H∞ 제어의 TZDG(2인 제로섬 동적게임)
    공식화를 따르며, 적대자가 지나치게 큰 외력을 쓰면 스스로 손해(비용 감소)를
    보도록 만들어 → 무한히 큰 교란으로 발산하는 것을 막고 "현실적 최악의 경우"로
    정규화(regularize)한다.
"""

import numpy as np
from collections import deque  # 프레임 스태킹용 고정 길이 큐

import pybullet as p           # 물리엔진: 외력 주입(applyExternalForce)에 직접 사용
from gymnasium import spaces   # 관측/행동 공간 정의(Box)

# gym-pybullet-drones의 강화학습용 기반 클래스. 물리 시뮬레이션·드론 모델을 제공.
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import (
    DroneModel, Physics, ActionType, ObservationType,
)


class AdversarialDroneEnv(BaseRLAviary):
    """
    단일 드론 2인 제로섬 게임 환경.

    BaseRLAviary로부터 PyBullet 물리 시뮬레이션을 상속받고,
    관측(observation)·비용(reward)·step 로직만 RDDPG 논문에 맞게 재정의한다.
    """

    # ------------------------------------------------------------------ #
    # 클래스 상수 (RDDPG 논문 Appendix A.2 + A.3의 값들)
    # ------------------------------------------------------------------ #
    STATE_DIM  = 13   # 한 시점의 RDDPG 상태 차원
    NUM_FRAMES = 4    # 쌓을 프레임 수 (DQN식 프레임 스태킹)

    ALPHA = 10.0    # 위치 오차 가중치 (가장 중요 → 큰 값)
    BETA  =  1.0    # 속도 오차 가중치
    EPS   =  1.0    # 자세(roll/pitch/yaw) 오차 가중치
    ZETA  = 1000.0  # 추종 실패 시 부과하는 큰 페널티
    ETA   = 10.0    # H∞ 외력항 계수 η (비용에서 η²‖w‖²로 빠짐)

    ADV_MAX_TRAIN = 0.1   # 학습 시 적대자 외력 크기 제한 [N]
    ADV_MAX_EVAL  = 0.2   # 평가 시 적대자 외력 크기 제한 [N] (더 센 교란으로 강건성 검증)

    # ------------------------------------------------------------------ #

    def __init__(
        self,
        target_pos=None,        # 목표 위치 [x, y, z]. 기본값 [0, 0, 1] (지면 1m 상공)
        target_vel=None,        # 목표 속도. 기본값 [0, 0, 0] (제자리 hover)
        drone_model: DroneModel = DroneModel.CF2X,  # Crazyflie 2.0 X형 프레임
        initial_xyzs=None,      # 초기 위치 (None이면 부모 클래스 기본값)
        initial_rpys=None,      # 초기 자세 roll/pitch/yaw (None이면 부모 기본값)
        physics: Physics = Physics.PYB,  # 순수 PyBullet 물리
        pyb_freq: int = 240,    # 물리 시뮬레이션 주파수 [Hz]
        ctrl_freq: int = 30,    # 제어(=step) 주파수 [Hz]. 1 step당 240/30=8 서브스텝.
        gui: bool = False,      # PyBullet GUI 창 표시 여부 (디버깅용, 느림)
        record: bool = False,   # 시뮬레이션 녹화 여부
        episode_len_sec: float = 8.0,  # 에피소드 최대 길이 [초]
        adv_max: float = None,  # 적대자 외력 제한. None이면 ADV_MAX_TRAIN 사용
        num_frames: int = None, # 스택 프레임 수. None이면 NUM_FRAMES 사용
    ):
        # --- 목표 상태 저장 (float32로 통일) ---
        self.target_pos = np.array(
            [0.0, 0.0, 1.0] if target_pos is None else target_pos,
            dtype=np.float32,
        )
        self.target_vel = (np.zeros(3, dtype=np.float32) if target_vel is None
                           else np.array(target_vel, dtype=np.float32))

        # --- 적대자/프레임 관련 내부 상태 ---
        self._adv_max   = self.ADV_MAX_TRAIN if adv_max is None else float(adv_max)
        self._n_frames  = self.NUM_FRAMES    if num_frames is None else int(num_frames)
        # 현재 스텝에서 적용할 적대자 외력. step()에서 갱신되고 _physics()에서 사용.
        self._adv_action = np.zeros(3, dtype=np.float32)
        # 마지막 스텝 비용 성분 (강건성 평가에서 추종 비용만 따로 읽기 위함).
        self._last_c_user = 0.0
        self._last_c_dist = 0.0
        self._last_fail   = False
        # 최근 프레임을 담는 큐. maxlen을 넘으면 가장 오래된 프레임이 자동 제거됨.
        self._state_queue: deque = deque(maxlen=self._n_frames)

        # --- 부모(BaseRLAviary) 초기화 ---
        # 주의: super().__init__() 내부에서 _observationSpace()가 호출되므로,
        #       그 시점엔 아래 self.observation_space 재정의가 아직 안 되어 있다.
        #       (그래서 _observationSpace()는 단일프레임 13차원을 반환하도록 해 둠)
        super().__init__(
            drone_model=drone_model,
            num_drones=1,                 # Phase 1은 단일 드론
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

        # --- 관측 공간을 스택 차원(STATE_DIM * n_frames)으로 최종 재정의 ---
        # 부모 초기화가 끝난 뒤 덮어써야 52차원으로 올바르게 잡힌다.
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
        환경을 초기화하고 스택된 관측을 반환한다.

        반환: (obs(52,), info)
        """
        # 부모 reset은 (obs, info)를 주지만, obs는 우리가 안 쓰므로 버린다(_ 처리).
        _, info = super().reset(seed=seed, options=options)

        # 초기 상태 13차원을 구해, 큐를 같은 상태 4개로 가득 채운다.
        # (시작 시점엔 과거 프레임이 없으므로 현재 상태를 복제해 채우는 관례.)
        s0 = self._rddpg_state()
        for _ in range(self._n_frames):
            self._state_queue.append(s0.copy())  # copy로 참조 공유 방지

        return self._stacked_obs(), info

    def step(self, user_action: np.ndarray, adv_action: np.ndarray):
        """
        제어 1스텝 진행. (표준 gym과 달리 사용자·적대자 두 행동을 모두 받음)

        Parameters
        ----------
        user_action : (4,) [-1, 1]로 정규화된 프로펠러 명령
        adv_action  : (3,) 기체 좌표계 외력. 내부에서 ±adv_max로 클리핑됨.

        Returns
        -------
        obs        : (52,) 스택 관측
        cost       : float  RDDPG 비용 (낮을수록 사용자에게 유리)
        terminated : bool   실패로 인한 종료 여부
        truncated  : bool   시간 초과로 인한 종료 여부
        info       : dict
        """
        # 적대자 외력을 허용 범위로 클리핑해 저장. _physics()가 이 값을 매 서브스텝 사용.
        self._adv_action = np.clip(
            adv_action, -self._adv_max, self._adv_max,
        ).astype(np.float32)

        # 부모 step은 (NUM_DRONES, 4) 형태의 행동을 기대하므로 형태를 맞춘다.
        gym_action = user_action.reshape(1, 4)

        # 부모 step 실행 → 내부에서 _preprocessAction, _physics가 서브스텝만큼 돈다.
        # 반환되는 obs/reward는 우리가 직접 다시 계산하므로 버린다.
        _, _, term, trunc, info = super().step(gym_action)

        # 진행 후의 새 상태 13차원을 큐에 넣고(가장 오래된 건 자동 제거),
        s = self._rddpg_state()
        self._state_queue.append(s.copy())

        # 이번 스텝의 비용을 계산.
        cost = self._rddpg_cost()

        return self._stacked_obs(), cost, bool(term), bool(trunc), info

    # ------------------------------------------------------------------ #
    # 내부 헬퍼
    # ------------------------------------------------------------------ #

    def _rddpg_state(self) -> np.ndarray:
        """
        현재 드론의 13차원 RDDPG 상태 벡터를 만든다.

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

    def _stacked_obs(self) -> np.ndarray:
        """큐 안의 프레임들을 하나로 이어 붙여 (STATE_DIM*n_frames,) 관측 생성."""
        return np.concatenate(list(self._state_queue), axis=0)

    def _rddpg_cost(self) -> float:
        """
        스텝 비용:  c = c_user - η²‖w‖²
        (H∞ / TZDG 공식화, RDDPG 논문 Eq.5 및 Section 5.3)
        """
        sv  = self._getDroneStateVector(0)
        ep  = self.target_pos - sv[0:3]   # 위치 오차
        ev  = self.target_vel - sv[10:13] # 속도 오차
        rpy = sv[7:10]                    # roll, pitch, yaw

        # 각 항: 오차의 제곱 노름 * 가중치.  np.dot(x, x) == ‖x‖².
        cp  = self.ALPHA * float(np.dot(ep, ep))    # 위치 오차 비용
        cv  = self.BETA  * float(np.dot(ev, ev))    # 속도 오차 비용
        cro = self.EPS   * float(np.dot(rpy, rpy))  # 자세 오차 비용

        # 실패 조건: 목표에서 5m 이상 벗어나거나, 롤/피치가 90도 이상 기울면 추락 간주.
        fail = (np.linalg.norm(ep) >= 5.0
                or abs(rpy[0]) >= np.pi / 2
                or abs(rpy[1]) >= np.pi / 2)
        ctr = self.ZETA if fail else 0.0   # 실패 시 큰 페널티 부과

        c_user = cp + cv + cro + ctr

        # η²‖w‖²  항 (음부호로 빠짐 → 적대자의 과도한 외력을 스스로 억제하게 함).
        c_dist = (self.ETA ** 2) * float(np.dot(self._adv_action, self._adv_action))

        # 성분을 따로 보관 → 강건성 평가 시 "추종 비용(c_user)"만 순수하게 측정 가능.
        # (학습에는 아래 반환값 c_user - c_dist 를 그대로 쓴다.)
        self._last_c_user = c_user   # 추종 비용 (외란 감쇠 성능의 진짜 지표)
        self._last_c_dist = c_dist   # 적대자 페널티 항 η²‖w‖²
        self._last_fail   = bool(fail)

        return c_user - c_dist

    # ------------------------------------------------------------------ #
    # BaseRLAviary 오버라이드 (부모의 훅 함수들을 재정의)
    # ------------------------------------------------------------------ #

    def _preprocessAction(self, action):
        """
        정규화된 행동([-1,1])을 실제 프로펠러 RPM으로 변환.

        RDDPG 논문 정의에 맞춰, 각 모터 RPM을 [0, MAX_RPM] 전체 구간으로 매핑한다.
        (논문: u_k는 4개 모터 속도이며 0 ~ 21713.714 사이 연속값.)
            action ∈ [-1, 1]  →  rpm = (action + 1)/2 * MAX_RPM ∈ [0, MAX_RPM]
        따라서 무행동(action=0)은 MAX_RPM/2 ≈ HOVER_RPM보다 낮고, 공중정지는
        정책이 action ≈ 0.33을 출력할 때 얻어진다(2*HOVER_RPM/MAX_RPM - 1).

        이전에는 HOVER_RPM ± 5%로 좁혀 두었으나, 이 경우 최대 추력 여력이
        무게의 약 ±10%뿐이라 0.1~0.2N 교란(무게의 38~76%)을 물리적으로 상쇄할 수
        없어 학습이 수렴하지 못했다. 전체 범위를 열어 주면 최대 추력이 무게의
        약 2.25배까지 가능해져 교란 대응 여력이 확보된다.
        """
        rpm = (action + 1.0) / 2.0 * self.MAX_RPM
        return np.clip(rpm, 0.0, self.MAX_RPM)  # 물리적 한계로 제한(안전망)

    def _physics(self, rpm, nth_drone):
        """
        프로펠러 힘을 적용한 뒤(부모 로직), 적대자 외력을 추가로 가한다.

        중요: applyExternalForce로 가한 힘은 PyBullet에서 "매 시뮬레이션 스텝마다
        초기화"된다. _physics()는 제어 1스텝당 서브스텝 수(240/30=8)만큼 호출되므로,
        여기서 매번 힘을 다시 걸어 주어야 제어 주기 내내 힘이 유지된다.
        """
        super()._physics(rpm, nth_drone)  # 원래의 프로펠러 추력 적용
        p.applyExternalForce(
            self.DRONE_IDS[nth_drone],    # 대상 드론의 PyBullet body id
            -1,                            # linkIndex=-1 → 기체 본체(base link)
            forceObj=self._adv_action.tolist(),  # 가할 힘 벡터 [Fx, Fy, Fz]
            posObj=[0, 0, 0],              # 힘 작용점 (본체 원점=무게중심 부근)
            flags=p.LINK_FRAME,            # 힘을 기체 좌표계 기준으로 해석
            physicsClientId=self.CLIENT,
        )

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
        우리는 이 반환값을 쓰지 않고(외부에서 _stacked_obs로 직접 만듦),
        형식상 단일프레임 상태를 돌려준다.
        """
        return self._rddpg_state()

    def _computeReward(self):
        """
        gym 관례상 보상(reward) 훅. 우리는 비용(cost) 기반이므로 reward = -cost.
        외부 학습 루프에선 step()이 반환하는 cost를 직접 쓰므로 여기 값은 미사용.
        """
        return -self._rddpg_cost()

    def _computeTerminated(self):
        """실패로 인한 종료 판정 (비용의 fail 조건과 동일)."""
        sv  = self._getDroneStateVector(0)
        ep  = self.target_pos - sv[0:3]
        rpy = sv[7:10]
        return bool(
            np.linalg.norm(ep) >= 5.0        # 목표에서 너무 멀어짐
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
            "pos":       sv[0:3].tolist(),                    # 현재 위치
            "pos_error": (self.target_pos - sv[0:3]).tolist(),# 위치 오차
            "rpy":       sv[7:10].tolist(),                   # 자세
            "adv":       self._adv_action.tolist(),           # 이번 스텝 적대자 외력
        }
