"""
비대칭(Asymmetric) RDDPG — Phase 2: privileged POMDP용 RDDPG 확장.

■ 왜 비대칭인가 (Phase2 수행계획서 Section 0·1)
    Phase 2에서 사용자는 기만당한 관측 õ만 본다 → 문제가 POMDP가 된다.
    그런데 DPG(결정론적 정책 그래디언트) 이론은 MDP를 전제하므로 그대로 쓰면
    이론적 근거가 흔들린다. 해법:
        - 액터는 õ로 행동한다  (배포 시 드론이 실제로 보는 것 — deployable)
        - 크리틱은 훈련 특권 정보(진짜 상태 x)를 함께 본다 (배포 시 버려지므로 OK)

■ 크리틱 입력의 정밀한 이론 (★2026-07-13 교정 — 논문 클레임과 직결★)
    이 파일의 이전 버전은 "크리틱이 진짜 마르코프 상태 x 위에서 동작하므로
    이론 토대가 MDP로 유지된다"고 서술했으나 이는 부정확하다. 액터가 õ 윈도우로
    행동하는 순간, 폐루프(closed-loop)의 마르코프 상태는 x 단독이 아니라
    (x, õ 윈도우) "쌍"이다. state-only critic Q(x,u,μ)가 biased인 실체:
      - 기만 μ는 물리에 영향을 주지 않으므로 진짜 궤적 x에는 거짓말의 흔적이
        없다. 같은 x 스택이라도 (적대자 탐험 노이즈 때문에) 과거 μ가 달랐다면
        õ 스택이 다르고 → 미래 user 행동 π(õ)가 달라 → 참 Q값이 다른데
        크리틱 입력은 동일 → aliasing(별칭 혼동)으로 편향된 타깃/그래디언트.
      - 특히 "느린 드리프트 기만"에서 누적 기만량(x−õ 괴리)은 x 스택 어디에도 없다.
    (x 스택, õ 스택)이 폐루프 마르코프 상태인 근거:
      - 물리의 미래: x(최신 프레임)가 결정 (dynamics는 μ 불변).
      - user의 미래 행동: õ 스택이 결정 (π(õ)).
      - adversary의 미래 행동: x 스택이 결정 (adv(x)); rate clip 기준점 μ_{t-1}도
        타이밍 규약 õ_t = x_t + μ_{t-1} 덕분에 두 스택 최신 프레임의 위치 채널
        차이로 복원된다.
      - 비용: 진짜 상태와 μ의 함수 — 둘 다 크리틱 입력에 있다.
    근거 문헌:
      - Baisero & Amato, "Unbiased Asymmetric RL under Partial Observability"
        (AAMAS 2022, arXiv:2105.11674): state-only critic은 일반적으로 biased;
        history-state critic이 unbiased (tower property V(h)=E_{s|h}[V(h,s)]).
      - Lambrechts, Ernst & Mahajan, "A Theoretical Justification for Asymmetric
        Actor-Critic Algorithms" (ICML 2025, arXiv:2501.19116): 정당화되는 비대칭
        크리틱은 Q(s,a)가 아니라 Q(s, z, a) (z = agent state = 우리의 õ 스택) —
        symmetric 대비 finite-time 오차 상한에서 aliasing 항이 소거된다.
    ※ 두 이론은 linear approximator/확률적 정책 등 우리(DPG+심층망+zero-sum)와
      가정이 다르므로, 논문에는 "정리의 직접 적용"이 아니라 "동일한 aliasing
      구조 존재 → 해당 처방 채택"으로 서술할 것.

■ Phase 1 RDDPG(rddpg.py)에서 실질적으로 바뀐 곳
    1. 액터 호출: π_θ(x) → π_θ(õ)   (타깃 액터도 ũ = π'_θ(õ'))
    2. 리플레이 버퍼: (x,u,w,c,x') → (x, õ, u, μ, c, x', õ') 비대칭 스키마
    3. 크리틱 입력: critic_mode에 따라 õ / x / concat(x, õ)
    나머지(twin critic, 지연 업데이트 d=2, 타깃 스무딩, Gaussian 노이즈,
    cost 부호, soft update τ)는 Phase 1과 완전히 동일하다.

■ 비대칭 액터 그래디언트 (구현 시 주의 — critic_mode="both" 기준)
        ∇_θ L = (1/|B|) Σ ∇_θ π_θ(õ) · ∇_u Q_φ(x, õ, u, μ)|_{u=π_θ(õ)}
    "행동 생성은 흐린 눈(õ)으로, 채점은 특권 정보(x)를 포함한 눈으로"의 분리.
    코드에선 u_pred = user_actor(obs) 를 critic(critic_in, u_pred, μ_pred)에 넣고
    backward() 하면 자동미분이 위 식을 정확히 계산해 준다.

■ ablation 스위치: critic_mode (3단 ablation — 수행계획서 Section 4의 확장)
    - "obs"  → (a) 대칭 baseline: 크리틱 입력 = õ 스택 (52차원).
      크리틱까지 속은 눈으로 채점 — "적이 천천히 속이면 못 알아챈다"는 실패
      재현용 대조군 (논문의 동기 부여 그림).
    - "true" → (b) state-only 비대칭: 크리틱 입력 = x 스택 (52차원).
      Pinto et al. (2017) 계열의 통상 변형. 위 이론에 따르면 biased —
      ablation baseline으로 유지.
    - "both" → (c) unbiased 비대칭 (★본안★): 크리틱 입력 = concat(x, õ) (104차원).
      Baisero & Amato의 history-state critic / Lambrechts et al.의 Q(s,z,a) 대응.
      (õ는 x와 위치 채널 12개만 다르므로 concat(x, õ−x) 64차원도 정보상 동등하나,
       문헌 형태와의 1:1 대응과 기만 모델 확장 견고성을 위해 전체 concat 채택.)
    세 경우 모두 액터는 õ, 적대자는 god-view x를 쓴다 (적은 항상 특권적).
    예상 ablation 패턴: 무작위 기만에선 (b)≈(c) 가능, 느린 드리프트에선
    (c) > (b) > (a) — 이 갈라짐이 aliasing 이론 예측과 일치하는지가 핵심 그림.

■ 적대자 행동 공간이 축별로 다르다 (Phase 1과의 또 다른 차이)
    μ = [μx, μy, μz], 한계 [1.0, 1.0, 0.3] m (수직이 더 엄격).
    → adv_max_action을 "벡터"로 받고, 노이즈·클리핑도 축별 스케일로 처리한다.
"""

import copy         # 타깃 네트워크를 원본의 깊은 복사로 생성
import math         # relaxed log-barrier의 선형 확장 상수 계산
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict

from .networks import Actor, TwinCritic
from .replay_buffer import AsymmetricReplayBuffer


class RDDPGAsym:
    """
    Parameters
    ----------
    state_dim        : 진짜 상태 스택 차원 (크리틱 입력, 13×4 = 52)
    obs_dim          : 피조 관측 스택 차원 (액터 입력, 13×4 = 52)
                       (지금은 같지만 개념적으로 다른 공간이므로 분리해 받는다)
    user_dim         : 사용자 행동 차원 (RPM 4개 → 4)
    adv_dim          : 적대자 행동 차원 (위치 왜곡 3축 → 3)
    user_max_action  : 사용자 행동 클리핑 한계 (기본 1.0)
    adv_max_action   : 적대자 행동 축별 한계 "벡터" (기본 [1.0, 1.0, 0.3] m)
    critic_mode      : 크리틱 입력 선택 (모듈 docstring의 3단 ablation 참조)
                       "obs"=(a) õ만 / "true"=(b) x만 / "both"=(c) concat(x,õ) 본안
    twin_reduce      : TD 타깃에서 쌍둥이 크리틱을 합치는 방법. "min"(기존 기본) 또는
                       "max". ★비용 최소화에서는 max가 논리적으로 맞다★ —
                       "최적화기가 끌리는 방향의 오차만 증폭된다"는 비대칭 때문:
                         · 사용자(최소화자)는 Q가 낮은 곳에 끌린다. min이 만드는 낮은
                           Q는 자기강화되어 비용을 과소추정(낙관)하게 만든다.
                         · max가 만드는 높은 Q는 사용자가 회피하므로 증폭되지 않는다.
                       TD3가 보상 최대화에서 min을 쓰는 논리의 부호 반전판이다.
                       "none"이면 쌍둥이를 쓰지 않고 Q1만 학습·사용 (단일 critic).

                       ★실험 결과 (2026-08-03): max는 이 과제에서 파국적★
                         · min이 체계적 과소추정을 만드는 건 사실 (편향 −428~−753,
                           크기가 "쌍둥이 간격/2 × 유효지평"과 일치) → 메커니즘 확인.
                         · 그러나 max로 재학습하니 ep~1000에서 붕괴 (에피소드 19→3.7
                           스텝, 추락률 100%). 평균 Q가 395→1043으로 상승하다
                           ζ=1000(추락 페널티)을 넘는 순간 무너졌다.
                       원인: 추락은 ζ 한 번 내고 에피소드가 끝나(누적 중단) 버리는데,
                       위로 향한 드리프트는 "오래 살수록 비싸 보이게" 만든다. Q(생존)이
                       ζ를 넘으면 actor가 즉시 추락을 택한다(자살 유인). min은 반대로
                       생존을 싸 보이게 해 우연히 생존 보너스로 작동했다.
                       → 문제는 드리프트의 방향이 아니라 드리프트 자체(크기)다.
                       min은 편향돼 있으나 이 과제에선 양성이므로 ★기본값 "min"★.
                       근본 해법은 critic_loss="logbarrier" (아래).
                       ※ BR 공격자 학습(train_best_response.py)도 "min" — 그쪽은 학습
                         주체가 적대자(최대화자)라 원래 min이 보수적.
    critic_loss      : "mse"(기존 Bellman MSE) 또는 "logbarrier".
                       log-barrier는 MDP의 LP 정식화를 barrier로 무제약화한 것
                       (Lee, Yang & Park, KAIST 2026, arXiv:2509.19800).
                       ★비용 설정에서의 형태 (R=−c 치환 없이 직접)★
                         LP:  min_Q Σρ Q   s.t.  Q ≥ c + γQ'   (backup을 지배하는 최소 Q)
                         손실: L = mean[ Q + η_lb·( −ln( Q − (c + γQ') ) ) ]
                         실행가능 조건 z := Q − (c + γQ') > 0
                         정지점: 1 − η_lb/z = 0 → z = η_lb → Q = (c+γQ') + η_lb
                       즉 ★스텝당 편향이 정확히 η_lb★이고 지평만큼 누적된다.
                       쌍둥이 간격(실측 6~10, 통제 불가)과 달리 η_lb로 통제되는
                       값이라는 게 핵심 — 논문의 "오차 ∝ η" 상한과 일치한다.
    eta_lb           : barrier 가중치 η_lb. 예상 편향 ≈ +η_lb × 유효지평(≈90).
                       작을수록 편향↓이나 Q가 제약 경계에 붙어 실행불가능(z≤0) 위험↑.
    lb_side          : 편향 방향. "upper"(기본, 위 논문 형태: Q = backup + η_lb) /
                       "lower"(뒤집은 형태: Q ≥ 대신 Q ≤ 제약, Q = backup − η_lb).
                       정책 평가(우리 critic은 타깃 정책의 행동을 쓰므로 max/min 연산이
                       없다)에서는 두 형태 모두 같은 고정점을 가지므로 유효하다. 다만
                       위 max 실험이 보여주듯 "위로 향한 드리프트"가 위험한 방향이라,
                       η_lb를 크게 쓰다 붕괴하면 "lower"로 뒤집는다.
    lb_eps           : relaxed log-barrier의 선형 확장 임계값. z ≤ lb_eps 구간에서
                       −ln(z) 대신 C¹ 연속인 1차 확장을 써서 NaN을 원천 차단하고,
                       실행불가능 영역에서도 강한 복귀 그래디언트를 준다.
    lb_no_target     : log-barrier 제약의 Q'을 타깃망 대신 온라인망으로 계산.
                       ★기본 False (타깃망 사용) — True는 실험적으로 더 나쁘다★
                       시도 배경과 결과 (2026-08-03):
                         타깃망을 쓰면 z = c + γQ'_target − Q 에서 Q'이 상수이므로,
                         "모든 Q를 D만큼 평행이동"하면 z가 −D만큼 변한다. 평형(z=η)에서
                         이 방향의 곡률이 ≈0 → 목적함수가 평평 → Adam이 평평한 방향으로
                         큰 걸음을 내며 표류 → Q가 −38M까지 발산했다.
                         (실측 근거: critic_loss ≈ −Q 로 정확히 따라가며 단조 증가,
                          동시에 −ln(z)≈0 즉 z≈η 평형에 있는데도 값이 계속 흘렀다.)
                       온라인망으로 바꿔 곡률을 만들어 보려 했으나 ★더 빨리 발산★했다
                       (Q → +27.9M, 위쪽으로). 이유: 온라인망이면 손실이 Q'을 키우는
                       것도 보상한다(z = c + γQ' − Q 이므로 Q'↑ 도 z↑). 그런데 LP
                       목적항 −Q 는 현재 샘플에만 걸려서, 어느 상태든
                         · 현재 샘플로서: −1  (Q를 올리는 힘)
                         · 다음 샘플로서: −γη/z  (역시 Q를 올리는 힘)
                       둘 다 위로만 밀어 균형이 사라진다. 타깃망을 쓰면 두 번째 항이
                       없어져 per-sample 평형 z = η_lb 가 성립한다.
                       ※ 다음 상태의 행동(ũ, μ̃)은 어느 경우든 타깃 액터에서 뽑는다.
    freeze_user      : True면 사용자 액터를 절대 갱신하지 않는다 — best-response
                       공격자 학습 전용 (Phase2_평가설계_근거.md Section 1.4:
                       평가 대상 정책을 "동결"하고 그 정책만 공격하도록 적대자를
                       새로 학습 = worst-case의 exploitability 근사).
                       user_actor에는 외부에서 피해자(victim) 정책 가중치를
                       로드해 두고, 크리틱과 적대자만 학습한다.
    adv_rate_step    : 한 스텝 최대 μ 변화량 [m] (= 환경 pull_rate × ctrl_dt).
                       지정하면 TD 타깃의 μ̃를 "직전 실제 적용 μ 중심 반경
                       adv_rate_step" 안으로 추가 제한해, 물리적으로 불가능한
                       기만에서의 Q를 타깃으로 삼는 것을 막는다. None이면 생략.
    lr_actor         : 사용자 액터 학습률       (논문: 1e-4)
    lr_adv           : 적대자 액터 학습률       (논문: 1e-4)
    lr_critic        : 크리틱 학습률            (논문: 1e-3)
    gamma            : 할인율                   (논문: 0.99)
    tau              : 타깃 소프트업데이트 계수  (TD3 기본: 0.005)
    sigma            : 탐험 노이즈 표준편차      (논문: 0.2 — 정규화 스케일)
    target_noise     : 타깃 스무딩 노이즈 표준편차 (TD3 기본: 0.2 — 정규화 스케일)
    target_noise_clip: 타깃 스무딩 노이즈 클립   (TD3 기본: 0.5 — 정규화 스케일)
    policy_freq      : 액터 지연 업데이트 주기   (TD3 기본: 2)
    actor_delay      : 학습 시작 후 이 그래디언트 스텝 수만큼 "액터 갱신을 동결"
                       하고 크리틱만 학습한다 (크리틱 워밍업). warm-start와
                       함께 쓸 때 필수적: 무작위 초기화된 크리틱의 그래디언트로
                       액터를 바로 갱신하면, Phase 1에서 이식한 hover 정책이
                       수백 에피소드 안에 파괴된다(2026-07-09 2차 학습 진단 —
                       ep 100 시점에 이미 crash 80~100%). 동결 동안 크리틱은
                       "고정된 warm 정책"의 Q를 학습(policy evaluation)하므로,
                       해제 시점의 액터 그래디언트가 비로소 신뢰할 만해진다.
    batch_size       : 미니배치 크기            (논문: 256)
    buffer_size      : 리플레이 버퍼 용량
    hidden_dim       : 은닉층 폭 (TD3 기본 256)
    device           : "auto" | "cpu" | "cuda"

    노이즈 스케일 규약: sigma/target_noise/target_noise_clip은 "행동 범위 대비
    비율"로 해석한다. 사용자는 범위가 1.0이라 Phase 1과 수치가 같고, 적대자는
    축별 한계 벡터를 곱해 축마다 적절한 크기의 노이즈가 들어간다.
    (예: z축 한계 0.3 m → z축 탐험 노이즈 σ_z = 0.2×0.3 = 0.06 m.
     한계가 좁은 z축에 수평축과 같은 크기의 노이즈를 넣으면 사실상
     무작위 행동이 되어 학습이 안 되므로 반드시 축별 스케일링이 필요하다.)
    """

    def __init__(
        self,
        state_dim: int,
        obs_dim: int,
        user_dim: int,
        adv_dim: int,
        user_max_action: float = 1.0,
        adv_max_action = (1.0, 1.0, 0.3),
        critic_mode: str = "both",
        twin_reduce: str = "min",
        critic_loss: str = "mse",
        eta_lb: float = 1.0,
        lb_side: str = "upper",
        lb_eps: float = 1e-2,
        lb_no_target: bool = False,
        freeze_user: bool = False,
        adv_rate_step: float = None,
        lr_actor: float  = 1e-4,
        lr_adv: float    = 1e-4,
        lr_critic: float = 1e-3,
        gamma: float     = 0.99,
        tau: float       = 0.005,
        sigma: float     = 0.2,
        target_noise: float      = 0.2,
        target_noise_clip: float = 0.5,
        policy_freq: int = 2,
        actor_delay: int = 0,
        batch_size: int  = 256,
        buffer_size: int = int(1e6),
        hidden_dim: int  = 256,
        device: str      = "auto",
    ):
        # --- 연산 장치 결정 (GPU 있으면 cuda, 없으면 cpu) ---
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # --- 하이퍼파라미터 보관 ---
        if critic_mode not in ("obs", "true", "both"):
            raise ValueError(f"critic_mode는 obs/true/both 중 하나여야 함: {critic_mode!r}")
        if twin_reduce not in ("min", "max", "none"):
            raise ValueError(f"twin_reduce는 min/max/none 중 하나여야 함: {twin_reduce!r}")
        if critic_loss not in ("mse", "logbarrier"):
            raise ValueError(f"critic_loss는 mse/logbarrier 중 하나여야 함: {critic_loss!r}")
        if lb_side not in ("upper", "lower"):
            raise ValueError(f"lb_side는 upper/lower 중 하나여야 함: {lb_side!r}")
        self.user_max_action   = user_max_action
        self.critic_mode       = critic_mode
        self.twin_reduce       = twin_reduce
        self.critic_loss       = critic_loss
        self.eta_lb            = float(eta_lb)
        self.lb_side           = lb_side
        self.lb_eps            = float(lb_eps)
        self.lb_no_target      = bool(lb_no_target)
        self.freeze_user       = bool(freeze_user)
        # TD 타깃 μ̃ rate 제한 (None이면 비활성). float 강제 변환으로 실수 방지.
        self.adv_rate_step     = None if adv_rate_step is None else float(adv_rate_step)
        self.gamma             = gamma
        self.tau               = tau
        self.sigma             = sigma
        self.target_noise      = target_noise
        self.target_noise_clip = target_noise_clip
        self.policy_freq       = policy_freq
        self.actor_delay       = int(actor_delay)
        self.batch_size        = batch_size
        self._total_it         = 0   # 총 학습 스텝 수 (액터 지연 업데이트 판단에 사용)

        # 적대자 축별 한계: numpy(행동 선택용)와 tensor(학습 클램프용) 두 벌 보관.
        self.adv_max_np = np.asarray(adv_max_action, dtype=np.float32)
        assert self.adv_max_np.shape == (adv_dim,), \
            "adv_max_action은 adv_dim 길이의 축별 한계 벡터여야 한다"
        self._adv_max_t = torch.as_tensor(self.adv_max_np).to(self.device)

        # ---- 사용자 액터 (최소화자) — 입력은 "피조 관측 õ" ----
        # 원본 네트워크, 타깃 네트워크(deepcopy), 옵티마이저를 각각 준비.
        self.user_actor        = Actor(obs_dim, user_dim, user_max_action, hidden_dim).to(self.device)
        self.user_actor_target = copy.deepcopy(self.user_actor)
        self.user_actor_opt    = optim.Adam(self.user_actor.parameters(), lr=lr_actor)

        # ---- 적대자 액터 (최대화자) — 입력은 "진짜 상태 x" (god-view) ----
        # Actor의 max_action에 축별 한계 벡터를 그대로 넘긴다 (networks.py가 지원).
        self.adv_actor        = Actor(state_dim, adv_dim, self.adv_max_np, hidden_dim).to(self.device)
        self.adv_actor_target = copy.deepcopy(self.adv_actor)
        self.adv_actor_opt    = optim.Adam(self.adv_actor.parameters(), lr=lr_adv)

        # ---- 쌍둥이 크리틱 ----
        # 입력 차원이 critic_mode에 따라 다르다 (모듈 docstring의 3단 ablation):
        #   "obs"  → õ 스택 52   /   "true" → x 스택 52   /   "both" → concat 104
        critic_in_dim = {
            "obs":  obs_dim,
            "true": state_dim,
            "both": state_dim + obs_dim,
        }[self.critic_mode]
        self.critic        = TwinCritic(critic_in_dim, user_dim, adv_dim, hidden_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_opt    = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # ---- 경험 리플레이 버퍼 (비대칭 스키마: x와 õ 둘 다 저장) ----
        self.replay_buffer = AsymmetricReplayBuffer(
            state_dim, obs_dim, user_dim, adv_dim, buffer_size)

        critic_desc = {
            "obs":  "(a) 대칭(õ만)",
            "true": "(b) state-only 비대칭(x만)",
            "both": "(c) unbiased 비대칭(x+õ)",
        }[self.critic_mode]
        print(f"[RDDPGAsym] device={self.device}  "
              f"x_dim={state_dim}  o_dim={obs_dim}  u_dim={user_dim}  "
              f"mu_dim={adv_dim}  critic={critic_desc}(입력 {critic_in_dim}차원)  "
              f"twin={self.twin_reduce}  loss={self.critic_loss}"
              + (f"(η_lb={self.eta_lb}, {self.lb_side})"
                 if self.critic_loss == "logbarrier" else ""))

    # ------------------------------------------------------------------ #
    # 행동 선택
    # ------------------------------------------------------------------ #

    def select_user_action(self, obs: np.ndarray,
                           add_noise: bool = True) -> np.ndarray:
        """
        사용자 행동 선택 — 입력은 반드시 "피조 관측 õ" (배포 조건과 동일).
        학습 시엔 탐험용 가우시안 노이즈를 더한다.
        """
        # (obs_dim,) → (1, obs_dim) 배치 차원 추가 후 텐서로.
        o = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():  # 행동 선택엔 그래디언트 불필요
            a = self.user_actor(o).cpu().numpy()[0]  # 배치 차원 제거해 (user_dim,)
        if add_noise:
            a = a + np.random.normal(0.0, self.sigma, size=a.shape)
        # 노이즈로 범위를 벗어날 수 있으므로 최종적으로 클리핑.
        return np.clip(a, -self.user_max_action, self.user_max_action)

    def select_adv_action(self, state: np.ndarray,
                          add_noise: bool = True) -> np.ndarray:
        """
        적대자 행동(왜곡 벡터 μ) 선택 — 입력은 "진짜 상태 x" (god-view).

        노이즈는 정규화 스케일 σ에 축별 한계를 곱해 축마다 다르게 들어간다.
        (반환값은 축별 박스만 만족; rate 제약은 환경이 적용하고, 버퍼에는
         환경이 실제 적용한 값(info["mu"])을 저장한다.)
        """
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            mu = self.adv_actor(s).cpu().numpy()[0]
        if add_noise:
            # 축별 노이즈: σ × 축별 한계 (z축은 자동으로 작은 노이즈).
            mu = mu + np.random.normal(0.0, self.sigma, size=mu.shape) * self.adv_max_np
        # np.clip은 배열 경계를 지원 → 축별 클리핑.
        return np.clip(mu, -self.adv_max_np, self.adv_max_np)

    # ------------------------------------------------------------------ #
    # 경험 저장
    # ------------------------------------------------------------------ #

    def store(self, state: np.ndarray, obs: np.ndarray,
              user_action: np.ndarray, adv_action: np.ndarray, cost: float,
              next_state: np.ndarray, next_obs: np.ndarray, done: float):
        """
        전이 하나를 리플레이 버퍼에 저장 (학습 루프에서 매 스텝 호출).
        adv_action에는 환경 제약 통과 후 "실제 적용된 μ"(info["mu"])를 넣을 것.
        """
        self.replay_buffer.add(state, obs, user_action, adv_action,
                               cost, next_state, next_obs, done)

    # ------------------------------------------------------------------ #
    # 학습 스텝
    # ------------------------------------------------------------------ #

    def train(self) -> Dict[str, float]:
        """
        한 번의 그래디언트 업데이트. 버퍼가 배치 크기보다 작으면 빈 dict 반환.
        반환: 이번 스텝의 손실값들 (로깅용).
        """
        # 아직 배치를 채울 만큼 경험이 모이지 않았으면 학습하지 않음.
        if len(self.replay_buffer) < self.batch_size:
            return {}

        self._total_it += 1

        # 미니배치 샘플 → 모두 텐서로 변환해 device로.
        state, obs, u, mu, cost, next_state, next_obs, done = [
            torch.FloatTensor(x).to(self.device)
            for x in self.replay_buffer.sample(self.batch_size)
        ]

        # ★ 크리틱이 "어느 쪽 눈"으로 채점하는가 (모듈 docstring의 3단 ablation):
        #   "both" → concat(x, õ): 폐루프 마르코프 상태 쌍 — unbiased (본안).
        #   "true" → x만: state-only 비대칭. 과거 μ 이력이 õ에만 남으므로
        #            aliasing으로 biased — ablation baseline.
        #   "obs"  → õ만: 대칭. 크리틱까지 속은 눈 — 실패 재현 대조군.
        if self.critic_mode == "both":
            critic_in      = torch.cat([state, obs], dim=-1)
            critic_in_next = torch.cat([next_state, next_obs], dim=-1)
        elif self.critic_mode == "true":
            critic_in, critic_in_next = state, next_state
        else:  # "obs"
            critic_in, critic_in_next = obs, next_obs

        # ---- 크리틱 업데이트 ------------------------------------------ #
        with torch.no_grad():  # 타깃 계산은 그래디언트 추적 안 함
            # TD3 타깃 정책 스무딩: 타깃 행동에 클리핑된 노이즈를 더해
            # Q가 특정 행동에 과적합되는 것을 방지. 적대자 쪽은 축별 한계를
            # 곱해 "정규화 스케일 → 물리 스케일"로 변환해 적용한다.
            noise_u = (torch.randn_like(u) * self.target_noise).clamp(
                -self.target_noise_clip, self.target_noise_clip)
            noise_mu = (torch.randn_like(mu) * self.target_noise).clamp(
                -self.target_noise_clip, self.target_noise_clip) * self._adv_max_t

            # ★ 비대칭 핵심 1: 타깃 "사용자" 행동은 다음 "피조 관측 õ'"으로 뽑는다.
            #   (배포 시 정책이 õ만 보고 행동하므로, 타깃도 같은 조건이어야 일관)
            u_tilde = (self.user_actor_target(next_obs) + noise_u).clamp(
                -self.user_max_action, self.user_max_action)
            # 타깃 "적대자" 행동은 다음 "진짜 상태 x'"으로 뽑는다 (god-view 유지).
            # 축별 한계 클램프: torch.clamp의 스칼라 경계 대신
            # maximum(minimum(...)) 조합으로 벡터 경계를 안전하게 처리.
            mu_tilde = torch.maximum(
                torch.minimum(self.adv_actor_target(next_state) + noise_mu,
                              self._adv_max_t),
                -self._adv_max_t)

            # μ̃ rate clip (선택): 다음 상태의 μ̃는 물리적으로 "이번 스텝 실제
            # 적용된 μ에서 pull_rate·Δt 이내"만 가능하다 (환경의 rate 제약과
            # 동일 논리). 이를 무시하면 도달 불가능한 기만에서의 Q를 타깃으로
            # 부트스트랩하게 된다. 방향 보존 스케일링으로 반경 안에 넣는다.
            # (박스 clip 후 rate clip: 두 endpoint가 박스 안이므로 볼록결합인
            #  결과도 박스 안 — 환경 _constrain_mu()와 같은 순서·같은 근거.)
            if self.adv_rate_step is not None:
                delta = mu_tilde - mu                      # 저장된 실제 μ 기준 변위
                norm  = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                scale = (self.adv_rate_step / norm).clamp(max=1.0)
                mu_tilde = mu + delta * scale

            # clipped double-Q: 두 타깃 Q 중 하나를 골라 낙관 편향을 억제한다.
            # ★ 비용 최소화에서는 방향이 보상 최대화와 반대다 (twin_reduce 참조):
            #   min → 낮은 Q 생성. 사용자(최소화자)가 낮은 Q에 끌리므로 자기강화
            #         루프가 생겨 비용을 과소추정(낙관)하게 된다.
            #   max → 높은 Q 생성. 사용자가 회피하므로 증폭되지 않는다 (보수적).
            q1_next, q2_next = self.critic_target(critic_in_next, u_tilde, mu_tilde)
            if self.twin_reduce == "min":
                q_next = torch.min(q1_next, q2_next)
            elif self.twin_reduce == "max":
                q_next = torch.max(q1_next, q2_next)
            else:                      # "none" — 단일 critic (Q1만 사용)
                q_next = q1_next
            # TD 타깃: 즉시 비용 + 할인된 미래가치. done이면 미래항을 0으로 끊음.
            target_q = cost + (1.0 - done) * self.gamma * q_next

        # ★ 비대칭 핵심 2: 크리틱은 (버퍼에 저장된) 실제 적용 행동 u, μ를
        #   진짜 상태(또는 대조군에선 õ) 위에서 채점한다.
        q1, q2 = self.critic(critic_in, u, mu)
        # twin_reduce="none"이면 Q2는 쓰지도 학습하지도 않는다 (단일 critic).
        heads = [q1] if self.twin_reduce == "none" else [q1, q2]

        if self.critic_loss == "mse":
            critic_loss = sum(nn.functional.mse_loss(q, target_q) for q in heads)
        else:
            # ---- log-barrier LP 손실 (클래스 docstring의 critic_loss 참조) ----
            #   upper: L = mean[  Q + η·(−ln( Q − target )) ],  z = Q − target > 0
            #   lower: L = mean[ −Q + η·(−ln( target − Q )) ],  z = target − Q > 0
            # target_q 는 이미 c + γ(1−d)Q' 이므로 그대로 제약의 기준값이 된다.
            sgn = 1.0 if self.lb_side == "upper" else -1.0
            if self.lb_no_target:
                # ★제약의 Q'을 온라인망으로 다시 계산 (lb_no_target 설명 참조)★
                # 다음 상태의 행동은 위에서 타깃 액터로 뽑은 것을 재사용하고,
                # Q만 온라인 critic으로 평가한다. detach하지 않아 Q와 Q'이 함께
                # 움직이며, 이것이 균일 이동 방향의 곡률을 만들어 발산을 막는다.
                q1n_on, q2n_on = self.critic(critic_in_next, u_tilde, mu_tilde)
                qn_on = (q1n_on if self.twin_reduce == "none" else
                         (torch.min(q1n_on, q2n_on) if self.twin_reduce == "min"
                          else torch.max(q1n_on, q2n_on)))
                constraint_rhs = cost + (1.0 - done) * self.gamma * qn_on
            else:
                constraint_rhs = target_q
            critic_loss = 0.0
            viol = []
            for q in heads:
                z = sgn * (q - constraint_rhs)    # 실행가능 조건: z > 0
                critic_loss = critic_loss + (sgn * q + self.eta_lb
                                             * self._relaxed_neg_log(z)).mean()
                viol.append((z <= 0).float().mean())
            # 실행불가능(z≤0) 비율 — log-barrier 건강 지표 (로깅용)
            metrics_viol = float(torch.stack(viol).mean())

        self.critic_opt.zero_grad()  # 이전 그래디언트 초기화
        critic_loss.backward()       # 역전파
        self.critic_opt.step()       # 파라미터 갱신

        metrics: Dict[str, float] = {"critic_loss": critic_loss.item()}
        if self.critic_loss == "logbarrier":
            # 실행불가능 비율이 계속 0보다 크면 η_lb를 키우거나 lb_side를 뒤집을 것.
            metrics["lb_violation"] = metrics_viol

        # ---- 크리틱 워밍업 (actor_delay) ------------------------------ #
        # 처음 actor_delay 그래디언트 스텝 동안은 액터를 건드리지 않는다.
        # 이 구간에서 크리틱은 "동결된 현재 정책"(warm-start라면 Phase 1 hover
        # 정책)의 가치를 학습하는 순수 policy evaluation을 수행한다.
        # 단, 크리틱 타깃 네트워크는 이 구간에도 소프트 업데이트해 줘야
        # TD 타깃이 학습을 따라온다 (원래는 액터 갱신 블록 안에서 함께 갱신).
        if self._total_it <= self.actor_delay:
            if self._total_it % self.policy_freq == 0:
                self._soft_update(self.critic, self.critic_target)
            return metrics   # 액터/액터타깃 갱신 없이 종료

        # ---- 지연된 액터 업데이트 ------------------------------------- #
        # policy_freq 스텝마다 한 번만 액터/타깃을 갱신 (TD3의 지연 업데이트).
        # 크리틱이 더 자주 갱신되어 안정된 뒤 정책을 움직이므로 학습이 안정화됨.
        if self._total_it % self.policy_freq == 0:

            # 액터 손실 역전파 시 크리틱 파라미터에 그래디언트가 쌓이지 않도록 동결.
            for param in self.critic.parameters():
                param.requires_grad_(False)

            # ★ 비대칭 액터 그래디언트의 실체 (모듈 docstring의 식):
            #   행동은 흐린 눈으로 생성 — u_pred = π_θ(õ), μ_pred = μ_φ(x)
            #   채점은 특권 눈으로     — Q1(critic_in, u_pred, μ_pred)
            #   backward()가 ∇_θ π_θ(õ)·∇_u Q(·)를 자동으로 연쇄 계산한다.
            # freeze_user(BR 공격자 학습)면 사용자 행동은 그래디언트 없이 계산
            # — 동결된 피해자 정책은 상수 취급, 적대자만 상승(ascent)한다.
            if self.freeze_user:
                with torch.no_grad():
                    u_pred = self.user_actor(obs)
            else:
                u_pred = self.user_actor(obs)  # 사용자 정책: 피조 관측 õ 입력
            mu_pred = self.adv_actor(state)    # 적대자 정책: 진짜 상태 x 입력
            actor_loss = self.critic.q1_only(critic_in, u_pred, mu_pred).mean()

            # 액터 옵티마이저를 초기화한 뒤, 단 한 번의 backward로
            # (동결이 아닌) 액터 파라미터들의 그래디언트를 동시에 계산한다.
            if not self.freeze_user:
                self.user_actor_opt.zero_grad()
            self.adv_actor_opt.zero_grad()
            actor_loss.backward()

            # 사용자: 경사 하강 (비용 최소화) → 옵티마이저가 그대로 빼는 방향으로 step.
            # (freeze_user면 피해자 정책은 절대 건드리지 않는다.)
            if not self.freeze_user:
                self.user_actor_opt.step()

            # 적대자: 경사 상승 (비용 최대화).
            # Adam은 "빼는(descent)" 방향으로만 갱신하므로, 그래디언트 부호를
            # 뒤집어 두면(neg_) 실제로는 더하는(ascent) 효과가 된다.
            for param in self.adv_actor.parameters():
                if param.grad is not None:
                    param.grad.neg_()
            self.adv_actor_opt.step()

            # 크리틱 동결 해제 (다음 크리틱 업데이트를 위해).
            for param in self.critic.parameters():
                param.requires_grad_(True)

            # 타깃 네트워크 소프트 업데이트 (원본 쪽으로 tau만큼 서서히 이동).
            # freeze_user면 user 타깃도 고정 (원본과 동일 가중치로 로드돼 있음).
            if not self.freeze_user:
                self._soft_update(self.user_actor, self.user_actor_target)
            self._soft_update(self.adv_actor,   self.adv_actor_target)
            self._soft_update(self.critic,       self.critic_target)

            metrics["actor_loss"] = actor_loss.item()

        return metrics

    # ------------------------------------------------------------------ #
    # 유틸리티
    # ------------------------------------------------------------------ #

    def _relaxed_neg_log(self, z: torch.Tensor) -> torch.Tensor:
        """
        완화된 로그 배리어  φ(z) ≈ −ln(z),  z > 0 이 실행가능 영역.

        순수 −ln(z)는 z ≤ 0에서 NaN이 나므로, 임계값 ε 아래에서는 접선(1차)으로
        갈아탄다. ε에서 값과 기울기가 모두 이어지는 C¹ 확장이라 최적화가 매끄럽고,
        실행불가능 영역(z<0)에서도 −z/ε 만큼 강한 복귀 압력이 남는다.

            z >  ε : −ln(z)
            z ≤ ε : −ln(ε) + (ε − z)/ε
        (torch.where는 양쪽 가지를 모두 계산하므로, 로그 인자를 clamp해 두지 않으면
         선택되지 않는 가지에서 NaN이 생겨 그래디언트를 오염시킨다.)
        """
        eps = self.lb_eps
        safe = z.clamp(min=eps)                       # 로그 인자 보호
        return torch.where(z > eps,
                           -torch.log(safe),
                           -math.log(eps) + (eps - z) / eps)

    def _soft_update(self, net: nn.Module, target: nn.Module):
        """
        타깃 파라미터를 원본 쪽으로 조금씩 이동:
            target ← tau * net + (1 - tau) * target
        tau가 작을수록(0.005) 타깃이 천천히 따라와 학습이 안정된다.
        """
        for p, tp in zip(net.parameters(), target.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)

    def warmstart_user(self, phase1_ckpt_path: str):
        """
        Phase 1 RDDPG 체크포인트의 "사용자 액터"만 가져와 초기화한다 (warm-start).

        ■ 왜 필요한가 (2026-07-09 1차 학습 진단)
            Phase 2를 from-scratch로 돌리면, 사용자는 학습 초기부터 god-view
            적대자에게 위치 관측을 기만당한 채 hover를 배워야 한다. 관측이
            신뢰 불가능한 상태에서 기본 비행조차 습득하지 못했고(기만 없는
            조건에서도 100% 추락), Phase 1 정책을 zero-shot으로 평가한 것보다
            모든 조건에서 나빴다. → "hover는 이미 아는" Phase 1 정책에서
            출발시키고, Phase 2 학습은 기만 대응에 집중하게 한다.

        ■ 왜 사용자 액터만 가져오는가
            - 사용자 액터: Phase 1과 구조 동일(52→256→256→4, tanh). Phase 1의
              입력은 진짜 관측이지만 Phase 2의 õ도 같은 레이아웃이므로,
              "관측을 믿고 나는" 정책이 그대로 좋은 출발점이 된다.
            - 크리틱: 게임 비용의 외란 항이 η²‖w‖²(force)→η²‖μ‖²(왜곡)로
              바뀌어 가치 함수의 의미가 다르다 → 이전 이월이 오히려 해로움.
            - 적대자: Phase 1 적대자는 force를 내던 네트워크라 μ와 무관.
        타깃 네트워크도 같은 가중치로 맞춰, 초기 TD 타깃이 정책과 일관되게 한다.
        """
        ckpt = torch.load(phase1_ckpt_path, map_location=self.device)
        if "user_actor" not in ckpt:
            raise KeyError(
                f"'{phase1_ckpt_path}'에 user_actor 키가 없음 — RDDPG(Phase 1) "
                f"체크포인트가 맞는지 확인 (TD3 체크포인트는 'actor' 키 사용).")
        self.user_actor.load_state_dict(ckpt["user_actor"])
        # 타깃도 동일 가중치로 시작 (soft update로 서서히 갈라지는 TD3 관례 유지).
        self.user_actor_target.load_state_dict(ckpt["user_actor"])
        print(f"[RDDPGAsym] Warm-start: Phase 1 사용자 액터 로드 ← {phase1_ckpt_path}")

    @staticmethod
    def ckpt_critic_mode(ckpt: dict) -> str:
        """
        체크포인트 딕셔너리에서 critic_mode를 알아낸다 (평가 스크립트 공용).

        - 신 체크포인트: "critic_mode" 문자열이 그대로 있음.
        - 구 체크포인트(critic_mode 도입 전): "asymmetric" bool만 있음 —
          True=(b) state-only "true" / False=(a) 대칭 "obs" 로 매핑 (당시 의미 그대로).
        - 둘 다 없으면(아주 초기) 당시 기본값이던 "true"로 간주.
        """
        if "critic_mode" in ckpt:
            return str(ckpt["critic_mode"])
        return "true" if ckpt.get("asymmetric", True) else "obs"

    def load_victim_user(self, ckpt_path: str):
        """
        BR 공격자 학습용: 피해자(victim) 정책을 user_actor에 로드한다.

        warmstart_user()와 달리 체크포인트 종류를 자동 감지한다 —
        RDDPGAsym 계열은 "user_actor" 키, TD3 계열은 "actor" 키.
        (두 계열 모두 동일한 Actor(52→256→256→4, tanh) 구조라 상호 로드 가능.)
        freeze_user=True와 함께 사용: 이 정책은 학습 내내 절대 갱신되지 않고,
        적대자가 이 "배포된 결정론적 정책"의 약점만 파고들도록 한다.
        """
        ckpt = torch.load(ckpt_path, map_location=self.device)
        if "user_actor" in ckpt:
            weights = ckpt["user_actor"]     # RDDPGAsym/RDDPG 계열
        elif "actor" in ckpt:
            weights = ckpt["actor"]          # TD3 계열
        else:
            raise KeyError(f"'{ckpt_path}'에서 정책 가중치 키를 찾지 못함 "
                           f"(user_actor/actor 모두 없음)")
        self.user_actor.load_state_dict(weights)
        self.user_actor_target.load_state_dict(weights)
        print(f"[RDDPGAsym] 피해자 정책 로드(동결 대상) ← {ckpt_path}")

    def save(self, path: str):
        """6개 네트워크 가중치 + 학습 스텝 수 + critic_mode를 체크포인트로 저장."""
        torch.save({
            "user_actor":        self.user_actor.state_dict(),
            "adv_actor":         self.adv_actor.state_dict(),
            "critic":            self.critic.state_dict(),
            "user_actor_target": self.user_actor_target.state_dict(),
            "adv_actor_target":  self.adv_actor_target.state_dict(),
            "critic_target":     self.critic_target.state_dict(),
            "total_it":          self._total_it,
            # 평가 스크립트가 (a)/(b)/(c) 체크포인트를 구분·검증할 수 있게 기록.
            "critic_mode":       self.critic_mode,
            # 학습 설정 출처 기록 (평가엔 영향 없지만 추적·재현용).
            "twin_reduce":       self.twin_reduce,
            "critic_loss":       self.critic_loss,
            "eta_lb":            self.eta_lb,
            "lb_side":           self.lb_side,
        }, path)
        print(f"[RDDPGAsym] Saved checkpoint → {path}")

    def load(self, path: str):
        """저장된 체크포인트를 불러와 모든 네트워크 상태를 복원."""
        ckpt = torch.load(path, map_location=self.device)
        # 체크포인트의 critic_mode와 현재 인스턴스 설정이 다르면 크리틱의 입력
        # 차원·의미가 달라 잘못된 로드/평가로 이어지므로 즉시 에러를 낸다.
        # (구 체크포인트의 asymmetric bool은 ckpt_critic_mode()가 매핑 — 하위 호환.)
        ckpt_mode = self.ckpt_critic_mode(ckpt)
        if ckpt_mode != self.critic_mode:
            raise ValueError(
                f"체크포인트 critic_mode={ckpt_mode!r} 인데 현재 인스턴스는 "
                f"critic_mode={self.critic_mode!r} — 생성 시 모드를 맞춰 주세요.")
        self.user_actor.load_state_dict(ckpt["user_actor"])
        self.adv_actor.load_state_dict(ckpt["adv_actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.user_actor_target.load_state_dict(ckpt["user_actor_target"])
        self.adv_actor_target.load_state_dict(ckpt["adv_actor_target"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self._total_it = ckpt.get("total_it", 0)
        print(f"[RDDPGAsym] Loaded checkpoint ← {path}  (it={self._total_it})")
