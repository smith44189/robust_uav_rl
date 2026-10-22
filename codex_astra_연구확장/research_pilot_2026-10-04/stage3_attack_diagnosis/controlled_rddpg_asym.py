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
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict

from .networks import Actor, GaussianActor, TwinCritic
from .replay_buffer import AsymmetricReplayBuffer
from robust_uav_rl.action_constraints import ACTION_SEMANTICS, integrate_velocity_torch


class RDDPGAsym:
    """
    Parameters
    ----------
    state_dim        : 진짜 상태 스택 차원 (크리틱 입력, 13×4 = 52)
    obs_dim          : 관측 스택 차원 (액터 입력, 13×4 = 52)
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
                       ★구현은 논문 Appendix O(Algorithm 2)를 그대로 따른다★
                         L = mean[ Q(s,a) + η·h( c + γQ_θ(s',π'(s')) − Q(s,a) ) ]
                         h(x) = −ln(ε−x) if x<0 ;  ν·x if x≥0
                         LP 제약 Q ≥ c + γQ' ⟺ TD 오차 x ≤ 0
                       비용 설정이라 논문의 r 자리에 c가 들어가는 것만 다르다.
                       per-sample 정지점: 1 − η/(ε−x) = 0 → x = ε−η ≈ −η
                       즉 Q = (c + γQ') + η — ★스텝당 편향이 정확히 η★.
                       쌍둥이 간격(실측 6~10, 통제 불가)과 달리 η로 통제되는 값이라는
                       점이 핵심이며, 논문의 "오차 ∝ η" 상한과 일치한다.
                       ※ 우리 초기 구현의 실패 원인(2026-08-03): 배리어를 −ln(z)로
                         두고 위반 영역 기울기를 1/ε에 묶었더니, 위반율이 ε/η로
                         자기조직화한 뒤 평균 기울기가 0이 되어 Q 절대수준이 무한
                         표류했다(Q → −38M). 논문의 h는 ε·ν를 분리하고 경계에서
                         값이 유한해 이 모드를 막는다.
    eta_lb           : barrier 가중치 η. ★논문 DDPG 설정 0.015★ (스텝당 편향 = +η).
                       논문도 "η에 매우 민감"하다고 명시하므로 튜닝 대상.
    lb_nu            : 실행불가능 영역의 선형 기울기 ν. ★논문 설정 100★
                       (DQN 실험에서는 1000). Q를 실행가능 영역으로 강하게 되돌린다.
    lb_eps           : 수치 안정용 ε. ★논문 설정 1e-6★ — 경계에서 h가 −ln(ε)로
                       유한해지도록 로그 인자를 안쪽으로 밀어 넣는 역할.
    critic_init_bias : critic 출력층 bias κ (가중치는 0) → 시작 시 Q ≡ κ 상수.
                       log-barrier LP가 요구하는 strictly feasible 초기해를 만든다
                       (논문 Algorithm 2, κ=100). 비용 설정에서 필요한 크기는
                       제약 Q > c + γQ' 로부터 κ > c_max/(1−γ) 이고, 추락 전이는
                       부트스트랩이 없어 κ > ζ 만 넘으면 된다.
                       None이면 표준 초기화(Q≈0) — logbarrier에는 부적합.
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
        actor_update: str = "simultaneous",
        # ★확률적 적대자 (2026-08-26) — 적대자 정책을 가우시안으로 재정식화한다.
        #   제로섬 게임은 일반적으로 순수전략 균형이 없는데 결정론적 정책은
        #   혼합전략을 표현할 수 없다. 실측: 학습된 적대자가 8모서리 중 하나로
        #   붕괴한다(집중도 η=2에서 0.710, η=0에서 0.894, 완전균등 0.125).
        #   η를 없애도 붕괴가 남았으므로 원인은 H∞ 항이 아니라 결정론성이다.
        adv_stochastic: bool = False,
        # 목표 엔트로피. None이면 SAC 관례 −adv_dim.
        #   velocity 모드의 행동 범위가 축별 ±pull_rate(=1.0)이라 SAC 표준값이
        #   그대로 전이된다. α는 이 목표를 맞추도록 자동 조정된다 —
        #   손으로 α를 잡으면 Q(400~1000)와 엔트로피(O(1))의 스케일 차 때문에
        #   비용 설계가 바뀔 때마다 재조정해야 한다 (η·ζ에서 겪은 문제).
        adv_target_entropy: float = None,
        # ★에피소드 단위 잠재변수 z (2026-08-27) — 혼합전략을 학습되게 만든다.
        #   스텝 단위 가우시안만으로는 방향 붕괴가 풀리지 않았다(집중도 0.770,
        #   결정론 0.710 대비 개선 없음). 원인은 적분 구조다:
        #     μ = Σ μ̇·Δt 에서 결정 성분은 T배, 무작위 성분은 √T배로 자란다.
        #     모서리까지 T=43 이므로 √43=6.6 — 매 스텝 새로 뽑은 노이즈는
        #     +와 −가 상쇄되어 씻겨 나가고 평균이 방향을 결정한다.
        #     σ를 키워도 μ̇가 tanh로 ±1에 묶여 평균 성분이 함께 죽는다(실측:
        #     σ=5에서 노이즈 0.200/평균 0.203으로 대등해지나 변위가 5배 감소).
        #   ⇒ 노이즈를 에피소드당 한 번만 뽑아 내내 같은 값을 쓰면 상쇄가 없어져
        #     T배로 자란다. 실측 43스텝 합계 표준편차 3.3 → 21.4 (평균 성분 21.5).
        #   여전히 가우시안이다 — 범주형 모드도, 손으로 고른 모서리도 없다.
        adv_episode_z: bool = False,
        # z 성분의 목표 엔트로피. None이면 −adv_dim (스텝 단위와 같은 관례).
        adv_ep_target_entropy: float = None,
        adv_action_mode: str = "position",
        critic_adv_projection: str = "projected",
        dt: float = None,          # 적분 간격 [s] (velocity 모드)
        mu_box = None,             # μ의 축별 박스 한계 (velocity 모드)
        critic_loss: str = "mse",
        eta_lb: float = 0.015,
        lb_nu: float = 100.0,
        lb_eps: float = 1e-6,
        critic_init_bias: float = None,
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
        actor_anchor_coef: float = 0.0,
        actor_grad_clip: float = 0.0,
        actor_residual_scale: float = 1.0,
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
        self.user_max_action   = user_max_action
        self.critic_mode       = critic_mode
        self.twin_reduce       = twin_reduce
        # ★ 액터 갱신 방식 — 논문의 이론과 알고리즘이 서로 다르다.
        #   "simultaneous": 논문 Algorithm 1 line 15 그대로.
        #       θ ← θ − α∇_θ L(θ,φ),  φ ← φ + β∇_φ L(θ,φ)  ← 같은 (θ,φ)에서 계산
        #   "alternating" : 논문 Section 4의 primal-dual 이론 그대로.
        #       θ_{k+1} = θ_k − α∇_θ J(θ_k, φ_k)
        #       φ_{k+1} = φ_k + β∇_φ J(θ_{k+1}, φ_k)        ← 갱신된 θ 사용
        #   동시 GDA는 안장점 문제에서 순환·발산이 알려져 있다 (J=xy, α=0.1에서
        #   ‖(x,y)‖가 2000스텝에 1.41→29640; 교대는 1.37~1.41 유계). 실측상 RDDPG
        #   세 변형 모두 학습 후반 clean 추락률이 0~60%를 오가므로 그 검증용 인자.
        assert actor_update in ("simultaneous", "alternating")
        self.actor_update      = actor_update
        # ★적대자 행동의 의미 — 환경의 adv_action_mode와 반드시 일치시킬 것.
        #   "position": 행동 = μ. 기존 동작.
        #   "velocity": 행동 = μ̇ [m/s]. rate 제약이 행동 공간에 흡수되어
        #     ① 탐험 노이즈가 행동 범위 기준으로 정상 스케일되고
        #     ② 백색 노이즈의 적분이 시간 상관을 만들며(OU 불필요)
        #     ③ 환경의 매 스텝 클리핑이 사라져 정책 출력이 보존된다.
        #   이 모드에서는 적대자 액터와 크리틱이 μ를 추가 입력으로 받는다
        #   (액터: 자기 상태를 알아야 μ̇를 낼 수 있다 / 크리틱: 비용이 μ에 의존).
        assert adv_action_mode in ("position", "velocity")
        if critic_adv_projection not in ("legacy", "projected"):
            raise ValueError("critic_adv_projection must be legacy/projected")
        self.adv_action_mode = adv_action_mode
        self.critic_adv_projection = critic_adv_projection
        self._vel_mode = (adv_action_mode == "velocity")
        self.critic_loss       = critic_loss
        self.eta_lb            = float(eta_lb)
        self.lb_nu             = float(lb_nu)
        self.lb_eps            = float(lb_eps)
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
        self.actor_anchor_coef = float(actor_anchor_coef)
        self.actor_grad_clip   = float(actor_grad_clip)
        self.actor_residual_scale = float(actor_residual_scale)
        if self.actor_anchor_coef < 0.0 or self.actor_grad_clip < 0.0:
            raise ValueError("actor_anchor_coef and actor_grad_clip must be nonnegative")
        if not 0.0 <= self.actor_residual_scale <= 1.0:
            raise ValueError("actor_residual_scale must be in [0, 1]")
        self.batch_size        = batch_size
        self._total_it         = 0   # 총 학습 스텝 수 (액터 지연 업데이트 판단에 사용)

        # 적대자 축별 한계: numpy(행동 선택용)와 tensor(학습 클램프용) 두 벌 보관.
        self.adv_max_np = np.asarray(adv_max_action, dtype=np.float32)
        assert self.adv_max_np.shape == (adv_dim,), \
            "adv_max_action은 adv_dim 길이의 축별 한계 벡터여야 한다"
        self._adv_max_t = torch.as_tensor(self.adv_max_np).to(self.device)
        if self._vel_mode and not np.allclose(self.adv_max_np, self.adv_max_np[0]):
            raise ValueError("velocity mode requires one common L2 pull_rate on all axes")
        # velocity 모드용 상수: Δt(적분 간격)와 μ의 축별 박스 한계.
        #   adv_max_np는 velocity 모드에서 "μ̇의 한계(rate)"를 뜻하므로,
        #   μ의 박스 한계는 따로 받아야 한다 (mu_box_action).
        self._dt_t      = torch.as_tensor(
            float(dt) if dt is not None else 1.0 / 30.0).to(self.device)
        _box = self.adv_max_np if mu_box is None else np.asarray(mu_box, dtype=np.float32)
        self._adv_box_t = torch.as_tensor(_box).to(self.device)

        # ---- 사용자 액터 (최소화자) — 입력은 "관측 õ" ----
        # 원본 네트워크, 타깃 네트워크(deepcopy), 옵티마이저를 각각 준비.
        self.user_actor        = Actor(obs_dim, user_dim, user_max_action, hidden_dim).to(self.device)
        self.user_actor_target = copy.deepcopy(self.user_actor)
        self.user_actor_anchor = copy.deepcopy(self.user_actor).eval()
        for p in self.user_actor_anchor.parameters():
            p.requires_grad_(False)
        self.user_actor_opt    = optim.Adam(self.user_actor.parameters(), lr=lr_actor)

        # ---- 적대자 액터 (최대화자) — 입력은 "진짜 상태 x" (god-view) ----
        # Actor의 max_action에 축별 한계 벡터를 그대로 넘긴다 (networks.py가 지원).
        # velocity 모드면 적대자 입력에 현재 μ를 덧붙인다 (자기 상태를 알아야 함).
        adv_in_dim = state_dim + (adv_dim if self._vel_mode else 0)
        self.adv_stochastic = bool(adv_stochastic)
        AdvNet = GaussianActor if self.adv_stochastic else Actor
        self.adv_actor        = AdvNet(adv_in_dim, adv_dim, self.adv_max_np, hidden_dim).to(self.device)
        self.adv_actor_target = copy.deepcopy(self.adv_actor)
        self.adv_actor_opt    = optim.Adam(self.adv_actor.parameters(), lr=lr_adv)

        # ---- 엔트로피 온도 α (확률적 적대자 전용, SAC 자동 조정) ----
        #   α는 log 공간에서 최적화한다 (항상 양수 보장 + 스케일 안정).
        #   목표: E[−log π] = −target_entropy. 아래 alpha_loss가 이 등식을 강제한다.
        self.target_entropy = (-float(adv_dim) if adv_target_entropy is None
                               else float(adv_target_entropy))
        if self.adv_stochastic:
            self.log_alpha  = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_opt  = optim.Adam([self.log_alpha], lr=lr_adv)
        else:
            self.log_alpha = self.alpha_opt = None

        # ---- 에피소드 단위 잠재변수 z 와 그 폭 σ_ep ----
        #   행동은 u = m(x,μ) + σ_ep⊙z + σ_step⊙ξ 가 된다.
        #   z 는 에피소드당 한 번만 뽑아 내내 고정 → 적분에서 상쇄되지 않는다.
        #   σ_ep 도 학습한다. 손으로 정하면 "노이즈를 손으로 넣었다"는, 모서리 DR과
        #   같은 비판을 받는다. 붕괴(σ_ep→0)는 자체 엔트로피 목표로 막는다.
        self.adv_episode_z = bool(adv_episode_z)
        # ★목표 엔트로피의 기본값은 SAC 관례(−행동차원)를 쓰면 안 된다.
        #   그 관례는 tanh 를 통과한 "행동" 분포 기준인데, z 는 tanh 이전의
        #   pre-tanh 평균에 더해지는 양이라 스케일이 다르다.
        #   대신 원하는 σ_ep 로부터 역산한다. 목표 σ_ep = 0.5 인 근거:
        #     43스텝 누적에서 z 성분의 표준편차가 평균 성분과 대등해지는 지점이다
        #     (실측: σ_ep=0.5 에서 21.4 vs 평균 21.5). 이보다 작으면 방향을 못 바꾸고,
        #     크면 공격이 무작위 걷기로 퇴화해 ‖μ‖ 가 죽는다.
        _EP_SIGMA_DEFAULT = 0.5
        self.ep_target_entropy = (
            float(adv_ep_target_entropy) if adv_ep_target_entropy is not None
            else adv_dim * (math.log(_EP_SIGMA_DEFAULT)
                            + 0.5 * math.log(2 * math.pi * math.e)))
        if self.adv_episode_z:
            if not self.adv_stochastic:
                raise ValueError("adv_episode_z 는 adv_stochastic 과 함께만 쓸 수 있다 "
                                 "(z 는 GaussianActor 의 평균에 더해진다)")
            # 축별 log σ_ep. 초기 0 → σ_ep=1.0 (충분히 퍼진 상태에서 시작해
            # 엔트로피 목표가 끌어내리게 한다 — 반대 방향보다 안전하다).
            self.log_sigma_ep  = torch.zeros(adv_dim, requires_grad=True, device=self.device)
            self.sigma_ep_opt  = optim.Adam([self.log_sigma_ep], lr=lr_adv)
            self.log_alpha_ep  = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_ep_opt  = optim.Adam([self.log_alpha_ep], lr=lr_adv)
        else:
            self.log_sigma_ep = self.sigma_ep_opt = None
            self.log_alpha_ep = self.alpha_ep_opt = None
        self._z = None          # 현재 에피소드의 z (reset_episode에서 갱신)

        # ---- 쌍둥이 크리틱 ----
        # 입력 차원이 critic_mode에 따라 다르다 (모듈 docstring의 3단 ablation):
        #   "obs"  → õ 스택 52   /   "true" → x 스택 52   /   "both" → concat 104
        critic_in_dim = {
            "obs":  obs_dim,
            "true": state_dim,
            "both": state_dim + obs_dim,
        }[self.critic_mode]
        # velocity 모드면 크리틱 행동 입력이 [μ̇, μ] 두 벌 (옵션 A — μ 정보 보존).
        critic_adv_dim = adv_dim * (2 if self._vel_mode else 1)
        self.critic        = TwinCritic(critic_in_dim, user_dim, critic_adv_dim, hidden_dim,
                                       init_bias=critic_init_bias).to(self.device)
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
              f"twin={self.twin_reduce}  q_attack={self.critic_adv_projection}  "
              f"loss={self.critic_loss}"
              + (f"(η_lb={self.eta_lb}, ν={self.lb_nu})"
                 if self.critic_loss == "logbarrier" else ""))

    # ------------------------------------------------------------------ #
    # 행동 선택
    # ------------------------------------------------------------------ #

    def reset_episode(self):
        """
        새 에피소드의 잠재변수 z ~ N(0, I)를 뽑는다.

        z는 에피소드 내내 고정되어 μ̇의 평균을 σ_ep⊙z 만큼 밀어 놓는다.
        매 스텝 뽑는 노이즈와 달리 적분에서 상쇄되지 않으므로(T배 누적),
        에피소드마다 다른 방향에 커밋하는 혼합전략이 된다.

        select_adv_action이 μ=0을 보면 자동으로 부르지만, 학습 루프에서
        명시적으로 불러도 된다(같은 동작).
        """
        if self.adv_episode_z:
            self._z = torch.randn(self.adv_max_np.shape[0], device=self.device)

    def _ep_bias(self, batch: int = None) -> torch.Tensor:
        """
        평균에 더할 σ_ep⊙z. adv_episode_z가 꺼져 있으면 None.

        batch가 주어지면 그 크기만큼 **새 z를 뽑아** (batch, adv_dim)으로 낸다 —
        학습 갱신용이다. 액터 손실과 TD 타깃 모두 z에 대한 기대값이므로
        새로 뽑는 것이 불편추정이고, 덕분에 z를 리플레이 버퍼에 저장할 필요가 없다.
        batch가 없으면 현재 에피소드의 z를 쓴다 (행동 선택용).
        """
        if not self.adv_episode_z:
            return None
        sig = self.log_sigma_ep.exp()
        if batch is None:
            return sig * self._z
        return sig * torch.randn(batch, sig.shape[0], device=self.device)

    def select_user_action(self, obs: np.ndarray,
                           add_noise: bool = True) -> np.ndarray:
        """
        사용자 행동 선택 — 입력은 반드시 "관측 õ" (배포 조건과 동일).
        학습 시엔 탐험용 가우시안 노이즈를 더한다.
        """
        # (obs_dim,) → (1, obs_dim) 배치 차원 추가 후 텐서로.
        o = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():  # 행동 선택엔 그래디언트 불필요
            a = self._user_policy(o).cpu().numpy()[0]  # 배치 차원 제거해 (user_dim,)
        if add_noise:
            a = a + np.random.normal(0.0, self.sigma, size=a.shape)
        # 노이즈로 범위를 벗어날 수 있으므로 최종적으로 클리핑.
        return np.clip(a, -self.user_max_action, self.user_max_action)

    def _user_policy(self, obs: torch.Tensor, *, target: bool = False) -> torch.Tensor:
        """Validated initializer plus a bounded learned residual."""
        net = self.user_actor_target if target else self.user_actor
        raw = net(obs)
        with torch.no_grad():
            anchor = self.user_actor_anchor(obs)
        return (anchor + self.actor_residual_scale * (raw - anchor)).clamp(
            -self.user_max_action, self.user_max_action)

    def select_adv_action(self, state: np.ndarray,
                          add_noise: bool = True,
                          mu: np.ndarray = None) -> np.ndarray:
        """
        적대자 행동(왜곡 벡터 μ) 선택 — 입력은 "진짜 상태 x" (god-view).

        노이즈는 정규화 스케일 σ에 축별 한계를 곱해 축마다 다르게 들어간다.
        (반환값은 축별 박스만 만족; rate 제약은 환경이 적용하고, 버퍼에는
         환경이 실제 적용한 값(info["mu"])을 저장한다.)
        """
        # velocity 모드: 적대자 입력 = [진짜 상태 x, 현재 μ]. μ 없이 호출하면 0으로 둔다
        # (에피소드 시작 시점처럼 μ=0인 경우와 동일하게 취급).
        inp = np.asarray(state, dtype=np.float32)
        if self._vel_mode:
            m = np.zeros(self.adv_max_np.shape, dtype=np.float32) if mu is None \
                else np.asarray(mu, dtype=np.float32)
            inp = np.concatenate([inp, m])
        s = torch.FloatTensor(inp).unsqueeze(0).to(self.device)

        # ★에피소드 경계 자동 감지 — μ가 0이면 새 에피소드다.
        #   env.reset()이 _mu를 zeros(3)으로 초기화하고, 학습·평가 양쪽 모두
        #   select_adv_action(..., mu=env._mu.copy())로 넘기므로 신뢰할 수 있다.
        #
        #   ■ 왜 명시적 호출이 아니라 자동 감지인가
        #     명시적 reset_episode()만 두면 롤아웃 루프를 전부 고쳐야 한다
        #     (evaluation_matrix.rollout_cell / mu_direction.measure / train_phase2 /
        #      train_best_response …). 이번 작업에서 로더 통합 지점을 두 번 놓쳤고
        #     (load_policy, select_checkpoint), 하나라도 빠지면 z가 안 바뀌어
        #     조용히 잘못된 실험이 된다. 여기서 처리하면 루프를 하나도 안 건드린다.
        #     (에피소드 중간에 μ가 정확히 0으로 돌아오는 것은 사실상 불가능하고,
        #      설령 그래도 z 재샘플은 오류가 아니라 약간의 추가 무작위성일 뿐이다.)
        if self.adv_episode_z:
            if self._z is None or mu is None or not np.any(mu):
                self.reset_episode()

        if self.adv_stochastic:
            # ★확률적 적대자 — add_noise 인자를 무시하고 항상 샘플링한다.
            #   결정론적 액터에서 add_noise=False 는 "탐험 노이즈를 끈다"였지만,
            #   여기서는 무작위성이 탐험 요령이 아니라 **정책 자체**다. 평균만 쓰면
            #   혼합전략이 아닌 다른 정책을 평가하는 것이 되므로 평가에서도 샘플링한다.
            #   σ를 학습하므로 수동 노이즈도 더하지 않는다 (이중 계산 방지).
            #   tanh × 축별 한계라 반환값은 이미 박스 안이다.
            with torch.no_grad():
                a, _ = self.adv_actor(s, bias=self._ep_bias())
            return a.cpu().numpy()[0]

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
              next_state: np.ndarray, next_obs: np.ndarray, done: float,
              adv_mu_prev: np.ndarray = None):
        """
        전이 하나를 리플레이 버퍼에 저장 (학습 루프에서 매 스텝 호출).

        position 모드: adv_action = 실제 적용된 μ (info["mu"])
        velocity 모드: adv_action = 실제 적용된 μ̇ (info["mu_dot"]),
                       adv_mu_prev = 행동 직전의 μ (info["mu_prev"])
        둘 다 "환경 제약을 통과한 실제 값"이어야 한다 — 크리틱은 실제로 가해진
        행동으로 학습해야 하기 때문.
        """
        self.replay_buffer.add(state, obs, user_action, adv_action,
                               cost, next_state, next_obs, done,
                               adv_mu_prev=adv_mu_prev)

    # ------------------------------------------------------------------ #
    # 학습 스텝
    # ------------------------------------------------------------------ #

    def _critic_adv(self, adv_out, mu_prev):
        """
        크리틱의 행동 입력을 만든다.
          position 모드: μ 그대로
          velocity 모드: [실효 μ̇, 다음 μ] (환경과 같은 L2 투영 및 box clip)
            비용이 μ에 의존하므로 μ̇만 주면 크리틱이 비용을 예측할 수 없다.
            μ̇로부터 μ를 계산해 함께 넣으면 논문의 Q(x,u,w)와 같은 정보 조건이 된다.
            (그래디언트가 μ 경로로도 흐르므로 적대자가 "어디로 갈지"를 학습한다.)
        """
        if not self._vel_mode:
            return adv_out
        if self.critic_adv_projection == "legacy":
            # Historical diagnostic: Q sees the requested rate even when the
            # environment's L2 limiter cannot execute it. Keep only to measure
            # the effect of the old mismatch; do not use as the final method.
            mu_next = torch.maximum(
                torch.minimum(mu_prev + adv_out * self._dt_t, self._adv_box_t),
                -self._adv_box_t)
            return torch.cat([adv_out, mu_next], dim=-1)
        executed, mu_next = integrate_velocity_torch(
            mu_prev, adv_out, self._dt_t, self._adv_max_t[0], self._adv_box_t)
        return torch.cat([executed, mu_next], dim=-1)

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
        state, obs, u, mu, cost, next_state, next_obs, done, mu_prev = [
            torch.FloatTensor(x).to(self.device)
            for x in self.replay_buffer.sample(self.batch_size)
        ]
        # ── velocity 모드의 기호 정리 ────────────────────────────────────
        #   mu       = 실제 적용된 μ̇ (행동)
        #   mu_prev  = 행동 직전의 μ (환경 상태)
        #   mu_now   = 이번 스텝에 실제 적용된 μ = clip(mu_prev + μ̇·Δt)
        #              → 비용이 이것에 의존하므로 크리틱에 함께 넣는다(옵션 A).
        #   적대자 액터 입력 = [x, mu_prev] / 다음 스텝 입력 = [x', mu_now]
        if self._vel_mode:
            mu_now = torch.maximum(torch.minimum(mu_prev + mu * self._dt_t,
                                                 self._adv_box_t), -self._adv_box_t)
            adv_in      = torch.cat([state, mu_prev], dim=-1)
            adv_in_next = torch.cat([next_state, mu_now], dim=-1)
            critic_adv  = torch.cat([mu, mu_now], dim=-1)
        else:
            mu_now = mu
            adv_in, adv_in_next = state, next_state
            critic_adv = mu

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
            # 노이즈는 "행동 범위"에 비례 — velocity 모드면 rate 한계 기준이 된다.
            noise_mu = (torch.randn_like(mu) * self.target_noise).clamp(
                -self.target_noise_clip, self.target_noise_clip) * self._adv_max_t

            # ★ 비대칭 핵심 1: 타깃 "사용자" 행동은 다음 "관측 õ'"으로 뽑는다.
            #   (배포 시 정책이 õ만 보고 행동하므로, 타깃도 같은 조건이어야 일관)
            u_tilde = (self._user_policy(next_obs, target=True) + self.br_victim_noise_scale * noise_u).clamp(
                -self.user_max_action, self.user_max_action)
            # 타깃 "적대자" 행동은 다음 "진짜 상태 x'"으로 뽑는다 (god-view 유지).
            # 축별 한계 클램프: torch.clamp의 스칼라 경계 대신
            # maximum(minimum(...)) 조합으로 벡터 경계를 안전하게 처리.
            if self.adv_stochastic:
                # ★확률적 적대자: 타깃 행동을 타깃 정책에서 **샘플**한다.
                #   TD3의 타깃 정책 스무딩(noise_mu)은 적대자 쪽에서 끈다 —
                #   샘플링이 이미 같은 역할을 하므로 이중 적용은 노이즈 과다다.
                #   tanh × 축별 한계라 별도 클램프도 불필요하다.
                #   에피소드 z는 갱신마다 새로 뽑는다 — 타깃도 z에 대한 기대값이므로
                #   불편추정이고, 덕분에 z를 버퍼에 저장할 필요가 없다.
                mu_tilde, logp_next = self.adv_actor_target(
                    adv_in_next, bias=self._ep_bias(adv_in_next.shape[0]))
            else:
                logp_next = None
                mu_tilde = torch.maximum(
                    torch.minimum(self.adv_actor_target(adv_in_next) + noise_mu,
                                  self._adv_max_t),
                    -self._adv_max_t)

            if self._vel_mode:
                critic_adv_next = self._critic_adv(mu_tilde, mu_now)
            else:
                # μ̃ rate clip: 다음 상태의 μ̃는 물리적으로 "이번 스텝 실제 적용된
                # μ에서 pull_rate·Δt 이내"만 가능하다. 무시하면 도달 불가능한
                # 기만에서의 Q를 부트스트랩하게 된다.
                if self.adv_rate_step is not None:
                    delta = mu_tilde - mu
                    norm  = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    scale = (self.adv_rate_step / norm).clamp(max=1.0)
                    mu_tilde = mu + delta * scale
                critic_adv_next = mu_tilde

            # clipped double-Q: 두 타깃 Q 중 하나를 골라 낙관 편향을 억제한다.
            # ★ 비용 최소화에서는 방향이 보상 최대화와 반대다 (twin_reduce 참조):
            #   min → 낮은 Q 생성. 사용자(최소화자)가 낮은 Q에 끌리므로 자기강화
            #         루프가 생겨 비용을 과소추정(낙관)하게 된다.
            #   max → 높은 Q 생성. 사용자가 회피하므로 증폭되지 않는다 (보수적).
            q1_next, q2_next = self.critic_target(critic_in_next, u_tilde, critic_adv_next)
            if self.twin_reduce == "min":
                q_next = torch.min(q1_next, q2_next)
            elif self.twin_reduce == "max":
                q_next = torch.max(q1_next, q2_next)
            else:                      # "none" — 단일 critic (Q1만 사용)
                q_next = q1_next
            if self.adv_stochastic:
                # ★soft minimax — 최대화자(적대자)만 엔트로피 정규화된 제로섬 게임.
                #   최대화자의 소프트 가치는 Q + α·H = Q − α·log π 다.
                #   (최소화자인 사용자는 정규화하지 않는다 — 배포 정책은 결정론적이어야
                #    하고, 우리가 혼합전략을 필요로 하는 쪽은 적대자다.)
                #   크리틱과 액터가 같은 목적함수를 보게 되어 α 자동조정이 안정된다.
                q_next = q_next - self.log_alpha.exp().detach() * logp_next

            # TD 타깃: 즉시 비용 + 할인된 미래가치. done이면 미래항을 0으로 끊음.
            target_q = cost + (1.0 - done) * self.gamma * q_next

        # ★ 비대칭 핵심 2: 크리틱은 (버퍼에 저장된) 실제 적용 행동 u, μ를
        #   진짜 상태(또는 대조군에선 õ) 위에서 채점한다.
        q1, q2 = self.critic(critic_in, u, critic_adv)
        # twin_reduce="none"이면 Q2는 쓰지도 학습하지도 않는다 (단일 critic).
        heads = [q1] if self.twin_reduce == "none" else [q1, q2]

        if self.critic_loss == "mse":
            critic_loss = sum(nn.functional.mse_loss(q, target_q) for q in heads)
        else:
            # ---- log-barrier LP 손실 — 논문 Appendix O(Algorithm 2) 그대로 ----
            #   L = mean[ Q(s,a) + η·h( c + γQ_online(s',π'(s')) − Q(s,a) ) ]
            # 두 가지가 논문 규정대로여야 안정적이다:
            #   ① 제약의 Q'을 ★온라인 critic★으로 계산 (논문 손실식이 Q_θ 하나만 쓴다).
            #      Q와 Q'이 함께 움직여야 "모든 Q를 평행이동"하는 방향에 곡률이 생긴다.
            #      (타깃망을 쓰면 그 방향이 평평해져 Q 절대수준이 표류한다.)
            #   ② h는 경계에서 유한하고 위반 영역 기울기가 ν (_lb_h 참조).
            # 다음 상태의 행동은 타깃 액터로 뽑은 ũ, μ̃를 재사용하되, Q 평가만
            # 온라인망으로 하며 detach하지 않는다 (①의 결합을 만들기 위해).
            q1n_on, q2n_on = self.critic(critic_in_next, u_tilde, critic_adv_next)
            if self.twin_reduce == "none":
                qn_on = q1n_on
            elif self.twin_reduce == "min":
                qn_on = torch.min(q1n_on, q2n_on)
            else:
                qn_on = torch.max(q1n_on, q2n_on)
            backup = cost + (1.0 - done) * self.gamma * qn_on

            critic_loss = 0.0
            viol = []
            for q in heads:
                x = backup - q            # TD 오차. 실행가능 조건: x ≤ 0 (Q ≥ backup)
                critic_loss = critic_loss + (q + self.eta_lb * self._lb_h(x)).mean()
                viol.append((x >= 0).float().mean())
            # 실행불가능(x≥0) 비율 — log-barrier 건강 지표 (로깅용)
            metrics_viol = float(torch.stack(viol).mean())

        self.critic_opt.zero_grad()  # 이전 그래디언트 초기화
        critic_loss.backward()       # 역전파
        self.critic_opt.step()       # 파라미터 갱신

        metrics: Dict[str, float] = {"critic_loss": critic_loss.item(),
                                    "q1": q1.detach().mean().item(),
                                    "target_q": target_q.mean().item()}
        if self.critic_loss == "logbarrier":
            # 실행불가능 비율이 계속 높으면 κ(초기 bias)를 키우거나 ν를 키울 것.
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
            if self.actor_update == "simultaneous" or self.freeze_user:
                # --- 동시 갱신 (논문 Algorithm 1 line 15) ---
                # 한 번의 backward로 두 액터 그래디언트를 같은 (θ,φ)에서 계산.
                if self.freeze_user:
                    with torch.no_grad():
                        u_pred = self._user_policy(obs)
                else:
                    u_pred = self._user_policy(obs)   # 사용자: 관측 õ
                if self.adv_stochastic:
                    # 에피소드 z는 갱신마다 새로 뽑는다 (기대값의 불편추정).
                    mu_pred, logp = self.adv_actor(
                        adv_in, bias=self._ep_bias(adv_in.shape[0]))
                else:
                    mu_pred, logp = self.adv_actor(adv_in), None
                critic_mu_pred = self._critic_adv(mu_pred, mu_prev)
                actor_q_loss = self.critic.q1_only(
                    critic_in, u_pred, critic_mu_pred).mean()
                with torch.no_grad():
                    anchor_u = self.user_actor_anchor(obs)
                actor_anchor_loss = nn.functional.mse_loss(u_pred, anchor_u)
                actor_loss = (actor_q_loss
                              + self.actor_anchor_coef * actor_anchor_loss)
                if self.adv_stochastic:
                    # ★actor_loss 는 "적대자가 최대화하고 싶은 것" 그 자체다.
                    #   아래에서 적대자 그래디언트만 neg_() 로 뒤집으면 Adam이
                    #   하강 대신 상승하므로, 여기 적힌 식을 그대로 최대화한다.
                    #     Q − α·log π = Q + α·H   (H = −log π)
                    #   사용자 그래디언트는 영향 없다 — log π 는 θ에 의존하지 않는다.
                    actor_loss = actor_loss - self._alpha_d() * logp.mean()
                if self.adv_episode_z:
                    # σ_ep 도 같은 방식으로 (Q + α_ep·H_ep) 를 최대화한다.
                    #   Q 항은 σ_ep 를 0으로 밀고(무작위는 적대자에게 손해),
                    #   엔트로피 항이 붙잡는다. ∂Q/∂σ_ep 는 위 bias 를 통해 흐른다.
                    #   H_ep 는 θ·φ 어디에도 의존하지 않으므로 두 액터에 영향 없다.
                    actor_loss = actor_loss + self._alpha_ep_d() * self._ep_entropy()

                if not self.freeze_user:
                    self.user_actor_opt.zero_grad()
                self.adv_actor_opt.zero_grad()
                if self.adv_episode_z:
                    self.sigma_ep_opt.zero_grad()
                actor_loss.backward()
                adv_grad_sq = sum(float((p.grad.detach()**2).sum())
                                  for p in self.adv_actor.parameters()
                                  if p.grad is not None)
                metrics["adv_actor_grad_norm"] = math.sqrt(adv_grad_sq)
                if self._vel_mode:
                    with torch.no_grad():
                        executed, mu_next = integrate_velocity_torch(
                            mu_prev, mu_pred, self._dt_t, self._adv_max_t[0],
                            self._adv_box_t)
                        outward = ((mu_next >= self._adv_box_t-1e-6) & (mu_pred > 0)
                                   | (mu_next <= -self._adv_box_t+1e-6) & (mu_pred < 0))
                        metrics["adv_request_norm"] = float(mu_pred.norm(dim=-1).mean())
                        metrics["adv_projected_rate_norm"] = float(executed.norm(dim=-1).mean())
                        metrics["adv_l2_projection_fraction"] = float(
                            (mu_pred.norm(dim=-1) > self._adv_max_t[0]+1e-6).float().mean())
                        metrics["adv_box_blocked_axis_fraction"] = float(outward.float().mean())
                        metrics["adv_fully_blocked_fraction"] = float(
                            ((executed.norm(dim=-1) < 1e-7)
                             & (mu_pred.norm(dim=-1) > 1e-7)).float().mean())
                if not self.freeze_user:
                    if self.actor_grad_clip > 0.0:
                        grad_norm = nn.utils.clip_grad_norm_(
                            self.user_actor.parameters(), self.actor_grad_clip)
                        metrics["actor_grad_norm"] = float(grad_norm.item())
                    self.user_actor_opt.step()
                # 적대자는 경사 상승 — Adam은 빼는 방향뿐이므로 부호를 뒤집는다.
                for param in self.adv_actor.parameters():
                    if param.grad is not None:
                        param.grad.neg_()
                self.adv_actor_opt.step()
                if self.adv_episode_z and self.log_sigma_ep.grad is not None:
                    # σ_ep 도 적대자의 일부이므로 같은 부호 반전을 적용한다.
                    self.log_sigma_ep.grad.neg_()
                    self.sigma_ep_opt.step()
            else:
                # --- 교대 갱신 (논문 Section 4 primal-dual 이론) ---
                # (1) 적대자를 상수로 두고 사용자를 먼저 갱신 → θ_{k+1}
                with torch.no_grad():
                    mu_fixed = (self.adv_actor(adv_in,
                                               bias=self._ep_bias(adv_in.shape[0]))[0]
                                if self.adv_stochastic else self.adv_actor(adv_in))
                u_pred = self._user_policy(obs)
                actor_q_loss = self.critic.q1_only(
                    critic_in, u_pred, self._critic_adv(mu_fixed, mu_prev)).mean()
                with torch.no_grad():
                    anchor_u = self.user_actor_anchor(obs)
                actor_anchor_loss = nn.functional.mse_loss(u_pred, anchor_u)
                loss_u = actor_q_loss + self.actor_anchor_coef * actor_anchor_loss
                self.user_actor_opt.zero_grad()
                loss_u.backward()
                if self.actor_grad_clip > 0.0:
                    grad_norm = nn.utils.clip_grad_norm_(
                        self.user_actor.parameters(), self.actor_grad_clip)
                    metrics["actor_grad_norm"] = float(grad_norm.item())
                self.user_actor_opt.step()

                # (2) ★갱신된 사용자 θ_{k+1}★ 에 대해 적대자를 갱신.
                #     동시 갱신과 갈리는 유일한 지점이다.
                with torch.no_grad():
                    u_new = self._user_policy(obs)
                if self.adv_stochastic:
                    mu_pred, logp = self.adv_actor(
                        adv_in, bias=self._ep_bias(adv_in.shape[0]))
                else:
                    mu_pred, logp = self.adv_actor(adv_in), None
                loss_a = self.critic.q1_only(
                    critic_in, u_new, self._critic_adv(mu_pred, mu_prev)).mean()
                if self.adv_stochastic:
                    # 적대자는 Q + α·H 를 최대화한다 (동시 경로와 동일한 목적).
                    loss_a = loss_a - self._alpha_d() * logp.mean()
                if self.adv_episode_z:
                    loss_a = loss_a + self._alpha_ep_d() * self._ep_entropy()
                self.adv_actor_opt.zero_grad()
                if self.adv_episode_z:
                    self.sigma_ep_opt.zero_grad()
                (-loss_a).backward()      # 상승 = 부호 반전 후 하강
                adv_grad_sq = sum(float((p.grad.detach()**2).sum())
                                  for p in self.adv_actor.parameters()
                                  if p.grad is not None)
                metrics["adv_actor_grad_norm"] = math.sqrt(adv_grad_sq)
                self.adv_actor_opt.step()
                if self.adv_episode_z and self.log_sigma_ep.grad is not None:
                    self.sigma_ep_opt.step()   # (-loss_a) 로 이미 부호가 뒤집혀 있다
                actor_loss = loss_u       # 로깅용

            # ---- 엔트로피 온도 α 자동 조정 (SAC 표준) ----
            #   alpha_loss = −(log α · (log π + target_entropy))
            #   정지점에서 E[log π] = −target_entropy 가 되어 목표 엔트로피를 맞춘다.
            #   엔트로피가 목표보다 낮으면(log π 가 큼) α가 올라가 더 넓게 퍼지게 밀고,
            #   높으면 α가 내려간다. σ 붕괴를 막는 장치가 이것이다.
            if self.adv_stochastic and logp is not None:
                alpha_loss = -(self.log_alpha
                               * (logp.detach() + self.target_entropy)).mean()
                self.alpha_opt.zero_grad()
                alpha_loss.backward()
                self.alpha_opt.step()
                # ★검증의 핵심 지표 — σ가 0으로 붕괴하면 엔트로피가 급락한다.
                metrics["adv_entropy"] = float(-logp.mean().item())
                metrics["alpha"]       = float(self.log_alpha.exp().item())

            # ---- 에피소드 z 의 온도 α_ep 자동 조정 (같은 규약) ----
            if self.adv_episode_z:
                H_ep = self._ep_entropy().detach()
                alpha_ep_loss = -(self.log_alpha_ep
                                  * (self.ep_target_entropy - H_ep)).mean()
                self.alpha_ep_opt.zero_grad()
                alpha_ep_loss.backward()
                self.alpha_ep_opt.step()
                # ★σ_ep 가 0으로 가면 z 가 무력해져 방향 혼합이 사라진다.
                metrics["adv_sigma_ep"] = float(self.log_sigma_ep.exp().mean().item())
                metrics["adv_ep_entropy"] = float(H_ep.item())
                metrics["alpha_ep"] = float(self.log_alpha_ep.exp().item())
                # ★tanh 포화율 — 적대자가 평균을 키워 tanh 를 포화시키면 z 가 묻힌다.
                #   |μ̇| 가 한계의 95% 이상인 비율. 높으면 z 를 더해도 출력이 안 변한다.
                with torch.no_grad():
                    sat = (mu_pred.abs() >= 0.95 * self._adv_max_t).float().mean()
                metrics["adv_tanh_sat"] = float(sat.item())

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
            if not self.freeze_user:
                metrics["actor_q_loss"] = actor_q_loss.item()
                metrics["actor_anchor_loss"] = actor_anchor_loss.item()

        return metrics

    # ------------------------------------------------------------------ #
    # 유틸리티
    # ------------------------------------------------------------------ #

    def _lb_h(self, x: torch.Tensor) -> torch.Tensor:
        """
        논문(Lee, Yang & Park 2026) Appendix N·O가 규정하는 배리어 대체함수 h.

            h(x) = −ln(ε − x)   if x <  0   (실행가능 — TD 오차가 음수)
                   ν · x        if x ≥ 0   (실행불가능 — 큰 기울기 ν로 강제 복귀)

        x 는 TD 오차 c + γQ' − Q 이고, LP 제약 Q ≥ c + γQ' 는 x ≤ 0 과 같다.

        순수 −ln(−x)와 다른 두 가지가 중요하다:
          · ε 만큼 안쪽으로 밀어 넣어(−ln(ε−x)) 경계에서 값이 −ln(ε)로 "유한"하다.
            → 무한 기울기가 없어 미니배치 표본추출로 제약을 벗어나도 폭발하지 않는다.
          · 실행불가능 영역의 기울기를 ε과 분리된 별도 파라미터 ν로 준다.
            (우리 초기 구현은 기울기를 1/ε에 묶어 두어, 위반율이 ε/η로 자기조직화한
             뒤 평균 기울기가 0이 되며 Q 절대수준이 표류·발산했다 — 2026-08-03 진단.)

        (torch.where는 양쪽 가지를 모두 계산하므로 로그 인자를 clamp해 NaN을 막는다.)
        """
        eps = self.lb_eps
        safe = (eps - x).clamp(min=eps * 1e-3)        # 로그 인자 보호
        return torch.where(x < 0.0,
                           -torch.log(safe),
                           self.lb_nu * x)

    def _alpha_d(self) -> torch.Tensor:
        """현재 α (그래디언트 차단). 확률적 적대자가 아니면 호출되지 않는다."""
        return self.log_alpha.exp().detach()

    def _alpha_ep_d(self) -> torch.Tensor:
        """에피소드 z 의 온도 α_ep (그래디언트 차단)."""
        return self.log_alpha_ep.exp().detach()

    def _ep_entropy(self) -> torch.Tensor:
        """
        z 성분 N(0, σ_ep²) 의 미분엔트로피.  H = Σ_i [ log σ_i + ½log(2πe) ].

        상수 ½log(2πe)=1.4189 를 포함해야 목표 엔트로피가 절대적 의미를 갖는다
        (빼면 목표값이 차원 수만큼 어긋난다).
        """
        return self.log_sigma_ep.sum() + 0.5 * math.log(2 * math.pi * math.e) \
            * self.log_sigma_ep.shape[0]

    def _soft_update(self, net: nn.Module, target: nn.Module):
        """
        타깃 파라미터를 원본 쪽으로 조금씩 이동:
            target ← tau * net + (1 - tau) * target
        tau가 작을수록(0.005) 타깃이 천천히 따라와 학습이 안정된다.
        """
        for p, tp in zip(net.parameters(), target.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)

    def warmstart_user(self, phase1_ckpt_path: str, n_frames: int = None):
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
        if "user_actor" in ckpt:
            sd = ckpt["user_actor"]
        elif "actor" in ckpt:
            sd = ckpt["actor"]
        else:
            raise KeyError(f"'{phase1_ckpt_path}'에 user_actor/actor 키가 없음")
        note = ""
        try:
            self.user_actor.load_state_dict(sd)
        except RuntimeError:
            # ★센서 모드에서 프레임이 13 → 17 차원이 되어(μ̂ 3 + ρ 1 이 **뒤에** 붙는다)
            #   Phase 1 액터(52 = 4×13)를 그대로 못 넣는다. 프레임 단위로 0 을 채운다.
            sd = self._extend_actor_input(sd, n_frames)
            self.user_actor.load_state_dict(sd)
            note = "  (입력 차원 확장: 새 센서 채널을 0 으로 채움)"
        # 타깃도 동일 가중치로 시작 (soft update로 서서히 갈라지는 TD3 관례 유지).
        self.user_actor_target.load_state_dict(sd)
        self.user_actor_anchor.load_state_dict(sd)
        print(f"[RDDPGAsym] Warm-start: 공통 사용자 액터 로드 "
              f"← {phase1_ckpt_path}{note}")

    def warmstart_critic(self, ckpt_path: str):
        """Load a clean critic and zero-initialize new adversary columns."""
        ckpt = torch.load(ckpt_path, map_location=self.device)
        if "critic" not in ckpt:
            raise KeyError(f"'{ckpt_path}'에 critic 키가 없음")

        def extended(source):
            target = self.critic.state_dict()
            out = {}
            for key, dst in target.items():
                if key not in source:
                    raise KeyError(f"warm-start critic에 {key!r} 키가 없음")
                src = source[key]
                if src.shape == dst.shape:
                    out[key] = src
                elif (key in ("q1.0.weight", "q2.0.weight")
                      and src.ndim == 2 and dst.ndim == 2
                      and src.shape[0] == dst.shape[0]
                      and src.shape[1] < dst.shape[1]):
                    value = torch.zeros_like(dst)
                    value[:, :src.shape[1]] = src
                    out[key] = value
                else:
                    raise ValueError(
                        f"warm-start critic shape mismatch {key}: "
                        f"{tuple(src.shape)} -> {tuple(dst.shape)}")
            return out

        self.critic.load_state_dict(extended(ckpt["critic"]))
        source_target = ckpt.get("critic_target", ckpt["critic"])
        self.critic_target.load_state_dict(extended(source_target))
        print(f"[RDDPGAsym] Warm-start: critic 로드(새 적대자 열=0) ← {ckpt_path}")

    def _extend_actor_input(self, sd: dict, n_frames: int = None) -> dict:
        """프레임 단위로 입력 차원이 늘어난 액터 가중치를 0 으로 채워 확장한다.

        ■ 왜 필요한가
            센서 모드에서 상태 프레임이 13 → 17 차원이 되었다 (μ̂ 3 칸과 ρ 1 칸이
            프레임 **뒤에** 붙는다). 관측은 4프레임 스택이므로 52 → 68 이다.
            Phase 1 액터는 52 차원 입력이라 그대로 load 하면 형상 오류가 난다.
            그런데 warm-start 는 "hover 는 이미 아는" 정책에서 출발하려는 것이므로,
            새 채널을 **무시하는** 초기화가 정확히 원하는 것이다.

        ■ 무엇을 보장하나
            각 프레임의 앞 13 칸에 옛 가중치를 놓고 새 4 칸을 0 으로 둔다.
            → warm-start 직후 정책은 **옛 정책과 비트 단위로 같은 출력**을 낸다
              (새 채널의 기여가 정확히 0). 이후 학습이 새 채널 사용법을 배운다.

        ■ n_frames 를 왜 받나
            (52, 68) 만으로는 프레임 수를 유일하게 정할 수 없다. 호출부(train_phase2)
            가 env._n_frames 를 넘긴다. 안 넘기면 4 로 가정하고 정합성을 검사한다.
        """
        import torch as _t
        KEY = "net.0.weight"
        if KEY not in sd:
            raise KeyError(f"warm-start: 첫 층 키 '{KEY}' 가 없다 — "
                           f"체크포인트 구조가 다르다: {sorted(sd)[:6]}")
        old = sd[KEY]
        new_shape = self.user_actor.net[0].weight.shape
        if old.shape[0] != new_shape[0]:
            raise ValueError(f"warm-start: 은닉 폭이 다르다 "
                             f"({old.shape[0]} vs {new_shape[0]}) — 확장으로 못 맞춘다")
        nf = 4 if n_frames is None else int(n_frames)
        od, nd = int(old.shape[1]), int(new_shape[1])
        if od % nf or nd % nf:
            raise ValueError(f"warm-start: 입력 차원이 프레임 수로 나눠지지 않는다 "
                             f"(옛 {od}, 새 {nd}, 프레임 {nf})")
        ofd, nfd = od // nf, nd // nf
        if nfd < ofd:
            raise ValueError(f"warm-start: 새 프레임 차원({nfd})이 옛 것({ofd})보다 "
                             f"작다 — 축소는 지원하지 않는다")
        if nfd == ofd:
            raise ValueError("warm-start: 차원이 같은데 load 가 실패했다 — "
                             "형상 외의 불일치다(키 이름 등)")
        W = _t.zeros(new_shape, dtype=old.dtype, device=old.device)
        for i in range(nf):
            W[:, i * nfd:i * nfd + ofd] = old[:, i * ofd:(i + 1) * ofd]
        out = dict(sd)
        out[KEY] = W
        print(f"[RDDPGAsym] 액터 입력 확장: {od} → {nd} "
              f"(프레임 {nf}개, {ofd} → {nfd}, 새 {nfd - ofd}칸은 0)")
        return out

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

    @staticmethod
    def ckpt_adv_stochastic(ckpt: dict) -> bool:
        """
        체크포인트에서 적대자가 확률적(가우시안)인지 알아낸다 (평가 스크립트 공용).

        - 신 체크포인트: "adv_stochastic" bool 이 그대로 있음.
        - 구 체크포인트: 필드가 없으므로 적대자 액터의 마지막 층 출력 차원으로
          추론한다. GaussianActor 는 (평균, log σ)를 함께 내므로 2×adv_dim 이고,
          결정론적 Actor 는 adv_dim 이다. adv_dim 은 3으로 고정이므로 6이면 확률적.
        """
        if "adv_stochastic" in ckpt:
            return bool(ckpt["adv_stochastic"])
        sd = ckpt.get("adv_actor", {})
        # net.4 가 마지막 Linear (Sequential: 0 Linear,1 ReLU,2 Linear,3 ReLU,4 Linear)
        w = sd.get("net.4.weight")
        return bool(w is not None and w.shape[0] == 6)

    @staticmethod
    def ckpt_adv_episode_z(ckpt: dict) -> bool:
        """
        체크포인트에서 에피소드 단위 잠재변수 z 를 쓰는지 알아낸다.

        구 체크포인트에는 필드가 없으므로 False. z 는 네트워크 구조를 바꾸지
        않지만(평균에 더할 뿐) σ_ep 를 복원해야 같은 정책이 되므로 필요하다.
        """
        return bool(ckpt.get("adv_episode_z", False))

    @staticmethod
    def ckpt_adv_action_mode(ckpt: dict) -> str:
        """
        체크포인트에서 adv_action_mode를 알아낸다 (평가 스크립트 공용).

        - 신 체크포인트: "adv_action_mode" 문자열이 그대로 있음.
        - 구 체크포인트: 필드가 없으므로 적대자 액터의 입력 차원으로 추론한다.
          velocity 모드는 입력이 [x, μ]라 state_dim + adv_dim,
          position 모드는 x 하나뿐이라 state_dim이다.
        """
        if "adv_action_mode" in ckpt:
            return str(ckpt["adv_action_mode"])
        w         = ckpt["adv_actor"]["net.0.weight"]            # (hidden, adv_in)
        out_dim   = ckpt["adv_actor"]["net.4.weight"].shape[0]   # 출력 차원
        # 확률적(GaussianActor)이면 마지막 층이 (평균, log σ) 두 벌이라 2×adv_dim 이다.
        adv_dim   = out_dim // 2 if RDDPGAsym.ckpt_adv_stochastic(ckpt) else out_dim
        state_dim = ckpt["user_actor"]["net.0.weight"].shape[1]  # õ 차원 = x 차원
        return "velocity" if w.shape[1] == state_dim + adv_dim else "position"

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
        self.user_actor_anchor.load_state_dict(weights)
        print(f"[RDDPGAsym] 피해자 정책 로드(동결 대상) ← {ckpt_path}")

    def save(self, path: str):
        """6개 네트워크 가중치 + 학습 스텝 수 + critic_mode를 체크포인트로 저장."""
        torch.save({
            "action_semantics": ACTION_SEMANTICS if self._vel_mode else "position_legacy",
            "user_actor":        self.user_actor.state_dict(),
            "user_actor_anchor": self.user_actor_anchor.state_dict(),
            "adv_actor":         self.adv_actor.state_dict(),
            "critic":            self.critic.state_dict(),
            "user_actor_target": self.user_actor_target.state_dict(),
            "adv_actor_target":  self.adv_actor_target.state_dict(),
            "critic_target":     self.critic_target.state_dict(),
            "total_it":          self._total_it,
            "actor_anchor_coef": self.actor_anchor_coef,
            "actor_grad_clip":   self.actor_grad_clip,
            "actor_residual_scale": self.actor_residual_scale,
            # 평가 스크립트가 (a)/(b)/(c) 체크포인트를 구분·검증할 수 있게 기록.
            "critic_mode":       self.critic_mode,
            # 적대자 행동의 의미 — 로드 시 네트워크 차원이 달라지므로 필수.
            "adv_action_mode":   self.adv_action_mode,
            "critic_adv_projection": self.critic_adv_projection,
            # 학습 설정 출처 기록 (평가엔 영향 없지만 추적·재현용).
            "twin_reduce":       self.twin_reduce,
            "critic_loss":       self.critic_loss,
            "eta_lb":            self.eta_lb,
            "lb_nu":             self.lb_nu,
            # 적대자 정책의 종류 — 로드 시 네트워크 출력 차원이 달라지므로 필수.
            "adv_stochastic":    self.adv_stochastic,
            "adv_target_entropy": self.target_entropy,
            "log_alpha":         (None if self.log_alpha is None
                                  else float(self.log_alpha.item())),
            # 에피소드 단위 잠재변수 z — σ_ep 가 없으면 정책을 복원할 수 없다.
            "adv_episode_z":     self.adv_episode_z,
            "adv_ep_target_entropy": self.ep_target_entropy,
            "log_sigma_ep":      (None if self.log_sigma_ep is None
                                  else self.log_sigma_ep.detach().cpu().tolist()),
            "log_alpha_ep":      (None if self.log_alpha_ep is None
                                  else float(self.log_alpha_ep.item())),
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
        self.user_actor_anchor.load_state_dict(
            ckpt.get("user_actor_anchor", ckpt["user_actor"]))
        self.actor_residual_scale = float(
            ckpt.get("actor_residual_scale", self.actor_residual_scale))
        self.adv_actor.load_state_dict(ckpt["adv_actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.user_actor_target.load_state_dict(ckpt["user_actor_target"])
        self.adv_actor_target.load_state_dict(ckpt["adv_actor_target"])
        # 엔트로피 온도 복원 (이어학습 시 α를 0부터 다시 찾지 않도록).
        if self.adv_stochastic and ckpt.get("log_alpha") is not None:
            with torch.no_grad():
                self.log_alpha.fill_(float(ckpt["log_alpha"]))
        # ★σ_ep 복원 — 이것이 없으면 z 가 무의미해져 평가가 다른 정책을 재는 것이 된다.
        if self.adv_episode_z and ckpt.get("log_sigma_ep") is not None:
            with torch.no_grad():
                self.log_sigma_ep.copy_(
                    torch.as_tensor(ckpt["log_sigma_ep"], dtype=torch.float32,
                                    device=self.device))
                if ckpt.get("log_alpha_ep") is not None:
                    self.log_alpha_ep.fill_(float(ckpt["log_alpha_ep"]))
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self._total_it = ckpt.get("total_it", 0)
        print(f"[RDDPGAsym] Loaded checkpoint ← {path}  (it={self._total_it})")
