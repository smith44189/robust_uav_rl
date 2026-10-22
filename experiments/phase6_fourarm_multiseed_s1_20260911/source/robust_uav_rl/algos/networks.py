"""
RDDPG용 액터(Actor)·크리틱(Critic) 신경망 정의.

구조는 TD3 관례(3층 MLP, ReLU 활성화)를 따른다.
논문은 은닉층 크기를 명시하지 않으므로 TD3 기본값인 256을 사용한다.
"""

import torch
import torch.nn as nn


class Actor(nn.Module):
    """
    결정론적(deterministic) 정책 네트워크:  상태 → 행동.

    출력에 tanh를 씌운 뒤 max_action을 곱하므로, 행동은 항상
    [-max_action, max_action] 범위 안에 놓인다.
    (사용자 액터는 max_action=1.0, 적대자 액터는 max_action=adv_max로 생성된다.)

    max_action은 스칼라 또는 축별 배열 둘 다 받는다.
        - 스칼라 (Phase 1): 모든 축이 같은 범위. 예) 사용자 1.0, force 적대자 0.1
        - 배열   (Phase 2): 축마다 다른 범위. 예) 위치왜곡 μ의 [1.0, 1.0, 0.3]
          (수평 왜곡은 ±1.0 m, 수직 왜곡은 ±0.3 m — JammingDroneEnv의 물리 제약)
    """

    def __init__(self, state_dim: int, action_dim: int,
                 max_action, hidden_dim: int = 256):
        super().__init__()
        self.max_action = max_action   # 출력 스케일 원본 보관 (스칼라 또는 배열)
        # 텐서 버전을 버퍼로 등록 → .to(device) 시 자동으로 함께 이동하고,
        # forward에서 브로드캐스팅으로 스칼라/배열 모두 동일하게 처리된다.
        # persistent=False: state_dict에 포함하지 않아 Phase 1 체크포인트
        # (이 버퍼가 없던 시절 저장본)를 그대로 load할 수 있게 호환 유지.
        self.register_buffer(
            "_max_action_t",
            torch.as_tensor(max_action, dtype=torch.float32),
            persistent=False,
        )

        # 상태 → 은닉(256) → 은닉(256) → 행동차원, 마지막에 tanh로 [-1,1] 압축.
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim), nn.Tanh(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # tanh 출력([-1,1])에 max_action을 곱해 실제 행동 범위로 확장.
        # (_max_action_t가 배열이면 축별로 다른 스케일이 브로드캐스팅 적용됨)
        return self._max_action_t * self.net(state)


class GaussianActor(nn.Module):
    """
    확률적(stochastic) 정책 네트워크:  상태 → 행동의 "분포".  SAC 방식.

    ■ 왜 필요한가 (2026-08-26 추가)
        제로섬 게임은 일반적으로 순수전략 균형이 없다. 그런데 결정론적 정책
        (위 Actor)은 상태마다 행동 하나만 낼 수 있어 혼합전략을 표현하지 못한다.
        실측: 학습된 적대자가 8개 박스 모서리 중 하나로 붕괴한다
        (집중도 η=2에서 0.710, η=0에서 0.894, 완전균등이면 0.125).
        η를 없애도 붕괴가 그대로였으므로 원인은 H∞ 항이 아니라 결정론성이다.

        모서리 DR 은 이 혼합전략을 손으로 만들어 준 것이고, 이 클래스는 그것을
        학습되게 한다.

    ■ 구조
        net → (평균 μ_a, log σ) 를 함께 출력. 행동은
            u ~ N(μ_a, σ²) → a = tanh(u) × max_action
        재매개화(reparameterization)로 샘플링하므로 그래디언트가 통과한다.

        log_prob 에는 tanh 와 max_action 스케일의 야코비안 보정이 들어간다:
            log π(a) = log N(u) − Σ log( max_action · (1 − tanh²u) + ε )
        이 보정을 빼먹으면 엔트로피 목표가 어긋나 α 자동조정이 망가진다.

    ■ 평가 시에도 샘플링한다 (중요)
        결정론적 Actor 에서 add_noise=False 는 "탐험 노이즈를 끈다"는 뜻이었다.
        여기서는 무작위성이 탐험 요령이 아니라 **정책 자체**다. 평균만 쓰면
        혼합전략이 아닌 다른 정책을 평가하는 것이 되므로, 기본은 샘플링이다.
        (deterministic=True 는 진단용으로만 쓸 것.)
    """

    LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0   # σ ∈ [0.0067, 7.4] — SAC 관례

    def __init__(self, state_dim: int, action_dim: int,
                 max_action, hidden_dim: int = 256):
        super().__init__()
        self.action_dim = action_dim
        self.max_action = max_action
        self.register_buffer(
            "_max_action_t",
            torch.as_tensor(max_action, dtype=torch.float32),
            persistent=False,
        )
        # 마지막 층이 평균과 log σ 를 함께 낸다 (출력 2×action_dim).
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 2 * action_dim),
        )

    def forward(self, state: torch.Tensor, deterministic: bool = False,
                bias: torch.Tensor = None):
        """
        반환: (행동, log π(행동))
        deterministic=True 면 평균을 쓰고 log_prob 은 None (진단용).

        bias : 평균에 더할 항. 에피소드 단위 잠재변수 σ_ep⊙z 를 넣는 자리다
               (2026-08-27 추가). 평균만 옮기므로 log_prob 계산식은 그대로다 —
               이동한 평균 기준의 정규분포에서 뽑고 그 밀도를 재기 때문이다.

               ■ 왜 네트워크 입력이 아니라 가산인가
                 z 를 입력으로 주면 적대자가 z 를 무시하도록 학습할 수 있다
                 (최대화자에게 다양성 유지 유인이 없다 — σ 붕괴와 같은 이유).
                 평균에 직접 더하면 구조적으로 무시할 수 없다.
        """
        mean, log_std = self.net(state).chunk(2, dim=-1)
        if bias is not None:
            mean = mean + bias
        log_std = log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)

        if deterministic:
            return self._max_action_t * torch.tanh(mean), None

        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        u = normal.rsample()                       # 재매개화 — 그래디언트 통과
        t = torch.tanh(u)
        action = self._max_action_t * t

        # tanh + 스케일 야코비안 보정. 1 − tanh²u 가 0에 붙을 때를 대비해 ε.
        log_prob = normal.log_prob(u) - torch.log(
            self._max_action_t * (1.0 - t.pow(2)) + 1e-6)
        return action, log_prob.sum(dim=-1, keepdim=True)

    def entropy_estimate(self, state: torch.Tensor) -> torch.Tensor:
        """샘플 1개 기반 엔트로피 추정 −log π(a). 로깅용."""
        _, log_prob = self.forward(state)
        return -log_prob


class TwinCritic(nn.Module):
    """
    쌍둥이 Q 네트워크: Q(s, u, w)를 두 개 둔다.

    입력은 [상태, 사용자행동, 적대자행동]을 이어 붙인 벡터.
    두 Q 헤드는 가중치를 공유하지 않으며, TD3의 clipped double-Q 타깃
    (두 Q 중 작은 값 사용)을 계산하기 위해 쌍으로 둔다. 이는 Q값 과대추정을
    완화하는 TD3의 핵심 기법이다.
    """

    def __init__(self, state_dim: int, user_dim: int, adv_dim: int,
                 hidden_dim: int = 256, init_bias: float = None):
        """
        init_bias : 출력층 bias를 이 값(κ)으로 초기화하고 출력층 가중치를 0으로 둔다
                    → 학습 시작 시 Q ≡ κ (상수 함수).
                    log-barrier LP에 필요한 "strictly feasible 초기해"를 만드는 장치로,
                    논문(Lee, Yang & Park 2026) Algorithm 1·2가 명시하는 초기화다:
                    "a candidate strictly feasible solution takes the form κ·1 with
                     large κ … one may set all weights to zero while retaining only
                     a constant bias term."
                    비용 설정에서 필요한 크기는 제약 Q > c + γQ' 로부터
                    κ(1−γ) > c  →  κ > c_max/(1−γ) (추락 전이는 부트스트랩이 없어
                    κ > ζ 만 있으면 된다). None이면 표준 초기화(Q≈0).
        """
        super().__init__()
        # 입력 차원 = 상태 + 사용자행동 + 적대자행동 (Q는 두 행동 모두에 의존).
        inp = state_dim + user_dim + adv_dim

        # 첫 번째 Q 네트워크.
        self.q1 = nn.Sequential(
            nn.Linear(inp, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),   # 스칼라 Q값 출력
        )
        # 두 번째 Q 네트워크 (구조는 같지만 독립적으로 학습됨).
        self.q2 = nn.Sequential(
            nn.Linear(inp, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # log-barrier용 strictly feasible 초기화: 출력층 가중치를 0으로, bias를 κ로.
        # → 입력과 무관하게 Q ≡ κ 인 상수 함수에서 출발한다 (논문 Algorithm 1·2).
        if init_bias is not None:
            for head in (self.q1, self.q2):
                last = head[-1]                      # 마지막 Linear (출력층)
                nn.init.zeros_(last.weight)
                nn.init.constant_(last.bias, float(init_bias))

    def forward(self, state: torch.Tensor,
                user_action: torch.Tensor,
                adv_action: torch.Tensor):
        """두 Q값 (Q1, Q2)를 함께 반환. 크리틱 학습(타깃 계산)에 사용."""
        # dim=-1: 마지막 축(특징 차원)을 따라 이어 붙임 → (batch, inp).
        x = torch.cat([state, user_action, adv_action], dim=-1)
        return self.q1(x), self.q2(x)

    def q1_only(self, state: torch.Tensor,
                user_action: torch.Tensor,
                adv_action: torch.Tensor) -> torch.Tensor:
        """
        Q1만 반환. 액터 손실 계산에 사용한다.
        (TD3 관례상 정책 업데이트는 하나의 크리틱 Q1만으로 수행한다.)
        """
        x = torch.cat([state, user_action, adv_action], dim=-1)
        return self.q1(x)
