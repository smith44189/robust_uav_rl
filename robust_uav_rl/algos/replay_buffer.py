"""
RDDPG용 균일 샘플링(uniform) 경험 리플레이 버퍼.

두 종류의 버퍼를 제공한다:

1) ReplayBuffer (Phase 1, MDP용)
   전이: (state, user_action, adv_action, cost, next_state, done)

2) AsymmetricReplayBuffer (Phase 2, privileged POMDP용)
   전이: (state, obs, user_action, adv_action, cost, next_state, next_obs, done)
   진짜 상태 x(크리틱용)와 관측 õ(액터용)를 "둘 다" 저장한다
   (Phase2 수행계획서 Section 3의 비대칭 스키마).

공통 설계:
- off-policy 학습이므로 과거 경험을 저장해 두었다가 무작위로 미니배치를 뽑아 재사용.
- 넘파이 배열을 미리 할당해 순환(circular) 버퍼로 운용 → 메모리 재할당 없이 빠름.
"""

import numpy as np


class ReplayBuffer:
    def __init__(self, state_dim: int, user_dim: int, adv_dim: int,
                 max_size: int = int(1e6)):
        self.max_size = max_size
        self.ptr  = 0   # 다음에 쓸 위치(순환 인덱스)
        self.size = 0   # 현재 저장된 전이 개수 (최대 max_size)

        # 각 항목을 고정 크기 배열로 미리 할당 (float32로 메모리 절약).
        self.state       = np.zeros((max_size, state_dim), dtype=np.float32)
        self.next_state  = np.zeros((max_size, state_dim), dtype=np.float32)
        self.user_action = np.zeros((max_size, user_dim),  dtype=np.float32)
        self.adv_action  = np.zeros((max_size, adv_dim),   dtype=np.float32)
        self.cost        = np.zeros((max_size, 1),          dtype=np.float32)
        # done: 에피소드 종료 플래그. 타깃 계산 시 (1-done)로 미래가치를 끊는 데 사용.
        self.done        = np.zeros((max_size, 1),          dtype=np.float32)

    def add(self, state: np.ndarray, user_action: np.ndarray,
            adv_action: np.ndarray, cost: float,
            next_state: np.ndarray, done: float):
        """전이 하나를 현재 ptr 위치에 저장."""
        self.state[self.ptr]       = state
        self.next_state[self.ptr]  = next_state
        self.user_action[self.ptr] = user_action
        self.adv_action[self.ptr]  = adv_action
        self.cost[self.ptr]        = cost
        self.done[self.ptr]        = done

        # ptr을 한 칸 전진시키되, 끝에 도달하면 0으로 되돌아가 오래된 것부터 덮어씀.
        self.ptr  = (self.ptr + 1) % self.max_size
        # size는 max_size에 도달할 때까지만 증가.
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int):
        """저장된 전이 중 batch_size개를 (중복 허용) 무작위로 뽑아 반환."""
        # 0 ~ size-1 사이 무작위 인덱스. (아직 안 채워진 뒤쪽은 뽑지 않음)
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.state[idx],
            self.user_action[idx],
            self.adv_action[idx],
            self.cost[idx],
            self.next_state[idx],
            self.done[idx],
        )

    def __len__(self) -> int:
        """len(buffer) → 현재 저장된 전이 개수. (배치 크기 충족 여부 판단에 사용)"""
        return self.size


class AsymmetricReplayBuffer:
    """
    Phase 2 비대칭(asymmetric) 리플레이 버퍼.

    ReplayBuffer와의 차이: 진짜 상태 x 옆에 관측 õ 칸을 추가로 둔다.
        x, x'  : 진짜 상태 (privileged)  → 크리틱 입력·크리틱 타깃용
        õ, õ'  : 관측 (deployable)  → 액터 입력·타깃 액터(ũ=π'(õ')) 용
    같은 시점의 x와 õ는 반드시 쌍으로 저장되어야 한다
    (크리틱이 "액터가 그때 õ를 보고 낸 행동"을 진짜 x 위에서 채점하는 구조이므로).

    저장하는 adv_action(μ)은 네트워크 출력이 아니라 "환경 제약(크기·rate clip)을
    통과해 실제 적용된 값"이어야 한다 — 크리틱은 실제 가해진 행동으로 학습한다.
    """

    def __init__(self, state_dim: int, obs_dim: int, user_dim: int,
                 adv_dim: int, max_size: int = int(1e6)):
        self.max_size = max_size
        self.ptr  = 0   # 다음에 쓸 위치(순환 인덱스)
        self.size = 0   # 현재 저장된 전이 개수 (최대 max_size)

        # 각 항목을 고정 크기 배열로 미리 할당 (float32로 메모리 절약).
        self.state       = np.zeros((max_size, state_dim), dtype=np.float32)  # 진짜 x
        self.obs         = np.zeros((max_size, obs_dim),   dtype=np.float32)  # 관측 õ
        self.next_state  = np.zeros((max_size, state_dim), dtype=np.float32)  # 진짜 x'
        self.next_obs    = np.zeros((max_size, obs_dim),   dtype=np.float32)  # 관측 õ'
        self.user_action = np.zeros((max_size, user_dim),  dtype=np.float32)
        self.adv_action  = np.zeros((max_size, adv_dim),   dtype=np.float32)  # 실제 적용 μ (또는 μ̇)
        # ★적대자가 행동을 고를 때의 μ (velocity 모드용). 두 곳에 쓰인다:
        #   ① 적대자 액터 입력 — μ̇를 내려면 자기가 지금 어디 있는지 알아야 한다
        #      (rate/박스 제약이 μ에 의존하므로, μ를 상태에 넣어야 마르코프성 회복)
        #   ② 크리틱 입력 — 비용은 μ에 의존하는데 행동이 μ̇면 μ를 따로 줘야 한다
        #      (옵션 A: 논문 Q(x,u,w)의 w에 해당하는 정보를 보존)
        #   position 모드에서는 쓰이지 않는다.
        self.adv_mu_prev = np.zeros((max_size, adv_dim),   dtype=np.float32)
        self.cost        = np.zeros((max_size, 1),          dtype=np.float32)
        # done: 에피소드 종료 플래그. 타깃 계산 시 (1-done)로 미래가치를 끊는 데 사용.
        self.done        = np.zeros((max_size, 1),          dtype=np.float32)

    def add(self, state: np.ndarray, obs: np.ndarray,
            user_action: np.ndarray, adv_action: np.ndarray, cost: float,
            next_state: np.ndarray, next_obs: np.ndarray, done: float,
            adv_mu_prev: np.ndarray = None):
        """전이 하나를 현재 ptr 위치에 저장. (x와 õ 쌍 정렬이 생명)"""
        if adv_mu_prev is not None:
            self.adv_mu_prev[self.ptr] = adv_mu_prev
        self.state[self.ptr]       = state
        self.obs[self.ptr]         = obs
        self.next_state[self.ptr]  = next_state
        self.next_obs[self.ptr]    = next_obs
        self.user_action[self.ptr] = user_action
        self.adv_action[self.ptr]  = adv_action
        self.cost[self.ptr]        = cost
        self.done[self.ptr]        = done

        # ptr을 한 칸 전진시키되, 끝에 도달하면 0으로 되돌아가 오래된 것부터 덮어씀.
        self.ptr  = (self.ptr + 1) % self.max_size
        # size는 max_size에 도달할 때까지만 증가.
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int):
        """저장된 전이 중 batch_size개를 (중복 허용) 무작위로 뽑아 반환."""
        # 0 ~ size-1 사이 무작위 인덱스. (아직 안 채워진 뒤쪽은 뽑지 않음)
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.state[idx],
            self.obs[idx],
            self.user_action[idx],
            self.adv_action[idx],
            self.cost[idx],
            self.next_state[idx],
            self.next_obs[idx],
            self.done[idx],
            self.adv_mu_prev[idx],
        )

    def __len__(self) -> int:
        """len(buffer) → 현재 저장된 전이 개수. (배치 크기 충족 여부 판단에 사용)"""
        return self.size
