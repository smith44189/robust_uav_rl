"""
Robust Deep Deterministic Policy Gradient (RDDPG).

출처: Lee & Lee (2025), arXiv:2502.21057
  "Robust Deterministic Policy Gradient for Disturbance Attenuation
   and Its Application to Quadrotor Control"

■ 핵심 아이디어
    - 2인 제로섬 게임: 사용자는 비용을 최소화, 적대자는 비용을 최대화한다.
      두 정책이 균형(saddle point)에 도달하면 최악의 교란에도 강건한 정책이 된다.
    - TD3 백본: 쌍둥이 크리틱, 지연된 액터 업데이트, 타깃 정책 스무딩.
    - 액터 업데이트:
        사용자:   θ ← θ - α ∇θ L_actor    (경사 하강 = 비용 최소화)
        적대자:   φ ← φ + β ∇φ L_actor    (경사 상승 = 비용 최대화 → 부호 뒤집어 step)
      여기서 L_actor = (1/|B|) Σ Q₁(s, πθ(s), μφ(s)).
      즉 같은 손실을 사용자는 낮추고 적대자는 높이는 방향으로 각자 움직인다.
"""

import copy         # 타깃 네트워크를 원본의 깊은 복사로 생성
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict

from .networks import Actor, TwinCritic
from .replay_buffer import ReplayBuffer


class RDDPG:
    """
    Parameters
    ----------
    state_dim        : 네트워크 입력 관측 차원 (STATE_DIM × NUM_FRAMES = 52)
    user_dim         : 사용자 행동 차원 (RPM 4개 → 4)
    adv_dim          : 적대자 행동 차원 (외력 3축 → 3)
    user_max_action  : 사용자 행동 클리핑 한계 (기본 1.0)
    adv_max_action   : 적대자 행동 클리핑 한계 (기본 0.1)
    lr_actor         : 사용자 액터 학습률       (논문: 1e-4)
    lr_adv           : 적대자 액터 학습률       (논문: 1e-4)
    lr_critic        : 크리틱 학습률            (논문: 1e-3)
    gamma            : 할인율                   (논문: 0.99)
    tau              : 타깃 소프트업데이트 계수  (TD3 기본: 0.005)
    sigma            : 탐험 노이즈 표준편차      (논문: 0.2)
    target_noise     : 타깃 스무딩 노이즈 표준편차 (TD3 기본: 0.2)
    target_noise_clip: 타깃 스무딩 노이즈 클립   (TD3 기본: 0.5)
    policy_freq      : 액터 지연 업데이트 주기   (TD3 기본: 2)
    batch_size       : 미니배치 크기            (논문: 256)
    buffer_size      : 리플레이 버퍼 용량
    hidden_dim       : 은닉층 폭 (TD3 기본 256)
    device           : "auto" | "cpu" | "cuda"
    """

    def __init__(
        self,
        state_dim: int,
        user_dim: int,
        adv_dim: int,
        user_max_action: float = 1.0,
        adv_max_action: float  = 0.1,
        lr_actor: float  = 1e-4,
        lr_adv: float    = 1e-4,
        lr_critic: float = 1e-3,
        gamma: float     = 0.99,
        tau: float       = 0.005,
        sigma: float     = 0.2,
        target_noise: float      = 0.2,
        target_noise_clip: float = 0.5,
        policy_freq: int = 2,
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
        self.user_max_action   = user_max_action
        self.adv_max_action    = adv_max_action
        self.gamma             = gamma
        self.tau               = tau
        self.sigma             = sigma
        self.target_noise      = target_noise
        self.target_noise_clip = target_noise_clip
        self.policy_freq       = policy_freq
        self.batch_size        = batch_size
        self._total_it         = 0   # 총 학습 스텝 수 (액터 지연 업데이트 판단에 사용)

        # ---- 사용자 액터 (최소화자) ----
        # 원본 네트워크, 타깃 네트워크(deepcopy), 옵티마이저를 각각 준비.
        self.user_actor        = Actor(state_dim, user_dim, user_max_action, hidden_dim).to(self.device)
        self.user_actor_target = copy.deepcopy(self.user_actor)
        self.user_actor_opt    = optim.Adam(self.user_actor.parameters(), lr=lr_actor)

        # ---- 적대자 액터 (최대화자) ----
        self.adv_actor        = Actor(state_dim, adv_dim, adv_max_action, hidden_dim).to(self.device)
        self.adv_actor_target = copy.deepcopy(self.adv_actor)
        self.adv_actor_opt    = optim.Adam(self.adv_actor.parameters(), lr=lr_adv)

        # ---- 쌍둥이 크리틱 Q(s, u, w) ----
        self.critic        = TwinCritic(state_dim, user_dim, adv_dim, hidden_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_opt    = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # ---- 경험 리플레이 버퍼 ----
        self.replay_buffer = ReplayBuffer(state_dim, user_dim, adv_dim, buffer_size)

        print(f"[RDDPG] device={self.device}  "
              f"obs={state_dim}  u_dim={user_dim}  w_dim={adv_dim}")

    # ------------------------------------------------------------------ #
    # 행동 선택
    # ------------------------------------------------------------------ #

    def select_user_action(self, state: np.ndarray,
                           add_noise: bool = True) -> np.ndarray:
        """사용자 행동 선택. 학습 시엔 탐험용 가우시안 노이즈를 더한다."""
        # (state_dim,) → (1, state_dim) 배치 차원 추가 후 텐서로.
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():  # 행동 선택엔 그래디언트 불필요
            a = self.user_actor(s).cpu().numpy()[0]  # 배치 차원 제거해 (user_dim,)
        if add_noise:
            a = a + np.random.normal(0.0, self.sigma, size=a.shape)
        # 노이즈로 범위를 벗어날 수 있으므로 최종적으로 클리핑.
        return np.clip(a, -self.user_max_action, self.user_max_action)

    def select_adv_action(self, state: np.ndarray,
                          add_noise: bool = True) -> np.ndarray:
        """적대자 행동 선택. 구조는 사용자와 동일하나 범위가 adv_max_action."""
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            w = self.adv_actor(s).cpu().numpy()[0]
        if add_noise:
            w = w + np.random.normal(0.0, self.sigma, size=w.shape)
        return np.clip(w, -self.adv_max_action, self.adv_max_action)

    # ------------------------------------------------------------------ #
    # 경험 저장
    # ------------------------------------------------------------------ #

    def store(self, state: np.ndarray, user_action: np.ndarray,
              adv_action: np.ndarray, cost: float,
              next_state: np.ndarray, done: float):
        """전이 하나를 리플레이 버퍼에 저장 (학습 루프에서 매 스텝 호출)."""
        self.replay_buffer.add(state, user_action, adv_action,
                               cost, next_state, done)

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
        state, u, w, cost, next_state, done = [
            torch.FloatTensor(x).to(self.device)
            for x in self.replay_buffer.sample(self.batch_size)
        ]

        # ---- 크리틱 업데이트 ------------------------------------------ #
        with torch.no_grad():  # 타깃 계산은 그래디언트 추적 안 함
            # TD3 타깃 정책 스무딩 (RDDPG 논문 Section 4.2):
            # 타깃 행동에 클리핑된 노이즈를 더해, Q가 특정 행동에 과적합되는 것을 방지.
            noise_u = (torch.randn_like(u) * self.target_noise).clamp(
                -self.target_noise_clip, self.target_noise_clip)
            noise_w = (torch.randn_like(w) * self.target_noise).clamp(
                -self.target_noise_clip, self.target_noise_clip)

            # 다음 상태에서 타깃 액터로 행동을 뽑고 노이즈 더한 뒤 범위로 클리핑.
            u_tilde = (self.user_actor_target(next_state) + noise_u).clamp(
                -self.user_max_action, self.user_max_action)
            w_tilde = (self.adv_actor_target(next_state) + noise_w).clamp(
                -self.adv_max_action, self.adv_max_action)

            # clipped double-Q: 두 타깃 Q 중 "작은 값"을 사용 → Q 과대추정 억제.
            q1_next, q2_next = self.critic_target(next_state, u_tilde, w_tilde)
            q_next   = torch.min(q1_next, q2_next)
            # TD 타깃: 즉시 비용 + 할인된 미래가치. done이면 미래항을 0으로 끊음.
            target_q = cost + (1.0 - done) * self.gamma * q_next

        # 현재 크리틱의 Q값과 타깃의 MSE(평균제곱오차)로 학습.
        q1, q2 = self.critic(state, u, w)
        critic_loss = (nn.functional.mse_loss(q1, target_q)
                       + nn.functional.mse_loss(q2, target_q))

        self.critic_opt.zero_grad()  # 이전 그래디언트 초기화
        critic_loss.backward()       # 역전파
        self.critic_opt.step()       # 파라미터 갱신

        metrics: Dict[str, float] = {"critic_loss": critic_loss.item()}

        # ---- 지연된 액터 업데이트 ------------------------------------- #
        # policy_freq 스텝마다 한 번만 액터/타깃을 갱신 (TD3의 지연 업데이트).
        # 크리틱이 더 자주 갱신되어 안정된 뒤 정책을 움직이므로 학습이 안정화됨.
        if self._total_it % self.policy_freq == 0:

            # 액터 손실 역전파 시 크리틱 파라미터에 그래디언트가 쌓이지 않도록 동결.
            for param in self.critic.parameters():
                param.requires_grad_(False)

            # 현재 정책이 내는 행동으로 Q1을 평가한 값이 곧 액터 손실.
            u_pred = self.user_actor(state)   # 사용자 정책의 행동
            w_pred = self.adv_actor(state)    # 적대자 정책의 행동
            actor_loss = self.critic.q1_only(state, u_pred, w_pred).mean()

            # 두 액터 옵티마이저를 초기화한 뒤, 단 한 번의 backward로
            # 사용자·적대자 파라미터에 대한 그래디언트를 동시에 계산한다.
            self.user_actor_opt.zero_grad()
            self.adv_actor_opt.zero_grad()
            actor_loss.backward()

            # 사용자: 경사 하강 (비용 최소화) → 옵티마이저가 그대로 빼는 방향으로 step.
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

            # 모든 타깃 네트워크를 소프트 업데이트 (원본 쪽으로 tau만큼 서서히 이동).
            self._soft_update(self.user_actor,  self.user_actor_target)
            self._soft_update(self.adv_actor,   self.adv_actor_target)
            self._soft_update(self.critic,       self.critic_target)

            metrics["actor_loss"] = actor_loss.item()

        return metrics

    # ------------------------------------------------------------------ #
    # 유틸리티
    # ------------------------------------------------------------------ #

    def _soft_update(self, net: nn.Module, target: nn.Module):
        """
        타깃 파라미터를 원본 쪽으로 조금씩 이동:
            target ← tau * net + (1 - tau) * target
        tau가 작을수록(0.005) 타깃이 천천히 따라와 학습이 안정된다.
        """
        for p, tp in zip(net.parameters(), target.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)

    def save(self, path: str):
        """6개 네트워크 가중치 + 학습 스텝 수를 하나의 체크포인트로 저장."""
        torch.save({
            "user_actor":        self.user_actor.state_dict(),
            "adv_actor":         self.adv_actor.state_dict(),
            "critic":            self.critic.state_dict(),
            "user_actor_target": self.user_actor_target.state_dict(),
            "adv_actor_target":  self.adv_actor_target.state_dict(),
            "critic_target":     self.critic_target.state_dict(),
            "total_it":          self._total_it,
        }, path)
        print(f"[RDDPG] Saved checkpoint → {path}")

    def load(self, path: str):
        """저장된 체크포인트를 불러와 모든 네트워크 상태를 복원."""
        ckpt = torch.load(path, map_location=self.device)
        self.user_actor.load_state_dict(ckpt["user_actor"])
        self.adv_actor.load_state_dict(ckpt["adv_actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.user_actor_target.load_state_dict(ckpt["user_actor_target"])
        self.adv_actor_target.load_state_dict(ckpt["adv_actor_target"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self._total_it = ckpt.get("total_it", 0)
        print(f"[RDDPG] Loaded checkpoint ← {path}  (it={self._total_it})")
