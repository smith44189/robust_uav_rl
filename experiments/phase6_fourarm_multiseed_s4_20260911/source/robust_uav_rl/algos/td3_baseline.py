"""
Plain TD3 baseline (적대자 없음) — RDDPG 강건성 비교군.

Phase 1 검증(수행계획서 Section 3·6)에서, 적대적 학습을 하지 않은 순수 TD3와
RDDPG를 "학습 중 한 번도 못 본" 무작위 외란에서 비교한다. RDDPG의 평균 cost와
분산이 TD3보다 낮아야, "적대적 학습이 실제로 강건성을 높였다"가 입증된다.

RDDPG(algos/rddpg.py)와의 차이점:
    - 적대자(adversary) 신경망이 없다. 학습 중 외력 w = 0 으로 고정.
    - critic이 Q(s, u) 형태 (적대자 행동 w에 의존하지 않음).
    - 나머지 TD3 요소(twin critic, 지연 업데이트 d=2, 타깃 스무딩,
      clipped double-Q)는 RDDPG와 동일하게 유지 → 공정한 비교.

비용(cost) 최소화 문제이므로, 액터는 Q를 "하강"시킨다(RDDPG의 사용자와 동일).
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict

from .networks import Actor          # 액터는 RDDPG와 동일 구조 재사용
from .replay_buffer import ReplayBuffer, AsymmetricReplayBuffer


class _TwinCriticQ(nn.Module):
    """
    plain TD3용 쌍둥이 Q 네트워크: Q(s, u) × 2.

    RDDPG의 TwinCritic과 달리 적대자 행동 w를 입력에 넣지 않는다
    (입력 = [state, user_action]). 나머지는 동일하게 clipped double-Q용 2개 헤드.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        inp = state_dim + action_dim
        self.q1 = nn.Sequential(
            nn.Linear(inp, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(inp, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        x = torch.cat([state, action], dim=-1)
        return self.q1(x), self.q2(x)

    def q1_only(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, action], dim=-1)
        return self.q1(x)


class TD3:
    """
    표준 TD3 (비용 최소화 버전). 인터페이스는 RDDPG와 최대한 대칭으로 맞춰,
    학습 스크립트/평가 하네스에서 동일한 방식으로 쓸 수 있게 한다.

    Parameters
    ----------
    state_dim       : 관측 차원 (52)
    action_dim      : 행동 차원 (4, RPM)
    max_action      : 행동 클리핑 한계 (1.0)
    lr_actor        : 액터 학습률 (1e-4)
    lr_critic       : 크리틱 학습률 (1e-3)
    actor_delay     : 학습 시작 후 이 그래디언트 스텝 수만큼 액터 갱신을 동결하고
                      크리틱만 학습 (크리틱 워밍업). warm-start와 함께 쓸 때 필수 —
                      무작위 초기화된 크리틱의 그래디언트가 이식된 정책을 파괴하는
                      것을 막는다 (RDDPGAsym의 동명 파라미터와 동일 논리·구현).
    gamma, tau, sigma, target_noise, target_noise_clip, policy_freq,
    batch_size, buffer_size, hidden_dim, device : RDDPG와 동일 의미/기본값
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float = 1.0,
        lr_actor: float  = 1e-4,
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
        twin_reduce: str = "min",
        critic_mode: str = "obs",
    ):
        """
        twin_reduce : 타깃 계산에서 두 Q를 합치는 방식.
            "max"  — ★비용 최소화에서 논리적으로 맞는 축약★. TD3가 보상 최대화에서
                     min을 쓰는 이유는 "최적화기가 끌리는 방향의 오차만 증폭된다"는
                     비대칭이다. 최대화자는 과대추정에 끌리므로 min이 보수적이다.
                     우리 액터는 비용을 최소화하므로 과소추정에 끌린다 → 보수적
                     선택은 max다. 비용 정식화에 min을 쓰면 TD3의 설계 의도가
                     뒤집혀 낙관 편향이 자기강화된다.
            "min"  — 표준 TD3의 clipped double-Q (보상 최대화 기준 원본).
            "none" — Q1만 사용하는 단일 critic. 본안((a)/(b)/(c))이 단일 Q를 쓰므로,
                     축약 방식을 맞춰 "적대적 학습 유무"만 남기고 비교할 때 사용한다.
                     Phase3_결과정리.md §4에서 ζ=10000일 때 twin-min이 Q를 아래로
                     표류시켜 해롭다는 것이 확인됐으므로, baseline이 그 결함을 지고
                     비교당하지 않았는지 확인하는 대조군이 필요하다.
        """
        assert twin_reduce in ("min", "max", "none")
        if critic_mode not in ("obs", "true", "both"):
            raise ValueError("critic_mode must be obs, true, or both")
        self.critic_mode = critic_mode
        self.twin_reduce = twin_reduce
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.max_action        = max_action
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
        self._total_it         = 0

        # ---- 액터 (사용자만) ----
        self.actor        = Actor(state_dim, action_dim, max_action, hidden_dim).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_anchor = copy.deepcopy(self.actor).eval()
        for p in self.actor_anchor.parameters():
            p.requires_grad_(False)
        self.actor_opt    = optim.Adam(self.actor.parameters(), lr=lr_actor)

        # ---- 쌍둥이 크리틱 Q(s, u) ----
        critic_dim = state_dim * (2 if critic_mode == "both" else 1)
        self.critic        = _TwinCriticQ(critic_dim, action_dim, hidden_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_opt    = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # 버퍼는 RDDPG와 공유 구현 재사용. 적대자 행동칸(adv_dim=3)은 더미(0)로 저장.
        self._adv_dim = 3
        self.replay_buffer = (ReplayBuffer(state_dim, action_dim, self._adv_dim, buffer_size)
                              if critic_mode == "obs" else AsymmetricReplayBuffer(
                                  state_dim, state_dim, action_dim, self._adv_dim, buffer_size))

        print(f"[TD3] device={self.device}  obs={state_dim}  u_dim={action_dim}")

    # ------------------------------------------------------------------ #
    # 행동 선택
    # ------------------------------------------------------------------ #

    def _policy_action(self, obs: torch.Tensor, *, target: bool = False) -> torch.Tensor:
        """Validated initializer plus a bounded learned residual."""
        net = self.actor_target if target else self.actor
        raw = net(obs)
        with torch.no_grad():
            anchor = self.actor_anchor(obs)
        return (anchor + self.actor_residual_scale * (raw - anchor)).clamp(
            -self.max_action, self.max_action)

    def select_action(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            a = self._policy_action(s).cpu().numpy()[0]
        if add_noise:
            a = a + np.random.normal(0.0, self.sigma, size=a.shape)
        return np.clip(a, -self.max_action, self.max_action)

    # ------------------------------------------------------------------ #
    # 경험 저장 (적대자 칸은 더미 0)
    # ------------------------------------------------------------------ #

    def store(self, state, action, cost, next_state, done,
              true_state=None, next_true_state=None):
        dummy_w = np.zeros(self._adv_dim, dtype=np.float32)
        if self.critic_mode == "obs":
            self.replay_buffer.add(state, action, dummy_w, cost, next_state, done)
        else:
            if true_state is None or next_true_state is None:
                raise ValueError("privileged TD3 critic requires both true states")
            self.replay_buffer.add(true_state, state, action, dummy_w, cost,
                                   next_true_state, next_state, done)

    # ------------------------------------------------------------------ #
    # 학습 스텝
    # ------------------------------------------------------------------ #

    def train(self) -> Dict[str, float]:
        if len(self.replay_buffer) < self.batch_size:
            return {}

        self._total_it += 1

        # 버퍼 샘플. adv_action(w)은 TD3에선 쓰지 않으므로 _ 로 버린다.
        batch = [torch.as_tensor(x, device=self.device)
                 for x in self.replay_buffer.sample(self.batch_size)]
        if self.critic_mode == "obs":
            obs, u, _w, cost, next_obs, done = batch
            state, next_state = obs, next_obs
        else:
            state, obs, u, _w, cost, next_state, next_obs, done, _mp = batch
            if self.critic_mode == "both":
                state = torch.cat([state, obs], dim=-1)
                next_state = torch.cat([next_state, next_obs], dim=-1)

        # ---- 크리틱 업데이트 ---- #
        with torch.no_grad():
            noise = (torch.randn_like(u) * self.target_noise).clamp(
                -self.target_noise_clip, self.target_noise_clip)
            u_tilde = (self._policy_action(next_obs, target=True) + noise).clamp(
                -self.max_action, self.max_action)

            q1_next, q2_next = self.critic_target(next_state, u_tilde)
            # "min"=표준 TD3의 clipped double-Q / "none"=단일 critic(Q1만).
            if self.twin_reduce == "min":
                q_next = torch.min(q1_next, q2_next)
            elif self.twin_reduce == "max":
                q_next = torch.max(q1_next, q2_next)   # 비용 최소화의 보수적 선택
            else:
                q_next = q1_next
            target_q = cost + (1.0 - done) * self.gamma * q_next

        q1, q2 = self.critic(state, u)
        # twin_reduce="none"이면 Q2는 쓰지도 학습하지도 않는다 (단일 critic).
        critic_loss = (nn.functional.mse_loss(q1, target_q)
                       + (nn.functional.mse_loss(q2, target_q)
                          if self.twin_reduce != "none" else 0.0))

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        metrics: Dict[str, float] = {"critic_loss": critic_loss.item(),
                                    "q1": q1.detach().mean().item(),
                                    "target_q": target_q.mean().item()}

        # ---- 크리틱 워밍업 (actor_delay) ---- #
        # 처음 actor_delay 그래디언트 스텝 동안 액터를 건드리지 않는다 —
        # 동결된(warm-start된) 정책의 순수 policy evaluation 구간.
        # 크리틱 타깃은 이 구간에도 소프트 업데이트해 TD 타깃이 따라오게 한다.
        if self._total_it <= self.actor_delay:
            if self._total_it % self.policy_freq == 0:
                self._soft_update(self.critic, self.critic_target)
            return metrics   # 액터/액터타깃 갱신 없이 종료

        # ---- 지연된 액터 업데이트 (비용 최소화 → 하강) ---- #
        if self._total_it % self.policy_freq == 0:
            for p in self.critic.parameters():
                p.requires_grad_(False)

            actor_action = self._policy_action(obs)
            actor_q_loss = self.critic.q1_only(state, actor_action).mean()
            with torch.no_grad():
                anchor_action = self.actor_anchor(obs)
            anchor_loss = nn.functional.mse_loss(actor_action, anchor_action)
            actor_loss = actor_q_loss + self.actor_anchor_coef * anchor_loss

            self.actor_opt.zero_grad()
            actor_loss.backward()
            if self.actor_grad_clip > 0.0:
                grad_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.actor_grad_clip)
                metrics["actor_grad_norm"] = float(grad_norm.item())
            self.actor_opt.step()

            for p in self.critic.parameters():
                p.requires_grad_(True)

            self._soft_update(self.actor,  self.actor_target)
            self._soft_update(self.critic, self.critic_target)

            metrics["actor_loss"] = actor_loss.item()
            metrics["actor_q_loss"] = actor_q_loss.item()
            metrics["actor_anchor_loss"] = anchor_loss.item()

        return metrics

    # ------------------------------------------------------------------ #
    # 유틸리티
    # ------------------------------------------------------------------ #

    def _soft_update(self, net: nn.Module, target: nn.Module):
        for p, tp in zip(net.parameters(), target.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)

    def warmstart_actor(self, td3_ckpt_path: str, n_frames: int = None):
        """
        기존 TD3 체크포인트의 "액터"만 가져와 초기화한다 (warm-start).

        용도: Phase 2 baseline 학습(plain/DR-TD3)을 고정 목표로 학습된 Phase 1
        TD3 정책에서 출발시킨다. 본안 (a)/(b)/(c)가 Phase 1 RDDPG에서 warm-start
        하는 것과 대칭 — 각 방법이 자기 계보의 Phase 1 정책에서 출발해야 초기화
        이점이 공정하다. 크리틱은 과제(무작위 목표)가 달라 이월하지 않는다.
        타깃 액터도 같은 가중치로 맞춰 초기 TD 타깃이 정책과 일관되게 한다.
        """
        ckpt = torch.load(td3_ckpt_path, map_location=self.device)
        if "actor" in ckpt:
            sd = ckpt["actor"]
        elif "user_actor" in ckpt:
            sd = ckpt["user_actor"]
        else:
            raise KeyError(f"'{td3_ckpt_path}'에 actor/user_actor 키가 없음")
        note = ""
        try:
            self.actor.load_state_dict(sd)
        except RuntimeError:
            # ★센서 모드에서 프레임이 13 → 17 차원이 되어(μ̂ 3 + ρ 1 이 뒤에 붙는다)
            #   센서 없이 학습된 액터(52 = 4×13)를 그대로 못 넣는다.
            #   프레임 단위로 0 을 채워 확장한다 — RDDPGAsym 과 같은 규약.
            sd = self._extend_actor_input(sd, n_frames)
            self.actor.load_state_dict(sd)
            note = "  (입력 차원 확장: 새 센서 채널을 0 으로 채움)"
        self.actor_target.load_state_dict(sd)
        self.actor_anchor.load_state_dict(sd)
        print(f"[TD3] Warm-start: 액터 로드 ← {td3_ckpt_path}{note}")

    def warmstart_critic(self, ckpt_path: str):
        """Load a compatible clean critic while keeping optimizer state fresh."""
        ckpt = torch.load(ckpt_path, map_location=self.device)
        if "critic" not in ckpt:
            raise KeyError(f"'{ckpt_path}'에 critic 키가 없음")
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt.get("critic_target", ckpt["critic"]))
        print(f"[TD3] Warm-start: critic 로드 ← {ckpt_path}")

    def _extend_actor_input(self, sd: dict, n_frames: int = None) -> dict:
        """프레임 단위로 입력 차원이 늘어난 액터 가중치를 0 으로 채워 확장한다.

        각 프레임의 앞 13 칸에 옛 가중치를 놓고 새 4 칸(μ̂ 3 + ρ 1)을 0 으로 둔다.
        → warm-start 직후 정책은 옛 정책과 같은 출력을 낸다(새 채널 기여가 0).
        RDDPGAsym._extend_actor_input 과 같은 구현·같은 검증을 거친다.
        """
        KEY = "net.0.weight"
        if KEY not in sd:
            raise KeyError(f"warm-start: 첫 층 키 '{KEY}' 가 없다: {sorted(sd)[:6]}")
        old = sd[KEY]
        new_shape = self.actor.net[0].weight.shape
        if old.shape[0] != new_shape[0]:
            raise ValueError(f"warm-start: 은닉 폭이 다르다 "
                             f"({old.shape[0]} vs {new_shape[0]})")
        nf = 4 if n_frames is None else int(n_frames)
        od, nd = int(old.shape[1]), int(new_shape[1])
        if od % nf or nd % nf:
            raise ValueError(f"warm-start: 입력 차원이 프레임 수로 안 나눠진다 "
                             f"(옛 {od}, 새 {nd}, 프레임 {nf})")
        ofd, nfd = od // nf, nd // nf
        if nfd < ofd:
            raise ValueError(f"warm-start: 새 프레임 차원({nfd}) < 옛({ofd})")
        if nfd == ofd:
            raise ValueError("warm-start: 차원이 같은데 load 실패 — 형상 외 불일치")
        W = torch.zeros(new_shape, dtype=old.dtype, device=old.device)
        for i in range(nf):
            W[:, i * nfd:i * nfd + ofd] = old[:, i * ofd:(i + 1) * ofd]
        out = dict(sd); out[KEY] = W
        print(f"[TD3] 액터 입력 확장: {od} → {nd} "
              f"(프레임 {nf}개, {ofd} → {nfd}, 새 {nfd - ofd}칸은 0)")
        return out

    def save(self, path: str):
        torch.save({
            "critic_mode": self.critic_mode,
            "twin_reduce": self.twin_reduce,
            "actor":         self.actor.state_dict(),
            "actor_anchor":  self.actor_anchor.state_dict(),
            "critic":        self.critic.state_dict(),
            "actor_target":  self.actor_target.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "total_it":      self._total_it,
            "actor_anchor_coef": self.actor_anchor_coef,
            "actor_grad_clip": self.actor_grad_clip,
            "actor_residual_scale": self.actor_residual_scale,
        }, path)
        print(f"[TD3] Saved checkpoint → {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        if ckpt.get("critic_mode", "obs") != self.critic_mode:
            raise ValueError("checkpoint critic_mode differs from this agent")
        self.actor.load_state_dict(ckpt["actor"])
        self.actor_anchor.load_state_dict(ckpt.get("actor_anchor", ckpt["actor"]))
        self.actor_residual_scale = float(
            ckpt.get("actor_residual_scale", self.actor_residual_scale))
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_target.load_state_dict(ckpt["actor_target"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self._total_it = ckpt.get("total_it", 0)
        print(f"[TD3] Loaded checkpoint ← {path}  (it={self._total_it})")
