"""
algos 패키지: 강화학습 알고리즘 모듈 모음.

- RDDPG : Robust DDPG. TD3 백본 위에 "사용자 vs 적대자" 제로섬 게임을 얹은
  강건 제어 알고리즘 (arXiv:2502.21057). Phase 1.
- TD3 : 적대자 없는 plain TD3 — Phase 1 강건성 비교 baseline.
- RDDPGAsym : Phase 2. RDDPG의 비대칭(asymmetric) actor-critic 확장 —
  액터는 피조 관측 õ로 행동하고 크리틱은 진짜 상태 x로 채점한다
  (privileged POMDP). asymmetric=False로 두면 (a) 대칭 대조군이 된다.

네트워크(networks.py)와 리플레이 버퍼(replay_buffer.py)는 알고리즘 내부에서
사용하는 하위 부품이므로 여기서 따로 재노출하지 않는다.
"""

from .rddpg import RDDPG
from .td3_baseline import TD3
from .rddpg_asym import RDDPGAsym

__all__ = ["RDDPG", "TD3", "RDDPGAsym"]
