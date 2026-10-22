"""
envs 패키지: 강화학습 환경(Environment) 모듈 모음.

- AdversarialDroneEnv : Phase 1 환경. 단일 드론이 목표점을 추종하는 동안
  적대자(adversary)가 기체에 외력(force)을 가하는 2인 제로섬 게임 환경.
- JammingDroneEnv : Phase 2 환경. 적이 몸(force) 대신 눈(위치 관측)을 공격 —
  위치 오차 성분에 물리 제약(박스 + pull-off rate)을 지키는 왜곡 벡터 μ를
  가산하는 GPS 스푸핑 환경. step()이 (진짜 x, 관측 õ) 스택을 둘 다 반환.
- RandomSpoofer : Phase 2 평가용. 물리 제약을 지키는 "학습 때 못 본"
  무작위 기만 궤적 생성기 (Phase 1의 무작위 외력 평가에 대응).
- SlowDriftSpoofer : Phase 2 평가용. 한 방향으로 천천히 기어가는 드리프트
  기만 — state-only critic의 aliasing이 최대화되는 조건 ((b)/(c) 분리 실험).
- CornerSpoofer : Phase 2 평가용. 박스 모서리에 μ를 주차 — 학습된 정책의
  방향 비대칭(최강/최약 4배)을 드러낸다. 8개 모서리 전수 조사로 BR을 대체.

`from robust_uav_rl.envs import JammingDroneEnv` 처럼 패키지 최상단에서
바로 클래스를 불러올 수 있도록 여기서 재노출(re-export)한다.
"""

from .adversarial_drone_env import AdversarialDroneEnv
from .jamming_drone_env import (JammingDroneEnv, RandomSpoofer,
                                SlowDriftSpoofer, CornerSpoofer,
                                IntermittentSpoofer)

# __all__ : `from envs import *` 사용 시 노출할 공개 심볼 목록.
__all__ = ["AdversarialDroneEnv", "JammingDroneEnv", "RandomSpoofer",
           "SlowDriftSpoofer", "CornerSpoofer", "IntermittentSpoofer"]
