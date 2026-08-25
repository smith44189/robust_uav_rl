> **출처**: 이 문서는 2026-08-25 Windows 이전 중 `Phase2_평가설계_근거.md` 본문 한가운데에
> 통째로 붙여넣기 되어 있던 것을 분리한 것이다. 내용은 2026-07-13 `rddpg_asym.py`에
> `critic_mode` 3단 ablation((a)obs/(b)true/(c)both)을 도입한 작업 지시서다.
> 커밋 `4c67ea4`(Phase 2 실험 설계 개편)에 대응한다.
>
> **주의 — 이 지시서의 예측은 이후 실험으로 반증됐다.** §3의 "느린 드리프트에서
> (c) > (b) > (a)"는 성립하지 않았다. `Phase2_재검증_zeta10000.md` §5-D에서 (a)와 (c)가
> 구분되지 않았고, `Phase4_진입_전_현재모델_사양.md` §2.2-a가 그 이유를 규명했다 —
> 크리틱이 μ를 행동 입력으로 이미 받으므로 세 모드의 차이가 rate×창폭 = 0.1 m로 묶인다.
> 확정 모델은 (c)가 아니라 **(b) `true`** 다.

---

# 작업 지시: Phase 2 비대칭 critic을 unbiased 형태 Q(x, õ)로 확장
## 0. 배경 (왜 바꾸는가 — 이 섹션을 이해하고 작업할 것)

현재 `rddpg_asym.py`의 비대칭 critic은 **진짜 상태 스택 x만** 입력받는다: Q(x, u, μ).
이 형태는 Pinto et al. (2017) 계열의 state-only asymmetric critic인데, 두 이론 논문이
이 변형의 문제를 지적한다:

1. **Baisero & Amato (AAMAS 2022, "Unbiased Asymmetric RL under Partial Observability")**:
   actor가 관측(history)에 조건화되어 있을 때, state-only critic V(s)는 일반적으로
   ill-defined이거나 biased다. 해법은 critic에 상태와 함께 actor가 조건화하는 정보를
   **둘 다** 주는 history-state critic V(h,s)이며, 이때 policy gradient가 unbiased가
   된다 (tower property: V(h) = E_{s|h}[V(h,s)]).
2. **Lambrechts, Ernst & Mahajan (ICML 2025, "A Theoretical Justification for Asymmetric
   Actor-Critic Algorithms")**: agent-state 정책 π(a|z) (z = 관측 슬라이딩 윈도우 등)에
   대해, asymmetric critic **Q(s, z, a)** 는 symmetric critic Q(z, a) 대비 finite-time
   오차 상한에서 aliasing 항(ε_alias)이 소거된다. 정당화되는 critic은 Q(s,a)가 아니라
   **Q(s, z, a)** 다.

우리 코드에 대응시키면:
- 논문의 z (agent state) = 우리의 **피조 관측 4프레임 스택 õ (obs, 52차원)** — actor의 입력.
- 논문의 s (환경 상태) = 우리의 **진짜 상태 스택 x (state, 52차원)**.
- 따라서 이론이 정당화하는 critic 입력은 **(x 스택, õ 스택) 연결 = 104차원**.

x 스택만으로 õ 스택을 복원할 수 없는 이유 (bias의 실체):
기만 μ는 물리에 영향을 주지 않으므로 진짜 궤적 x에는 거짓말의 흔적이 없다.
같은 x 스택이라도 (적대자 탐험 노이즈 때문에) 과거 μ가 달랐다면 õ 스택이 다르고,
actor의 현재·미래 행동이 달라져 Q값이 달라야 하는데 critic 입력은 동일 → aliasing.
특히 "느린 드리프트 기만"에서 누적 기만량(x−õ 괴리)은 x 스택 어디에도 없다.

(x 스택, õ 스택)이 폐루프 Markov 상태임은 검증 완료:
- 물리의 미래: x가 결정 (dynamics 불변).
- user의 미래 행동: õ 스택이 결정 (π(õ)).
- adversary의 미래 행동: x 스택이 결정 (adv(x)); rate clip의 기준점 μ_prev도
  타이밍 규약 õ_t = x_t + μ_{t-1} 덕분에 두 스택의 최신 프레임 위치 채널 차이로 복원됨.
- 비용: 진짜 상태 + μ의 함수, 둘 다 입력에 있음.

## 1. 필수 수정 (본 작업)

### 1-1. `algos/rddpg_asym.py`
- 기존 `asymmetric: bool` 플래그를 `critic_mode: str`로 교체. 3가지 값:
  - `"obs"`  = (a) 대칭 baseline: critic 입력 = õ 스택 (52차원)
  - `"true"` = (b) state-only 비대칭 (기존 본안, biased 변형): critic 입력 = x 스택 (52차원)
  - `"both"` = (c) unbiased 비대칭 (★새 본안★): critic 입력 = concat(x 스택, õ 스택) (104차원)
- `__init__`: `critic_in_dim`을 모드에 따라 52/52/104로 설정해 TwinCritic 생성.
- `train()`:
```python
  if self.critic_mode == "both":
      critic_in      = torch.cat([state, obs], dim=-1)
      critic_in_next = torch.cat([next_state, next_obs], dim=-1)
  elif self.critic_mode == "true":
      critic_in, critic_in_next = state, next_state
  else:  # "obs"
      critic_in, critic_in_next = obs, next_obs
```
  나머지 로직(타깃 사용자 행동 ũ=π'(õ'), 타깃 적대자 행동은 x'로, actor gradient에서
  u_pred=π(obs)·mu_pred=adv(state)를 critic_in에 넣는 구조, twin critic, 지연 업데이트,
  actor_delay 워밍업)은 전부 그대로 유지.
- `save()/load()`: 체크포인트에 `critic_mode` 문자열 저장. 로드 시 불일치면 에러.
  하위 호환: 구 체크포인트의 `asymmetric: bool`은 True→"true", False→"obs"로 매핑해 검증.
- 모듈 docstring 교정 (논문 클레임과 직결되므로 반드시):
  - 기존: "크리틱이 진짜 마르코프 상태 x 위에서 동작하므로 이론 토대가 MDP로 유지된다"
  - 교정: "actor가 õ 윈도우로 행동하는 순간 폐루프의 Markov 상태는 x 단독이 아니라
    (x, õ 윈도우) 쌍이다. critic을 이 쌍에 조건화하면 Baisero & Amato (2022)의
    unbiased asymmetric critic 및 Lambrechts et al. (2025)의 asymmetric Q(s,z,a)에
    대응하며, aliasing 오차 항이 제거된다. x만 쓰는 (b)는 biased 변형으로 ablation
    baseline으로 유지한다."

### 1-2. `algos/networks.py`
- TwinCritic이 입력 차원을 생성자 인자로 받는 구조면 변경 불필요 (호출부에서 104 전달).
  하드코딩이 있으면 인자화할 것.

### 1-3. `train_phase2.py`
- `--critic` 인자: `choices=["obs", "true", "both"]`, **기본값 "both"** (새 본안).
- run_name 기본값 등 로깅에 모드가 드러나게.
- 도움말 문구: obs=(a) 대칭 / true=(b) state-only 비대칭(biased baseline) /
  both=(c) unbiased 비대칭(본안).

### 1-4. 건드리지 말 것
- `replay_buffer.py`: 변경 불필요. AsymmetricReplayBuffer는 이미 obs/next_obs를
  저장하므로 이론이 요구하는 모든 데이터가 있다.
- `envs/jamming_drone_env.py`: 변경 불필요.
- warm-start, actor_delay, 노이즈 축별 스케일링, 평가 프로토콜: 유지.

## 2. 선택 개선 (여유 되면, 별도 커밋으로)

### 2-1. TD 타깃의 mu_tilde rate clip
현재 `mu_tilde`는 박스 clamp만 하고 rate clip을 안 해서, 물리적으로 불가능한 기만에서의
Q를 타깃으로 평가할 수 있다. 다음 상태 기준 μ_prev = 버퍼에 저장된 `mu`(실제 적용값)이므로:
```python
# mu_tilde를 mu 중심 반경 pull_rate*ctrl_dt 안으로 추가 제한 (방향 보존 스케일링)
```
환경의 `PULL_RATE`, `ctrl_freq`를 에이전트 생성자 인자로 전달받아 사용.

### 2-2. 평가용 SlowDriftSpoofer 추가 (`envs/jamming_drone_env.py`)
(b)와 (c)의 차이가 이론상 가장 벌어지는 지점은 aliasing이 큰 "느린 드리프트" 공격인데,
RandomSpoofer(무작위 걷기)는 방향이 자주 바뀌어 드리프트가 누적되지 않는다.
RandomSpoofer와 같은 인터페이스(reset/step)로, 무작위 방향 하나를 잡고 pull_rate보다
훨씬 느린 속도(예: 0.05~0.2 m/s, 인자화)로 박스 경계까지 기어가는 spoofer를 추가.
evaluate()에 세 번째 조건으로 편입 (지표: eval_drift_cost / eval_drift_bias / eval_drift_crash).

## 3. 검증 기준
1. `--critic both`로 짧게(수십 에피소드) 돌려 shape 에러 없이 학습 진행, critic_loss 유한.
2. `--critic true`, `--critic obs`도 회귀 없이 기존과 동일하게 동작 (기존 실험 재현성).
3. 구 체크포인트(`asymmetric` bool 키) 로드 시 하위 호환 매핑 동작 확인.
4. (2-2 구현 시) 세 평가 조건이 CSV에 모두 기록되는지 확인.
5. 최종 ablation 계획: (a) obs / (b) true / (c) both를 동일 seed 세트로 비교.
   예상 패턴 — 무작위 기만에선 (b)≈(c) 가능, 느린 드리프트에선 (c) > (b) > (a).
   이 갈라짐이 Lambrechts et al.의 ε_alias 예측과 일치하는지가 논문의 핵심 그림.
