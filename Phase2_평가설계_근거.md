# Phase 2 평가 설계의 논리적 근거 — Best-Response 평가와 DR Baseline

> 이 문서는 Phase 2 검증을 확장하는 두 가지 평가 설계 결정의 문헌적 근거를 정리한다.
> (1) **Best-response(최선 응수) 적대자 평가** — worst-case 강건성 측정
> (2) **Domain Randomization(DR) 학습 baseline** — 적대적 학습의 부가가치 입증
> 작성일: 2026-07-10. 각 인용은 웹에서 서지 정보를 검증함.

---

## 0. 문제 설정: 지금의 평가가 측정하는 것과 주장하려는 것의 간극

현재 `eval/jamming_robustness.py`는 **학습 때 못 본 무작위 기만**(RandomSpoofer) 하의
성능을 잰다. 이것은 "임의의 방해에# 작업 지시: Phase 2 비대칭 critic을 unbiased 형태 Q(x, õ)로 확장
v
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
   이 갈라짐이 Lambrechts et al.의 ε_alias 예측과 일치하는지가 논문의 핵심 그림. 대한 평균적 일반화"이며, 다음 두 질문에 답하지 못한다.

- **Q1 (worst-case)**: 우리 연구의 이론 틀은 H∞ 제어의 2인 제로섬 게임이다
  (RDDPG, arXiv:2502.21057). H∞ 성능 지표는 정의상 **sup over disturbances**,
  즉 "최악의 교란 하 성능"이다. 무작위 교란 평가는 이 sup를 측정하지 않는다 —
  기대값(평균)을 측정한다. **주장하는 양(worst-case)과 측정하는 양(평균)이 다르면
  검증이 아니다.**
- **Q2 (부가가치)**: (b) 비대칭 vs (a) 대칭 비교는 "비대칭 critic이라는 메커니즘의
  기여"를 보이는 ablation이다. "적대적 학습 자체가 비적대적 강건화 대비 나은가"는
  별도의 비교군(비강건/DR 학습 정책)이 있어야 답할 수 있다.

---

## 1. Best-Response 적대자 평가의 근거

### 1.1 게임이론: 고정 정책의 강건성 척도는 exploitability

2인 제로섬 게임에서 한 정책이 균형(Nash/saddle point)에 얼마나 가까운지는
**exploitability — 상대가 best response를 취했을 때의 성능 손실** — 로 측정하는 것이
표준이다. Lanctot et al., *A Unified Game-Theoretic Approach to Multiagent RL*
(NeurIPS 2017, arXiv:1711.00832)의 PSRO/NashConv가 대표적이며, 이후 근사
exploitability 계산 문헌(예: Timbers et al., *Approximate Exploitability*, IJCAI 2022)이
이를 계승한다. 우리의 zero-sum 공식화에서 "학습된 user가 강건하다"는 주장은
곧 "**어떤** 적대자가 와도(=best response조차) 성능이 유지된다"는 주장이므로,
평가 지표는 exploitability의 근사, 즉 **동결된 user에 대해 새로 학습시킨 적대자
하의 성능**이어야 한다.

### 1.2 심층 RL 실증: 고정 정책은 "새" 적대자에게 취약하고, 자기 적대자 평가는 편향

- Gleave et al., *Adversarial Policies: Attacking Deep RL* (ICLR 2020,
  arXiv:1905.10615): 고정된(잘 학습된) 심층 RL 정책을 상대로 적대 정책을 새로
  학습시키면 쉽게 무너뜨릴 수 있음을 실증. → **"학습을 마친 정책이 자기 훈련
  파트너에게 잘 버틴다"는 것은 강건성의 증거가 되지 못한다.**
- Vinitsky et al., *Robust RL using Adversarial Populations* (arXiv:2008.01825):
  단일 적대자와 공동 학습한 정책이 **새로 학습시킨 적대자에게 highly exploitable**
  함을 보임. 공동 학습 쌍은 서로에게 과적응(co-adapted)되어 있어, **자기 적대자
  대상 성능은 낙관 편향된 지표**다.

→ 따라서 "학습된 adversary 대상 성능"을 볼 때, 함께 자란 적대자를 그대로 쓰면 안
되고, **평가 대상 정책을 동결한 뒤 처음부터 새로 학습시킨 best-response 적대자**를
써야 한다.

### 1.3 관측 교란 RL의 표준 프로토콜 (우리 세팅의 직접 선례)

우리 Phase 2는 "적이 dynamics가 아니라 **관측**을 교란"하는 세팅이며, 이 분야의
정식화와 평가 관행이 이미 확립되어 있다:

- Zhang et al., *Robust Deep RL against Adversarial Perturbations on State
  Observations* (SA-MDP, NeurIPS 2020 Spotlight, arXiv:2003.08938) —
  관측 교란 적대자의 MDP 정식화(우리 privileged POMDP 세팅의 이론적 사촌).
- Zhang et al., *Robust RL on State Observations with Learned Optimal Adversary*
  (ATLA, ICLR 2021, arXiv:2101.08452) — **학습된 적대자로 훈련하고, 학습된 최적
  공격자 하 성능으로 평가**하는 프로토콜.
- Sun et al., *Who Is the Strongest Enemy? Towards Optimal and Efficient Evasion
  Attacks in Deep RL* (PA-AD, ICLR 2022, arXiv:2106.05087) — "고정 정책의
  worst-case 성능은 **최적(최강) 공격자**를 학습시켜 측정해야 한다"를 논문의
  출발점으로 삼음. 이 분야에서 robustness 표는 관행적으로 **여러 공격 중 최강
  공격 하의 성능**을 보고한다.

→ 우리와 동일한 위협 모델(관측 교란)에서, "학습된 최강 공격자 하 성능"은 이미
   커뮤니티 표준 평가다. 우리는 여기에 **물리 제약(크기·pull-off rate)이 있는
   기만**이라는 현실적 공격 모델을 더한 것이므로, 프로토콜은 그대로 이식된다.

### 1.4 프로토콜 제안과 방법론적 주의

**프로토콜**: 비교할 각 user 정책 π에 대해 —
1. π를 동결한다 (user 액터 갱신 없음).
2. 동일한 예산(에피소드 수·하이퍼파라미터)으로 적대자만 처음부터 학습시킨다
   (= best response 근사). 크리틱은 함께 학습(적대자의 학습 신호).
3. 학습 수렴 후, 그 적대자의 결정론적 공격 하에서 π의 성능
   (스텝당 c_user, tracking bias, 추락률)을 보고한다.

**주의(논문에 명시할 것)**:
- 학습된 BR은 진짜 sup의 **하계 근사**다(공격자가 덜 강할 수 있음) → 평가가
  낙관적일 수 있다. 완화책: 복수 시드로 BR을 여러 개 학습해 **최강 공격 결과**를
  보고 (ATLA/PA-AD 관행), 가능하면 무작위 공격 결과와 병기.
- 모든 비교 정책에 **같은 BR 예산**을 줘야 공정하다.
- 단일 적대자 학습의 한계(Vinitsky et al.) 자체는 우리 학습법에도 적용되는
  비판이므로, adversary population은 향후 과제로 언급해 둘 가치가 있다.

---

## 2. DR(Domain Randomization) 학습 Baseline의 근거

### 2.1 DR은 비적대적 강건화의 표준 기법

- Tobin et al., *Domain Randomization for Transferring Deep Neural Networks from
  Simulation to the Real World* (IROS 2017, arXiv:1703.06907) — DR의 원전.
- Peng et al., *Sim-to-Real Transfer of Robotic Control with Dynamics
  Randomization* (ICRA 2018, arXiv:1710.06537) — dynamics 무작위화로 강건화.

"학습 중 교란을 무작위로 뿌려 평균적으로 강건하게 만든다"는 DR은, 적대적 학습의
가장 자연스러운 **비적대적 대안**이다. 우리 세팅에서의 DR 대응물은 "학습된 jammer
없이, RandomSpoofer(물리 제약을 지키는 무작위 기만) 하에서 학습한 TD3"다.

### 2.2 "학습된 적 vs 무작위 교란"은 적대적 RL의 canonical 비교

- Pinto et al., *Robust Adversarial RL* (RARL, ICML 2017, PMLR 70:2817–2826) —
  우리 기반 논문(RDDPG)의 원류. RARL의 실험 설계 자체가 **"무작위 교란으로 학습한
  baseline" 대비 "학습된 적대자로 학습한 정책"의 우위**를 보이는 구조다.
- Vinitsky et al. (arXiv:2008.01825)도 DR을 명시적 비교축으로 둔다.

→ 즉 "그냥 무작위 기만으로 augmentation하면 되지 않나?"는 심사자가 반드시 던질
질문이고, DR-TD3 baseline은 그에 대한 실증 답변이다. **학습된 적대자의 부가가치는
이 비교 없이는 주장할 수 없다.**

### 2.3 예상되는 결과 구조 (가설)

| 평가 공격 → / 학습 방법 ↓ | 무작위 기만 (평균) | BR 적대자 (worst-case) |
|---|---|---|
| plain TD3 (기만 없이 학습) | 나쁨 | 매우 나쁨 |
| DR-TD3 (무작위 기만으로 학습) | **좋음** (자기 분포) | 나쁨 (본 적 없는 지능형 공격) |
| (b) 비대칭 RDDPG (학습된 적) | 좋음 | **가장 덜 나쁨** ← 핵심 주장 |

핵심 그림은 이 **교차(cross-over)**다: 평균 평가에선 DR과 우리가 비슷해 보여도,
worst-case 평가에서 적대적 학습의 우위가 드러나야 H∞ 스토리가 완성된다.
(만약 교차가 안 나오면 — 그것대로 중요한 발견이며 학습 설정을 재점검해야 한다.)

---

## 3. 요약: 평가 매트릭스

**정책 축**: (b) 비대칭 RDDPG(본안) · (a) 대칭(ablation) · plain TD3(비강건) ·
DR-TD3(비적대적 강건화) [· 선택: Phase 1 RDDPG zero-shot — "다른 위협모델(force)
강건성이 기만에 전이되는가"라는 부가 질문]

**공격 축**: ① RandomSpoofer(무작위, 평균적 일반화) · ② Best-response 적대자
(정책별 신규 학습, worst-case 근사; 복수 시드 중 최강 보고)

**지표**: 스텝당 c_user(생존 보정), tracking bias, 추락률 — 기존과 동일.

**근거 문헌 요약**:
| 결정 | 근거 |
|---|---|
| worst-case는 BR로 측정 | H∞ 정의(sup_w); exploitability (Lanctot+ '17); ATLA/PA-AD 프로토콜 |
| 자기 적대자 평가는 부적합 | co-adaptation 편향 (Gleave+ '20; Vinitsky+ '20) |
| DR baseline 필수 | RARL의 canonical 비교; DR의 표준 지위 (Tobin+ '17, Peng+ '18) |
| plain baseline 필수 | Phase 1의 RDDPG vs TD3 비교와 동일 논리 (연구 일관성) |
