# Phase 2 Implementation Spec (개정판) — GPS Spoofing + Unbiased Asymmetric Actor-Critic

> **개정 이력 (2026-07-13)**: 실제 구현·학습·진단을 거쳐 확정된 내용 반영 —
> ① 크리틱을 unbiased 형태 Q(x, õ, u, μ)로 교정하고 3단 ablation으로 확장,
> ② 목표 무작위화 채택, ③ 비교군 plain TD3 + DR-TD3 추가,
> ④ worst-case(best-response) 평가 도입, ⑤ η=2 확정(실측 근거),
> ⑥ 학습 안정화 레시피와 실패 이력 성문화.
> 평가 설계의 문헌 근거는 `Phase2_평가설계_근거.md` 참조.

---

## 0. 목표와 신규성 (Context)

**목표**: 적대자(jammer)가 드론의 **위치 관측을 기만(GPS spoofing)**하는 환경에서,
관측이 오염돼도 진짜 목표를 추종하는 강인한 정책을 adversarial RL로 학습한다.

**Phase 1과의 차이 (핵심)**:

- Phase 1: 적이 드론의 **몸**을 공격 (물리적 force). 관측은 진짜. → MDP.
- Phase 2: 적이 드론의 **눈**을 공격 (위치 관측에 왜곡 벡터 μ 가산). 몸은 안 건드림. → POMDP.

**이론적 프레임: Privileged POMDP와 unbiased 비대칭 critic**

- 배포된 드론은 오염된 관측 õ만 본다 (부분 관측). 훈련은 시뮬레이터에서 하므로
  진짜 상태 x를 안다 (특권 정보). → 액터는 õ로 행동, 크리틱은 특권 정보로 채점.
- **★개정 핵심★ 크리틱이 "x만" 보면 안 된다.** 액터가 õ 윈도우로 행동하는 순간
  폐루프의 마르코프 상태는 x 단독이 아니라 **(x, õ) 쌍**이다:
  - 기만 μ는 물리에 영향이 없으므로 진짜 궤적 x에는 거짓말의 흔적이 없다.
  - 같은 x 스택이라도 과거 μ가 달랐다면 õ 스택이 다르고 → 미래 user 행동 π(õ)가
    달라 → 참 Q값이 다른데 크리틱 입력은 동일 → **aliasing으로 편향**.
  - 특히 "느린 드리프트 기만"에서 누적 기만량(x−õ 괴리)은 x 스택 어디에도 없다.
- (x, õ)가 폐루프 마르코프 상태인 근거: 물리의 미래는 x가, user 행동은 õ가,
  adversary 행동은 x가 결정하며, rate clip 기준점 μ_{t−1}은 타이밍 규약
  õ_t = x_t + μ_{t−1} 덕에 두 스택의 최신 프레임 위치 채널 차이로 복원된다.

**이론 근거 논문**:

- Pinto et al., *Asymmetric Actor Critic for Image-Based Robot Learning* (RSS 2017) —
  비대칭 구조의 원류 (state-only 변형).
- **Baisero & Amato**, *Unbiased Asymmetric RL under Partial Observability*
  (AAMAS 2022, arXiv:2105.11674) — state-only critic은 biased, history-state critic이
  unbiased (tower property).
- **Lambrechts, Ernst & Mahajan**, *A Theoretical Justification for Asymmetric
  Actor-Critic Algorithms* (ICML 2025, arXiv:2501.19116) — 정당화되는 크리틱은
  **Q(s, z, a)** (z = agent state = 우리의 õ 스택); aliasing 오차 항 소거.
- ※ 두 이론은 가정(linear approximator/확률적 정책)이 우리(DPG+심층망+zero-sum)와
  달라 "정리의 직접 적용"이 아닌 "동일 aliasing 구조 → 동일 처방"으로 서술.

---

## 1. 알고리즘: critic_mode 3단 ablation

TD3 기반 RDDPG 골격(twin critic, delayed update d=2, target smoothing, Gaussian
노이즈, soft update τ=0.005, batch 256, lr_actor/critic 1e-4/1e-3)은 Phase 1과 동일.
바뀌는 것:

| 요소           | Phase 1 (MDP)      | Phase 2 (privileged POMDP)                            |
| -------------- | ------------------ | ----------------------------------------------------- |
| Actor 입력     | `u = π_θ(x)`   | `u = π_θ(õ)` (타깃도 ũ = π'_θ(õ'))           |
| Critic 입력    | `Q(x, u, w)`     | **critic_mode에 따라 3종 (아래)**               |
| Adversary 입력 | x                  | x (god-view 유지 — 적은 항상 특권적)                 |
| Replay buffer  | `(x,u,w,c,x')`   | `(x, õ, u, μ, c, x', õ', done)` — x·õ 쌍 저장 |
| 외란 주입      | applyExternalForce | step() 반환 관측 가공 (dynamics 불변)                 |
| 외란 억제항    | −η²‖w‖²      | −η²‖μ‖²                                        |

**critic_mode (구현: `algos/rddpg_asym.py`)**:

- `"obs"`  = (a) 대칭 baseline: Q(õ, u, μ), 52차원. 크리틱까지 속은 눈 —
  "적이 천천히 속이면 못 알아챈다"는 실패 재현 대조군 (논문 동기 부여 그림).
- `"true"` = (b) state-only 비대칭: Q(x, u, μ), 52차원. Pinto 계열 통상 변형 —
  이론상 biased. ablation baseline으로 유지.
- `"both"` = (c) **unbiased 비대칭 (★본안★)**: Q(concat(x, õ), u, μ), 104차원.
  Baisero & Amato의 history-state critic / Lambrechts의 Q(s,z,a) 대응.

**비대칭 액터 그래디언트** (구현 주의): 행동 생성은 õ로, 채점은 critic_in으로 —
`actor_loss = Q1(critic_in, π_θ(õ), μ_φ(x)).mean()`, user 하강 / adversary 상승(neg_).

---

## 2. 환경 사양 (`envs/jamming_drone_env.py`)

### 관측 기만 모델

- 진짜 상태: `x = [e^p(3), e^v(3), q(4), ω(3)]` 13차원 × 4 stacking = 52차원.
- 피조 관측: `õ = [e^p + μ, e^v, q, ω]` — **위치오차 3칸에만** μ 가산.
  (속도·자세·각속도는 IMU 기반이라 GPS 스푸핑과 무관하게 깨끗 — 물리적 근거.)
- **타이밍 규약**: step(u_t, μ_t) 후 õ_{t+1} = x_{t+1} + μ_t. μ_t는 "다음 관측"을
  오염 — force가 다음 상태에 영향을 주던 것과 같은 인과 구조, Q(x_t,õ_t,u_t,μ_t) 정합.
- step() 반환: **(진짜 x 스택, 피조 õ 스택, cost, term, trunc, info)** — 둘 다.
  버퍼에는 네트워크 출력이 아닌 **실제 적용된 μ = info["mu"]** 를 저장.

### μ의 물리 제약 (임의 벡터가 아닌 "물리적으로 가능한 기만")

1. 축별 크기 clip: 수평 |μ_x|,|μ_y| ≤ **1.0 m**, 수직 |μ_z| ≤ **0.3 m**
   (covert 미탐지 한계 ~1.79m — arXiv:2510.10766; 수직은 위성 기하+기압계로 엄격).
2. 변화율 clip: ‖μ_t − μ_{t−1}‖ ≤ **1.0 m/s** × Δt (수신기 추적 루프 대역폭 —
   arXiv:2506.08445). 적용 순서: 크기 → 변화율 (볼록결합이라 재클립 불필요).
3. 학습 시 TD 타깃의 μ̃에도 같은 rate clip 적용 (도달 불가능한 기만의 Q로
   부트스트랩하지 않기 위해 — `adv_rate_step`).

### 과제: 목표 무작위화 (개정)

- 에피소드마다 목표를 박스 **[±1.5, ±1.5, 0.5~1.5] m**에서 균등 샘플
  (`randomize_target=True`). 최대 초기 오차 ≈2.6m < 실패 반경 5m.
- 근거: 고정 목표는 한 점 과적합 + 좁은 e^p 분포. 무작위화로 이동(transit)과
  정착(hover)이 모두 포함돼 실전성·일반화 주장 강화. 상태가 오차 기반이라
  Phase 1 고정 목표 정책도 전이됨 (실측: 무작위 목표 μ=0에서 crash 3%).

### Cost (진짜 상태로 채점 — 절대 원칙)

```
c = c̄ − η²·‖μ‖²,   c̄ = 10‖e^p‖² + ‖e^v‖² + ‖ρ‖² + 1000·I[실패]   (진짜 e^p!)
```

- **η = 2 (개정 — 실측 근거)**: 논문값 10은 μ 스케일에서 패널티 최대 209/step로
  게임 비용을 지배 → 적대자 억압 + 크리틱 신호 잠식 → 학습 붕괴 (v1 실측).
  기준: 최대 패널티(η²·2.09 ≈ 8.4/step)가 1m 기만의 추종 손상(≈10/step)과
  같은 자릿수. η는 외란의 물리 단위가 바뀔 때마다 재조정 대상.

---

## 3. 학습 레시피 (실패 이력에서 확정 — 전 모델 공통)

| 요소            | 값                                                                       | 근거 (실측 실패 이력)                                                      |
| --------------- | ------------------------------------------------------------------------ | -------------------------------------------------------------------------- |
| warm-start      | 자기 계보의 Phase 1 정책에서 액터만 이식 ((a)(b)(c)←RDDPG, TD3/DR←TD3) | v1: 기만 하 from-scratch는 hover 자체를 습득 못 함                         |
| actor_delay     | 20000 스텝 (크리틱만 학습)                                               | v2: 신선한 크리틱의 그래디언트가 warm 정책을 ep100 안에 파괴               |
| 워밍업 수집     | warm-start 시 "정책+노이즈" (균등 무작위 금지)                           | 무작위 RPM은 추락 데이터만 쌓여 크리틱 초기화를 오염                       |
| lr_adv          | two-timescale 감속 (사용자의 1/4, 예: 2.5e-5)                            | 무작위 목표에서 zero-sum 순환 지속 — 적대자가 사용자 적응보다 빨리 강해짐 |
| 탐험 노이즈     | σ=0.2 ×**축별 행동 한계**                                        | z축 한계(0.3m)에 수평과 같은 절대 노이즈를 넣으면 무작위 행동화            |
| 체크포인트      | 500ep마다 저장 →`select_checkpoint.py`로 검증 스윕 후 선택            | zero-sum은 순환 — "마지막" 체크포인트는 순환 위상의 복권                  |
| 학습 중 평가    | random /**clean(μ=0)** / drift 3조건                              | clean 퇴화("기만 없어도 추락")의 조기 경보                                 |
| ablation 공정성 | (a)/(b)/(c)는 위 레시피·하이퍼파라미터 완전 동일                        | critic_mode 외 교란 변수 제거                                              |

---

## 4. 비교군 (baseline)과 학습 (`train_phase2_td3.py`)

| 모델      | 학습 조건                         | 답하는 질문                                                             |
| --------- | --------------------------------- | ----------------------------------------------------------------------- |
| plain TD3 | 기만 없이(μ=0) 학습              | 적대적 학습이 없으면? (비강건 기준점 — Phase 1의 TD3 비교와 동일 논리) |
| DR-TD3    | RandomSpoofer 무작위 기만 하 학습 | "무작위 증강이면 충분한가?" (RARL의 canonical 비교; Tobin/Peng의 DR)    |

- 학습 비용은 게임 항 없는 **순수 추종 비용 c_user** (μ는 이들의 행동이 아니므로).
- 공정 규약: 과제(무작위 목표)·warm-start(자기 계보)·actor_delay·TD3 하이퍼파라미터
  모두 본안과 동일.

---

## 5. 평가 프로토콜 (근거: `Phase2_평가설계_근거.md`)

### 공격 축 4종

| 공격         | 생성기                                                             | 측정하는 것                                              |
| ------------ | ------------------------------------------------------------------ | -------------------------------------------------------- |
| clean        | μ=0                                                               | 기본기 (과제 자체 수행 능력)                             |
| random       | RandomSpoofer (무작위 걷기, 제약 내)                               | 평균적/범용 강건성 (unseen 무작위 기만)                  |
| drift        | SlowDriftSpoofer (한 방향 0.1m/s 단조 누적)                        | aliasing 최대 조건 — critic ablation의 이론적 분리 지점 |
| **br** | `train_best_response.py`로 **피해자별 신규 학습**한 공격자 | **worst-case (H∞ sup_w의 exploitability 근사)**   |

### BR(best-response) 규약

1. 피해자 정책 **동결**(결정론) → 공격자·크리틱만 신규 학습 (`freeze_user=True`).
   자기 공동학습 적대자 재사용 금지 (co-adaptation 낙관 편향 — Gleave+ '20, Vinitsky+ '20).
2. 공격자 목적 기본 `track` = 순수 추종 손상 최대화 (실제 위협 모델 — 적은 η 페널티를
   지불하지 않음; 유일한 제약은 물리). H∞ 정의 그대로는 `game` 옵션.
3. 모든 피해자에 **같은 BR 예산** (기본 1500ep). BR은 sup의 근사(낙관 가능) —
   복수 seed로 학습해 **최강 공격** 결과를 보고.

### 지표 3종 (모든 셀 공통)

- **스텝당 추종비용** c_user/step — 생존 시간 보정 (누적 비용은 "일찍 추락할수록
  작아지는" 역설이 있어 판정 금지, 참고만).
- **tracking bias** — 종료 시점 진짜 위치 오차 ‖e^p‖ (기만에 끌려간 "조용한 실패" 포착).
- **추락률** — term 종료 비율.

### 실행

- 개별 학습 검증: `eval/jamming_robustness.py` (쌍대 비교, critic_mode 자동 감지).
- 최종: `eval/evaluation_matrix.py` — 정책 5종 × 공격 4종 전수, CSV 출력.
- 체크포인트 선택 seed ≠ 최종 평가 seed (선택 편향 방지).

---

## 6. 실패 이력 (재발 방지 기록 — 논문 재현성 부록 재료)

1. **v1 (η=10, from-scratch)**: 두 정책 모두 μ=0에서도 100% 추락. Phase 1 정책
   zero-shot이 모든 조건에서 더 나았음. 원인: η 과대(적대자 억압+비용 지배) +
   기만 하 from-scratch hover 습득 실패.
2. **v2 (η=2 + warm-start)**: 이식된 hover 정책이 ep100 안에 파괴. 원인: 무작위
   초기화 크리틱의 그래디언트 + 무작위 행동 워밍업 버퍼. → actor_delay + 정책 워밍업.
3. **v3 (고정 목표, 완전 레시피)**: ep2100 이후 수렴, 검증 기준 통과
   ((b) 스텝당 5.80/crash 1.2% vs (a) 62.55/100%). 단, 평가 지표 함정(누적 비용)
   발견 → 스텝당 비용으로 교정.
4. **무작위 목표 (2026-07-13~)**: zero-sum 순환 미수렴 (crash 0↔100% 진동, 6000ep).
   체크포인트 선택만으론 부족(최선 crash 31.7%) → two-timescale 감속(lr_adv) 적용 중.

---

## 7. 검증 기준 (Phase 2 통과 조건 — 개정)

1. **기본기**: 본안 (c)가 clean(μ=0)에서 추락률 ≈ 0% (Phase 1 zero-shot 수준 이상).
2. **Ablation (메커니즘 기여)**: unseen 기만(random·drift)에서 (c) ≥ (b) > (a).
   특히 **drift에서 (c) > (b)** 가 aliasing 이론 예측의 실증 — 논문 핵심 그림.
3. **적대적 학습의 가치 (vs 비강건)**: **BR 공격 하** (c)가 plain TD3·DR-TD3보다
   추종 안정 (교차 구조: random에선 DR이 비슷할 수 있으나 BR에서 갈림).
4. **적대자 전략성**: 학습된 μ가 0/clip 경계 붙박이가 아니고 상태 의존적으로 변동,
   rate 제약 하 드리프트류 전략으로 수렴 (EW 교리 재발견).

---

## 8. 산출물 (현행)

```
envs/jamming_drone_env.py        # 환경 + RandomSpoofer + SlowDriftSpoofer
algos/replay_buffer.py           # AsymmetricReplayBuffer (x, õ 쌍)
algos/rddpg_asym.py              # critic_mode 3모드, freeze_user, μ̃ rate clip
algos/td3_baseline.py            # +warmstart_actor, actor_delay
train_phase2.py                  # (a)/(b)/(c) 학습
train_phase2_td3.py              # plain/DR-TD3 학습
train_best_response.py           # BR 공격자 학습
eval/jamming_robustness.py       # 쌍대 비교
eval/select_checkpoint.py        # 체크포인트 스윕·선택
eval/evaluation_matrix.py        # 최종 매트릭스 (CSV)
```

---

## 9. 열린 결정 (추후 확정)

1. **기억 용량 (원 §5 유지)**: 적대자 stateful `μ_t = μ_φ(x_t, μ_{t−1})` 확장,
   사용자 RNN/GRU (c안). 학습된 적대자가 rate-포화 드리프트로 수렴했으므로
   사용자 장기 기억(시간 대조 필터링)의 효과가 기대됨 — (c) 본안 확정 후 착수.
2. **adversary population** (Vinitsky+ '20): 단일 적대자 과적합 완화 — future work.
3. Phase 2.5(fractional) 착수 시점: 무작위 목표 매트릭스 완료 후.
