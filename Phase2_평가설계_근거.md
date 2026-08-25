# Phase 2 평가 설계의 논리적 근거 — Best-Response 평가와 DR Baseline

> 이 문서는 Phase 2 검증을 확장하는 두 가지 평가 설계 결정의 문헌적 근거를 정리한다.
> (1) **Best-response(최선 응수) 적대자 평가** — worst-case 강건성 측정
> (2) **Domain Randomization(DR) 학습 baseline** — 적대적 학습의 부가가치 입증
> 작성일: 2026-07-10. 각 인용은 웹에서 서지 정보를 검증함.

---

## 0. 문제 설정: 지금의 평가가 측정하는 것과 주장하려는 것의 간극

현재 `eval/jamming_robustness.py`는 **학습 때 못 본 무작위 기만**(RandomSpoofer) 하의
성능을 잰다. 이것은 "임의의 방해에 대한 평균적 일반화"이며, 다음 두 질문에 답하지 못한다.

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
