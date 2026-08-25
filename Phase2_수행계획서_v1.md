<!-- STATUS-BANNER -->
> ## ⚠ 대체된 문서 (2026-07-10경)
>
> [Phase2_수행계획서_v2.md](Phase2_수행계획서_v2.md)(2026-07-13)가 이 문서를 대체한다.
> v2에서 바뀐 것: 크리틱을 3단 ablation(obs/true/both)으로 확장, 목표 무작위화,
> 비교군에 plain TD3·DR-TD3 추가, best-response 평가 도입, η 10→2, 학습 안정화 레시피.
> 전체 상태는 [README.md](README.md)의 문서 지도 참조.

---

# Phase 2 Implementation Spec — Jamming을 외란으로 (Asymmetric Actor-Critic)

> 이 문서는 Claude Code가 Phase 2 작업을 시작하기 위한 자족적(self-contained) 명세서입니다.
> **전제**: Phase 1 (RDDPG force-외란 재현)이 재검증 체크리스트를 통과했다고 가정합니다.
> Phase 1 코드(`algos/rddpg.py`, `envs/adversarial_drone_env.py`)를 기반으로 최소 변경하여 확장합니다.
>
> **핵심 원칙 한 줄 요약**: 외란을 물리적 힘(force) → 관측 기만(GPS spoofing)으로 교체하고,
> POMDP가 되는 문제를 **비대칭 actor-critic**(actor는 훼손 관측, critic은 진짜 상태)으로 해결한다.

---

## 0. Phase 2의 목표와 신규성 (Context)

**목표**: 적대자(jammer)가 드론의 **위치 관측을 기만(spoofing)**하는 환경에서,
관측이 속아도 진짜 목표를 추종하는 강인한 정책을 adversarial RL로 학습한다.

**Phase 1과의 차이 (핵심)**:
- Phase 1: 적이 드론의 **몸**을 공격 (물리적 force 외란). 관측은 진짜. → **MDP**.
- Phase 2: 적이 드론의 **눈**을 공격 (위치 관측에 왜곡 벡터 μ 주입). 몸은 안 건드림. → **POMDP**.

**이론적 프레임: Privileged POMDP**
- 배포된 드론은 스푸핑된 관측 õ만 본다 (부분 관측).
- 그러나 훈련은 시뮬레이터에서 하므로, 훈련 중에는 진짜 상태 x를 안다 (특권 정보).
- → 완전관측(MDP)으로 보면 너무 낙관적, 순수 POMDP로 보면 너무 비관적. 그 중간이 privileged POMDP.
- 해법: **actor는 õ로 행동(배포 대비), critic은 x로 채점(훈련 특권)**. Critic은 배포 시 버려지므로
  특권 정보 사용 OK. Critic이 진짜 마르코프 상태 x 위에서 동작하므로 학습의 이론 토대가 MDP로 유지됨.

**이론적 근거 논문**:
- Pinto et al., "Asymmetric Actor Critic for Image-Based Robot Learning" (RSS 2017, arXiv:1710.06542) — 비대칭 구조 원조.
- Ernst group, "A Theoretical Justification for Asymmetric Actor-Critic Algorithms" (ICML 2025) — privileged POMDP 정당화.
- Ebi et al., "Informed Asymmetric Actor-Critic" (arXiv:2509.26000) — 임의 상태 의존 특권 신호가 unbiased policy gradient를 낳음.

---

## 1. RDDPG(Phase 1) → 비대칭(Phase 2) 변경점 — 딱 두 군데

Phase 1의 TD3 기반 RDDPG에서 **실질적으로 두 곳만** 바뀐다. 나머지(twin critic, delayed update d=2,
target smoothing, Gaussian noise, cost 부호, soft update τ)는 전부 그대로 유지.

| 요소 | Phase 1 (RDDPG, MDP) | Phase 2 (비대칭, privileged POMDP) | 변경 |
|---|---|---|---|
| Replay buffer | `(x, u, w, c, x')` | `(x, õ, u, w, c, x', õ')` | ✅ 진짜상태+훼손관측 둘 다 저장 |
| Critic 입력 | `Q_ψ(x, u, w)` | `Q_ψ(x, u, w)` | ❌ **동일** (진짜 상태 그대로) |
| Actor 입력 | `u = π_θ(x)` | `u = π_θ(õ)` | ✅ 훼손 관측 |
| Target y | `c + γ·min_i Q'_i(x', ũ, w̃)` | 동일, 단 `ũ = π'_θ(õ') + clip(ε,−δ,δ)` | ⚠️ actor 부분만 õ' |
| 외란 주입 | `p.applyExternalForce(...)` (물리) | `step()` 반환 obs 가공 | ✅ 주입 지점 변경 |
| 외란 억제항 | `−η²‖w‖²` (force) | `−η²‖μ‖²` (위치왜곡) | ✅ w→μ |

**Actor 업데이트의 비대칭 gradient (구현 시 주의)**:
```
∇_θ L_actor = (1/|B|) Σ ∇_θ π_θ(õ) · ∇_u Q_ψ(x, u, w)|_{u=π_θ(õ)}
```
→ **행동은 훼손 관측 õ로 생성하되, 그 행동의 채점(gradient 신호)은 진짜 상태 x 위의 critic이 한다.**
   이 "행동 생성=흐린 눈 / 채점=밝은 눈"의 분리가 asymmetric의 핵심.

---

## 2. 환경 사양 (jamming_drone_env.py)

Phase 1 환경을 복사하여 다음을 수정:
1. `applyExternalForce` 호출 **제거** (dynamics는 이제 불변).
2. `step()` 반환 직전, 관측의 위치오차 성분에 왜곡 벡터 μ를 **가산**.
3. buffer 저장을 위해 **진짜 상태 x와 훼손 관측 õ를 모두** 반환/기록.

### State (critic용, 진짜 — Phase 1과 동일)
`x_k = [e^p(3), e^v(3), q(4), ω(3)]` (13차원), 4-timestep stacking → 52차원.
**critic은 이 진짜 x를 그대로 사용. μ 없음.**

### Observation (actor용, 훼손)
```
õ_k = [e^p + μ_φ(·),  e^v,  q,  ω]      ← 위치오차에만 μ 가산. 나머지는 깨끗.
```
- **물리적 근거**: 속도(e^v)·자세(q)·각속도(ω)는 IMU(관성센서) 기반이라 GPS 재밍과 무관하게 깨끗.
  위치(e^p)만 GPS 의존 → 스푸핑 대상.
- **õ도 4-timestep stacking** → actor 입력 52차원 (actor가 시간적 대조로 왜곡을 추론할 수 있게).

### User action (Phase 1과 동일, 불변)
`u_k ∈ [-1,1]^4` (tanh 출력, 환경이 RPM 변환). 눈을 공격당해도 드론이 할 수 있는 건 프로펠러 조절뿐.

### Adversary action = 왜곡 벡터 μ
```
μ_t = μ_φ(x_t) ∈ R^3       ← 적대자 네트워크가 진짜 상태를 보고(god-view) 3D 왜곡 벡터 출력
```
- **[열림: 기억 용량] 적대자 입력을 x_t만(memoryless)로 할지, (x_t, μ_{t-1})(stateful)로 할지는
  후속 결정. 기본 구현은 memoryless(a)로 시작.** (아래 §5 참조)
- 적대자 네트워크 구조는 Phase 1의 w-네트워크와 동일 (출력 의미만 뉴턴→미터).

### 물리 제약 (μ의 정당성 확보 — ★핵심★)
실제 GPS 스푸핑의 물리를 μ에 제약으로 반영. **임의 벡터가 아니라 물리적으로 정당한 기만**으로 만듦.

1. **크기 clip (최대 위치 오차)** — 축별:
   ```
   수평 (x,y): |μ_i| ≤ 1.0 m   (출발값; 스윕 0.3~1.8 m)
   수직 (z):   |μ_z| ≤ 0.3 m   (수평보다 억제)
   ```
   - 근거: covert 스푸핑 탐지 임계 ~1.79 m 이하 유지 (arXiv:2510.10766).
   - z축 억제 근거: 위성 기하가 수직 성분에 불리 + 드론은 기압계로 고도를 따로 잼.
     (z clip을 0으로 두면 자동으로 2축 실험 → ablation 축으로 재활용 가능.)

2. **변화량 clip (pull-off rate)** — 물리 정당성의 열쇠:
   ```
   ‖μ_t − μ_{t-1}‖ ≤ r · Δt,   r ≈ 1.0 m/s   (스윕 0.5~2.0 m/s)
   ```
   - 근거: covert 스푸핑 실측 "0.1 m per 0.1 s" (arXiv:2506.08445, test ratio<1로 미탐지).
   - 물리적 이유: 수신기 추적 루프 대역폭 한계. 급변하면 락을 놓쳐 스푸핑 실패.
   - Δt는 환경 제어 주기 (gym-pybullet 기본 ~48Hz → 스텝당 ~0.02 m).

### Cost (진짜 상태로 채점 — ★절대 원칙★)
Phase 1의 c̃는 **진짜 위치로 그대로 계산** (적이 눈을 속여도 채점은 신의 시점).
외란 억제항의 w만 μ로 교체:
```
c = c̃ − η²·‖μ‖²        ← 반드시 "빼기". 적이 크게 속일수록(‖μ‖↑) cost 깎임 → 자기억제.
c̃ = cp + cv + cρ + ctr   (Phase 1 Section 5.3 그대로, 진짜 e^p로 계산)
  cp = α·‖e^p‖²,  α=10   ← ★e^p는 진짜 위치오차 (μ 없는 값)★
  cv = β·‖e^v‖²,  β=1
  cρ = ε·‖ρ‖²,   ε=1
  ctr = ζ if ‖e^p‖≥5 or |roll|,|pitch|≥π/2 else 0,  ζ=1000
```
- η(왜곡 norm 계수) = 10 (RDDPG에서 시작, 재튜닝).
- **주의**: cost의 e^p는 진짜값. actor가 보는 õ의 (e^p + μ)와 혼동 금지.

---

## 3. Replay buffer 스키마 (asymmetric)

```
저장 튜플: (x, õ, u, w=μ, c, x', õ', done)
  x   : 진짜 상태 (52D, stacked) — critic용
  õ   : 훼손 관측 (52D, stacked) — actor용
  u   : user action (4D)
  μ   : adversary action / 왜곡 벡터 (3D)
  c   : cost (진짜 상태로 계산)
  x'  : 다음 진짜 상태 — critic target용
  õ'  : 다음 훼손 관측 — actor target(ũ=π'(õ'))용
  done: terminal flag (terminal이면 target y=c)
```

---

## 4. 3단 비교 실험 설계 (논문의 3막 구조)

동일한 학습된 적대자 μ_φ 앞에 세 에이전트를 세워 ablation.

- **(a) 순진 (Phase 1 그대로)**: stacking + **대칭** critic(관측으로 채점) + no memory.
  → **실패 예상**. 적대자가 "천천히 끌면 stacking 윈도우 안에서 안 보인다"는 빈틈을 학습.
  이 실패 자체가 논문의 그림 하나 (동기 부여).
- **(b) 비대칭 critic**: actor는 õ, **critic은 진짜 x**. §1 두 줄 변경.
  → privileged POMDP 정당화 적용. (a) 대비 개선 확인.
- **(c) 비대칭 critic + 기억(RNN/GRU actor)**: [열림: 기억 용량에서 상세 설계]
  → 속도-위치 시간적 대조로 왜곡의 시변 성분을 필터링. 최종 방어.

**측정 지표 (주 지표 선정 필요)**:
- tracking bias: 진짜 위치와 목표의 최종 거리 (조용한 실패 포착 — cost 평균만으론 놓침).
- 추락률 (ctr 발동 빈도).
- 적대자 μ의 궤적/스펙트럼 (저주파 드리프트로 수렴하는지 = EW 교리 재발견).
- unseen 재밍 하 강건성 (아래 평가).

---

## 5. [열림] 기억 용량 (Memory Capacity) — 후속 결정 사항

**두 개의 독립적 결정**이며, 다음 논의에서 확정한다:

1. **적대자의 기억**:
   - (a) memoryless: `μ_t = μ_φ(x_t)`. pull-off clip으로 부드러움 강제. 이론 깨끗(privileged POMDP 그대로).
   - (b) stateful: `μ_t = μ_φ(x_t, μ_{t-1})`. 실측 covert 스푸핑과 일치. 단, critic도 `Q_ψ(x_t, μ_{t-1}, u, w)`로
     확장해야 무편향 유지 (진짜 마르코프 상태가 (x_t, μ_{t-1})으로 확장되므로).
   - **기본: (a)로 baseline 확보 → (b)를 확장/ablation.**

2. **드론(user)의 기억**: (a)와 독립.
   - stacking(4-frame, 단기) vs RNN/GRU(장기 적분, 드리프트 추정 가능).
   - 적대자가 memoryless여도 드론은 기억이 필요할 수 있음 (왜곡 판단엔 과거 대조 필요).

**게임 이론적 관점 (worst-case 철학)**: 두 기억 용량을 대칭으로 맞출지(공정 게임),
의도적 비대칭으로 둘지(방어자 불리 최악 상황)는 H∞ worst-case 주장의 강도와 직결.
→ 실험 매트릭스(누구에게 기억을 줄지 2×2)가 이 결정으로 확정됨.

---

## 6. 검증 기준

Phase 2 통과 조건:
1. **(b) 비대칭 critic이 (a) 순진보다** unseen 위치 재밍 하에서 추종 안정 (tracking bias 낮음).
2. 적대자 왜곡 벡터 μ가 **전략적으로 변동** (clip 경계 상시 고정이면 η/clip 문제).
3. 적대자가 **저주파 드리프트 전략**으로 수렴하는지 로그 확인 (pull-off 제약의 자연 결과).
4. cost 부호·μ 억제 정상 작동 (‖μ‖ 추이 로그).

---

## 7. 산출물

```
envs/
  └── jamming_drone_env.py       # 위치 재밍 환경 (applyExternalForce 제거, obs 가공, μ 제약)
algos/
  ├── replay_buffer.py           # asymmetric 스키마 (x, õ 둘 다)
  ├── rddpg_asym.py              # (b) 비대칭 critic
  └── networks.py                # adversary μ_φ (memoryless 기본), [열림] RNN actor
eval/
  └── jamming_robustness.py      # 3단 (a/b/c) 비교, unseen 재밍 평가
train_phase2.py
utils/
  └── logger.py                  # cost, ‖μ‖ 추이, tracking bias, 추락률, μ 스펙트럼
```

---

## 8. 첫 작업 지시

1. `jamming_drone_env.py`: Phase 1 환경 복사 → force 제거 → obs 위치 3칸에 μ 가산 →
   μ 크기·변화량 clip 구현 → step()이 (진짜 x, 훼손 õ) 둘 다 반환.
2. `replay_buffer.py`: asymmetric 스키마로 확장.
3. `rddpg_asym.py`: Phase 1 rddpg.py 복사 → actor 호출 π_θ(x)→π_θ(õ), critic은 Q_ψ(x,·) 유지 →
   actor gradient에서 행동=õ / 채점=x 분리 확인.
4. 적대자 μ_φ는 **memoryless(a)** 기본. 기억 용량은 §5 확정 후 진행.
5. **(a) 순진 baseline부터 돌려 "실패"를 재현** → 그 위에 (b) 비대칭 얹어 개선 확인.
6. **한 번에 다 짜지 말고 단계별로 돌려보며 진행.**
