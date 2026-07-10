[코드_수행계획서_개정판(Fable).md](https://github.com/user-attachments/files/29881773/_._.Fable.md)
# Research Implementation Plan (개정판) — Robust Adversarial RL for UAV under Jamming

> 이 문서는 Claude Code가 작업을 시작하기 위한 자족적(self-contained) 명세서입니다.
> **각 Phase는 아래 "검증 기준"을 통과한 뒤에만 다음으로 넘어가세요.**
>
> **개정 이력**: cost 부호 오류(+→−) 수정, 관측 정의 모순 해소, `-reward` 지침 삭제,
> Phase 1 검증에 robustness 비교 추가, fractional objective의 Phase 배치 명시,
> log-barrier의 terminal/페널티 함정 추가, Phase 2에 asymmetric actor-critic·정보비대칭·buffer 스키마 명시.

---

## 0. 연구 개요 (Context)

**목표**: Cognitive Electronic Warfare(전자전) 환경에서 통신/관측 jamming에 강인한
multi-UAV 협력 정찰 정책을, adversarial RL(zero-sum game)로 학습한다.

**핵심 아이디어 3가지**:
1. **Zero-sum game**: UAV(user)는 비용을 최소화, 적 jammer(adversary)는 최대화하도록 동시 학습.
2. **외란을 force가 아닌 jamming으로**: 기존 연구는 물리적 힘(바람)을 외란으로 봤지만, 우리는 관측/통신 방해를 외란으로 본다.
3. **Log-barrier critic**: critic 학습을 MSE TD가 아닌 LP+log-barrier 방식으로 바꿔 안정성·overestimation 억제.

**기반 논문** (저자: Taeho Lee, Donghwan Lee @ KAIST):
- **RDDPG** (arXiv:2502.21057): zero-sum game + TD3 + Crazyflie. **환경/state/action/cost의 청사진.** 외란 억제 = cost에서 **빼기**(additive).
- **MMDDPG** (arXiv:2603.12110): 외란 억제를 fractional objective `J1/J2`로. RDDPG의 발전형. **Phase 2.5에서 도입.**
- **Log-barrier LP** (ICLR 2026): critic을 LP+log-barrier로 학습. **Phase 3의 근거.**

**두 외란 억제 방식의 관계 (중요)**:
- RDDPG(additive): `c = c̃ − η²‖w‖²` — H∞ 조건의 등가변환.
- MMDDPG(fractional): `J = J1 / J2` — H∞ norm 직접 구현.
- 둘은 같은 H∞에서 출발한 다른 구현. 본 연구는 additive로 시작(Phase 1)해 fractional로 확장(Phase 2.5).

---

## 1. 환경 사실관계 (검증 완료 — gym-pybullet-drones)

저장소: `https://github.com/utiasDSL/gym-pybullet-drones` (로컬 설치됨)

- **드론 모델**: `DroneModel.CF2X` = Crazyflie 2.0. urdf: `gym_pybullet_drones/assets/cf2x.urdf` (질량 0.027kg, arm 0.0397m, kf=3.16e-10, km=7.94e-12 — RDDPG 논문 Appendix A.1과 일치).
- **단일 UAV RL 환경**: `gym_pybullet_drones/envs/HoverAviary.py` (BaseRLAviary 상속).
- **multi-UAV RL 환경**: `gym_pybullet_drones/envs/MultiHoverAviary.py` (Phase 4).
- **환경 기본 관측 (ObservationType.KIN) — 12차원**:
  `[x,y,z, roll,pitch,yaw, vx,vy,vz, ωx,ωy,ωz]` (+ action buffer).
  **주의: quaternion이 아니라 rpy(오일러각)이다.** `BaseRLAviary._computeObs()`.
- **RDDPG state (13차원) ≠ 환경 기본 관측**:
  RDDPG는 위 기본 관측을 그대로 쓰지 않고, **raw 상태에서 직접 재구성**한다.
  `x_k = [e^p(위치오차 3), e^v(속도오차 3), q(quaternion 4), ω(각속도 3)]`.
  즉 위치→위치오차, 속도→속도오차로 바꾸고 rpy 대신 **quaternion**을 쓴다.
  raw quaternion은 `BaseAviary._getDroneStateVector()`에서 얻는다.
- **행동 (ActionType.RPM)**: 4차원, 범위 **`[-1,1]`**. actor 출력은 tanh로 `[-1,1]`.
  RPM 변환은 환경이 담당(`rpm = HOVER_RPM*(1+0.05*action)`) — actor가 RPM 절대값을 내지 않는다.
- **외란 주입 지점(force용)**: `BaseAviary._physics()`의 `p.applyExternalForce(...)`.
  wrapper에서 매 step 주입. **매 물리스텝 리셋되므로 매번 재주입.**
- **Phase 1 cost**: 환경 reward를 **사용하지 않는다**. RDDPG 논문 Section 5.3 cost를 직접 계산한다.
  (기존 문서의 "cost = -reward" 지침은 삭제됨 — 커스텀 cost와 양립 불가.)

---

## 2. RDDPG 구현 사양 (Phase 1의 레시피)

### State (Section 5.1)
`x_k = [e^p(3), e^v(3), q(4), ω(3)]` (13차원), `e^p = p_target − p`, `e^v = v_target − v`.
**마지막 4 타임스텝을 stacking → 신경망 입력 13×4 = 52차원.** (DQN 방식)

### Action (Section 5.2)
- user `u_k ∈ [-1,1]^4` (tanh 출력, 환경이 RPM 변환).
- adversary `w_k = [wx,wy,wz] ∈ R^3` = body frame x,y,z 방향 외력.
- 외란 clip: **학습 [-0.1,0.1]**, 평가 [-0.2,0.2].

### Cost (Section 5.3 + Appendix A.2) — ★부호 주의★
```
c = c̃ − η²·‖w‖²        ← 반드시 "빼기". adversary가 c를 최대화하므로,
                          빼기여야 외란을 키울수록 손해 → 자기억제.
                          (기존 문서의 "+η²‖w‖²"는 오류: 억제가 폭주로 뒤집힘)
c̃ = cp + cv + cρ + ctr
  cp = α·‖e^p‖²,  α=10
  cv = β·‖e^v‖²,  β=1
  cρ = ε·‖ρ‖²,   ε=1   (roll,pitch,yaw 크기)
  ctr = ζ if ‖e^p‖≥5 or |roll|,|pitch|≥π/2 else 0,  ζ=1000
```

### Hyperparameters (Appendix A.3)
- αactor(user)=1e-4, βactor(adversary)=1e-4, αcritic=1e-3
- batch |B|=256, γ=0.99, **탐험 noise = Gaussian N(0,σ), σ=0.2** (OU 아님 — TD3 계열)
- η(외란 norm 계수)=10, soft update τ=0.005
- **delayed policy update d=2** (TD3 표준), target smoothing clip δ

### 알고리즘 (RDDPG = TD3 기반)
- 네트워크: online actor πθ, μϕ + target πθ', μϕ' + twin online critic Qψ1, Qψ2 + twin target.
- **critic loss (MSE TD)**: `L = (1/|B|) Σ (y − Qψi(x,u,w))²`, i∈{1,2}
  - target: `y = c + γ·min_i Qψi'(x', ũ, w̃)` (**x'가 terminal이면 y = c**)
  - `ũ = πθ'(x') + clip(ε1,−δ,δ)`, `w̃ = μϕ'(x') + clip(ε2,−δ,δ)`, ε1,ε2~N(0,σ)
- **actor loss**: `L_actor = (1/|B|) Σ Qψ1(x, πθ(x), μϕ(x))`
  - user: `θ ← θ − αactor ∇θ L_actor` (descent)
  - adversary: `ϕ ← ϕ + βactor ∇ϕ L_actor` (**ascent — 부호 반대**)
  - delayed: actor·target은 d스텝마다 갱신.

---

## 3. 단계별 목표

### ── Phase 1: RDDPG 재현 (baseline 확보) ──

**목표**: RDDPG를 gym-pybullet-drones에서 재현, force 외란 하 목표 추종 학습.

**할 일**:
1. raw 상태에서 13차원 오차형 state 재구성(quaternion 사용) + 4-timestep stacking.
2. RDDPG cost(Section 5.3) 직접 계산. **환경 reward 미사용.**
3. adversary 외란 `w∈R^3`를 `p.applyExternalForce(drone_id,-1,forceObj=w,posObj=[0,0,0],flags=p.LINK_FRAME,physicsClientId=CLIENT)`로 매 step 주입.
4. TD3 기반 RDDPG: twin critic, delayed update(d=2), target smoothing, **cost 부호 c̃−η²‖w‖²**.

**검증 기준 (★강화됨★ — cost 수렴만으로 부족)**:
1. episode cost 수렴.
2. **robustness 비교**: 학습된 RDDPG vs adversary 없이 학습한 plain TD3를,
   **학습 때 못 본** 랜덤 외란 [-0.2,0.2] 하에서 500 에피소드 평가.
   RDDPG의 평균 cost·분산이 TD3보다 낮아야 통과.
3. **adversary 외란 크기 ‖w_k‖ 로그 확인**: 상태에 따라 전략적으로 변동해야 정상.
   clip 경계(0.1)에 상시 고정 = cost 부호 오류 또는 η 부족 신호.

**산출물**: `envs/adversarial_drone_env.py`, `algos/rddpg.py`, `train_phase1.py`, `eval/robustness_compare.py`

---

### ── Phase 2: Jamming을 외란으로 (핵심 신규성 1) ──

**목표**: 외란을 force → jamming(관측 훼손)으로 교체. Cognitive EW = 학습하는 jammer.

**설계 결정 (확정)**:
- **연속형 유지** (gym-pybullet 연속 기반).
- **권장 방식: GPS/위치 재밍** — adversary가 위치오차 관측만 훼손:
  `õ = [e^p + μϕ(·), e^v, q, ω]`, `μϕ ∈ R^3` (위치 왜곡 벡터).
  - user는 **훼손된 위치**를 보고 행동하지만, cost는 **진짜 위치**로 평가.
  - dynamics 불변 → `applyExternalForce` 불필요, `step()` 반환 obs만 가공.
  - jamming 비용: `J2 = ‖μϕ(·)‖²` (위치 왜곡 크기). cost의 −η²‖w‖² 항을 이걸로 대체.

**정보 비대칭 (명시)**:
- adversary: 진짜 상태 관측(god-view, worst-case 재밍).
- user: 훼손된 관측만.

**POMDP 대응 — asymmetric actor-critic (★핵심★)**:
- 문제가 POMDP가 됨(user가 진짜 상태 모름). DPG 이론은 MDP 전제라 긴장 발생.
- 해법: **actor는 훼손 관측으로 행동, critic은 학습 시 진짜 상태 사용**(시뮬레이터라 가능).
  critic은 배포 시 불필요하므로 특권 정보 사용 OK. critic 학습의 이론 토대가 MDP로 유지됨.

**Replay buffer 스키마 변경 (Phase 1과 다름)**:
- 저장 튜플: `(진짜상태 x, 훼손관측 õ, u, w, c, x', õ')`.
  진짜상태=critic용, 훼손관측=actor용.

**외란 clip 재정의**: force(뉴턴)가 아니라 위치 왜곡(미터). 예: 드론 크기의 N배까지. 새로 설정.

**검증 기준**: 학습된 정책이 unseen 위치 재밍 하에서 plain 정책보다 추종 안정. adversary 왜곡 벡터가 전략적으로 변동.

**산출물**: `envs/jamming_drone_env.py`, `algos/rddpg_asym.py` (asymmetric critic)

---

### ── Phase 2.5: Fractional Objective 도입 (MMDDPG) ──

**목표**: additive(RDDPG) → fractional(MMDDPG)로 actor objective 전환.

**바꾸는 것**:
- 외란 critic Qψ2(외란 에너지 J2 추정) 추가 (비용 critic Qψ1과 별도).
- actor objective: `J = J1/J2` → log 변환 `L = ln J1 − ln J2`.
- mini-batch gradient: 분모를 `M(Q)+ε`로 정규화(stop-gradient).

**검증 기준**: additive vs fractional을 동일 외란 하 비교. adversary 폭주 억제·학습 안정성에서 fractional이 동등 이상.

**산출물**: `algos/mmddpg_jamming.py`

---

### ── Phase 3: Log-barrier critic (핵심 신규성 2) ──

**목표**: critic loss를 MSE TD → log-barrier로 교체.

**바꾸는 것 (φ(z) = −ln(−z))**:
```
L(ψ) = (1/|B|) Σ [ Qψ(x,u,w) + η_lb·φ( g ) ]
  g = c + γ·Qψ(x', πθ(x'), μϕ(x')) − Qψ(x,u,w)   (반드시 g < 0)
  x'가 terminal이면 g = c − Qψ(x,u,w)             (γ항 제거 — 명시)
```
- target network 제거 가능(log-barrier LP는 target 없이 안정).
- policy evaluation 형태 → next action은 현재 정책(max 아님).

**구현 시 반드시 주의**:
1. **Feasibility(NaN)**: 초기 critic이 엉터리면 g>0 → ln 폭발.
   - Q 초기화 크게(strictly feasible), 또는 **SoftPlus barrier로 대체(권장 기본값)**.
2. **★ζ=1000 페널티 함정★**: 추락 스텝에서 c가 1000으로 튀면 g>0 위험.
   대응 중 택1: (a) 페널티를 연속·완만하게 재설계, (b) 페널티 스텝만 MSE로 처리하는 hybrid,
   (c) SoftPlus barrier 전면 사용.
3. **terminal 처리**: 위 식의 terminal 분기 반드시 구현(추락 종료가 잦아 자주 밟음).
4. **η_lb annealing**: 처음 크게(안정)→점점 축소(정확).
5. **Zero-sum 위험**: adversary가 c를 키우면 g>0 쪽으로 밀려 feasibility 위협. 모니터링 로그 필수.
6. **적용 대상**: 비용 critic 우선. 외란 critic은 MSE 유지도 고려.

**TD3 twin critic과의 관계 (ablation 축)**: log-barrier가 overestimation을 구조적으로 억제 →
twin critic 불필요 가능. "DDPG+log-barrier vs TD3+MSE" 비교.

**산출물**: `algos/rddpg_logbarrier.py`

---

### ── Phase 4: Multi-agent 확장 (가능하면) ──

**목표**: 단일 UAV → 2~3대 협력 정찰.

**할 일**:
1. `MultiHoverAviary` 기반 num_drones=2(또는 3).
2. parameter sharing 여부·centralized critic 구조 결정(CTDE: centralized training, decentralized execution).
3. adversary 구조: 단일 jammer(전체 공격) vs UAV별 jamming.
4. cost 재설계: tracking → 공간 커버리지(occupancy measure 균등성).
5. communication jamming 결합: adversary가 UAV 간 통신 그래프 차단.

**주의**: single→multi는 critic 구조 수정 필요(centralized critic + decentralized actor).

**산출물**: `envs/multi_jamming_recon_env.py`, `algos/multi_rddpg_logbarrier.py`

---

## 4. 권장 디렉토리 구조

```
project/
├── envs/
│   ├── adversarial_drone_env.py     # Phase 1: force 외란
│   ├── jamming_drone_env.py         # Phase 2: jamming(위치 재밍)
│   └── multi_jamming_recon_env.py   # Phase 4
├── algos/
│   ├── networks.py
│   ├── replay_buffer.py             # Phase 2부터 asymmetric 스키마
│   ├── rddpg.py                     # Phase 1
│   ├── rddpg_asym.py                # Phase 2 (asymmetric critic)
│   ├── mmddpg_jamming.py            # Phase 2.5 (fractional)
│   ├── rddpg_logbarrier.py          # Phase 3
│   └── multi_rddpg_logbarrier.py    # Phase 4
├── eval/
│   └── robustness_compare.py        # RDDPG vs TD3 unseen 외란 평가
├── train_phase1.py … train_phase4.py
└── utils/
    ├── logger.py                    # cost, critic loss, ‖w‖ 추이, barrier feasibility
    └── eval.py
```

---

## 5. 구현 시 일반 주의사항

- **부호 일관성**: 비용 최소화. **cost는 c̃ − η²‖w‖²**(빼기). user descent, adversary ascent.
- **탐험 noise**: Gaussian(TD3 계열). OU 아님.
- **actor 출력**: `[-1,1]`(tanh), RPM 변환은 환경 몫.
- **applyExternalForce**: force(Phase 1)에서만. 매 물리스텝 재주입.
- **Phase 2부터 관측 훼손**: `step()` 반환 obs 가공. buffer는 진짜상태+훼손관측 둘 다 저장.
- **재현성**: seed 고정, 다중 seed 평균±표준편차(논문 10 seeds).
- **검증 우선**: 각 Phase 검증 기준 통과 후 진행. 특히 Phase 1은 robustness 비교까지.
- **로깅**: episode cost, critic loss, **‖w_k‖ 추이**, (Phase 3) barrier feasibility 위반 횟수.

---

## 6. 첫 작업 지시

**지금 상황: Phase 1 "완료" 주장 → 아래 재검증부터.**

Phase 1 재검증 체크리스트 (Phase 2 진입 전 필수):
1. **cost 부호**: 코드가 `c̃ − η²‖w‖²`인지 (문서 원본 오기 `+` 확인).
2. **‖w‖ 로그**: clip 경계 상시 고정이면 부호/η 문제.
3. **robustness 비교**: RDDPG vs plain TD3, unseen 외란 [-0.2,0.2], 500 에피소드.
4. **state**: 13차원(quaternion, rpy 아님) × 4 stacking = 52차원.
5. **탐험 noise**: Gaussian인지.

재검증 통과 후 Phase 2 진행. **한 번에 다 짜지 말고 단계별로 돌려보며 진행.**
