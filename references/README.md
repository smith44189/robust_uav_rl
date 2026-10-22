# 참고문헌

원본 메모는 [reference 정리.txt](reference%20정리.txt)에 있다. 이 파일은 그것을
폴더 구조·역할·검증 상태로 정리한 것이다.

각 항목의 **역할**은 "왜 인용했는가"다 — 심사에서 반드시 나오는 질문이라
`발표자료_수정안_2026-08-21.md` §5의 지침대로 한 줄씩 붙였다.

---

## 01_적대적RL_Hinf — 게임 정식화와 기반 알고리즘

| 논문 | 역할 |
|---|---|
| Başar & Bernhard, *H∞-Optimal Control and Related Minimax Design Problems* | 우리가 쓰는 suboptimal-H∞ 미분게임. `−η²‖μ‖²` 항의 출처 |
| Pinto et al., **RARL** (ICML 2017) | "외란을 학습하는 적대자로 모델링하는 zero-sum 게임" 프레임의 원조. DR 대비 비교 구조도 여기서 |
| Lee & Lee, **RDDPG** (arXiv:2502.21057) | 기반 알고리즘. 환경·state·action·cost의 청사진, 판정 지표(총비용 평균±표준편차) |
| **MMDDPG** (arXiv:2603.12110) | fractional objective `J1/J2`. Phase 2.5로 계획했다가 **교수님과 협의해 생략** |

## 02_비대칭_액터크리틱 — POMDP 하 크리틱 설계

| 논문 | 역할 |
|---|---|
| Pinto et al., *Asymmetric Actor Critic for Image-Based Robot Learning* (RSS 2017, arXiv:1710.06542) | 비대칭 구조의 원조. state-only 변형 — 우리 (b) `true`가 이 계열 |
| Baisero & Amato (AAMAS 2022, arXiv:2105.11674) | state-only critic은 일반적으로 biased, history-state critic이 unbiased |
| Lambrechts, Ernst & Mahajan (ICML 2025, arXiv:2501.19116) | privileged POMDP. 정당화되는 크리틱은 Q(s,a)가 아니라 **Q(s,z,a)** |

> ⚠ **이 세 논문의 처방을 우리는 따르지 않는다.** 확정 모델은 (c) `both`가 아니라
> (b) `true`다. 이유는 `Phase4_진입_전_현재모델_사양.md` §2.2-a — 크리틱이 μ를
> 행동 입력으로 이미 받으므로 õ를 직접 계산할 수 있고, 남는 잔차가 rate×창폭 =
> 0.1 m로 묶인다. 인용은 **"왜 안 따랐는지"를 설명하기 위해** 유지한다.

## 03_크리틱_학습법_logbarrier — 음성 결과

| 논문 | 역할 |
|---|---|
| Lee, Yang & Park, *Approximate LP for MDP with Log Barrier* (arXiv:2509.19800) | Phase 3에서 크리틱 손실로 시도 → **발산**. 실패 조건을 정량 규명해 음성 결과로 보고 (`Phase3_결과정리.md` §6) |

## 04_위협모델_GPS스푸핑 — 박스와 rate의 출처 ★

우리 위협 모델의 상수가 임의의 숫자가 아니라는 근거. **원문에서 직접 확인함**(2026-08-25).

| 논문 | 우리가 가져온 값 | 원문 확인 |
|---|---|---|
| Mohammadi et al., *GPS Spoofing Detection via Adaptive DBSCAN* (arXiv:2510.10766) | 크기 박스 ≤ 1.79 m | ✅ *"the displacement and speed thresholds are determined to be **1.79 meters** and **2.91 meters per second**"* |
| Jung, Hong & Yoon, *GPS Spoofing Attacks on AI-based Navigation in UAV* (arXiv:2506.08445, 고려대) | pull-off rate **1.0 m/s** | ✅ *"a change of **0.1 meters** can be made **every 0.1 seconds**"* (논문이 직접 유도) |
| Kerns, Shepard, Bhatti & Humphreys, *Unmanned Aircraft Capture and Control via GPS Spoofing* (UT Austin) | 은밀성의 정의 = 추정기 innovation 검정 통과 | ✅ NIS(normalized innovation squared) 정의와 은밀 포획 조건을 명시 (20건) |

> ### ★ 인용 각주의 산술을 고칠 것
> `발표자료_수정안_2026-08-21.md` §5의 각주가 이렇게 되어 있다:
> > *pull-off rate: 0.0003° per 30 samples ≈ 0.1 m per 0.1 s ⇒ r = 1.0 m/s*
>
> **중간 산술이 맞지 않는다.** 0.0003° × 111 km/° = 33.3 m이고 30 샘플(10 Hz 기준 3초)이면
> 약 11 m/s다. 원문에도 0.0003(실험 절)과 0.00003(유도 절) 두 값이 섞여 있다.
> **결론값 1.0 m/s 자체는 옳다** — 논문이 자기 문장으로 그렇게 유도한다. 각주는
> 중간 계산을 빼고 논문의 문장을 그대로 쓰는 것이 안전하다:
> > *pull-off rate: the source derives "0.1 m every 0.1 s" for covert spoofing ⇒ r = 1.0 m/s*
>
> `reference 정리.txt`의 메모에도 같은 자릿수 혼동이 있다.

> ### ★ 박스가 모델링 선택이라는 근거가 이미 손 안에 있다
> `Phase3.5_결과정리.md` §B.6과 `Phase4…사양.md` §8은 "Hou 2024에서 은밀하게 146 m
> 견인"을 근거로 **박스는 물리 한계가 아니라 게임 성립을 위한 모델링 선택**이라고
> 서술한다. 그런데 Hou 2024는 이 폴더에 없고 문서에 서지도 없다.
>
> **DBSCAN 논문이 같은 것을 보여준다**: *"approximately **141 meters**, with each step
> introducing a shift of **1.41 meters** — remaining within the system's detection
> threshold of 1.79 meters."* 즉 **스텝당 변위는 묶이지만 누적 변위는 안 묶인다**는
> 것이 이미 가진 1차 출처로 입증된다. 우리 박스 대각 1.446 m가 그 "스텝당 1.41 m"와
> 거의 같은 값이라는 점도 서술에 쓸 수 있다.

## 05_전자전_인지EW — 문제 배경

| 논문 | 역할 |
|---|---|
| *Cognitive Electronic Warfare: An AI Approach* | Cognitive EW 정의 — "학습하는 적" 프레이밍 |
| *Radar Jamming Decision-Making in Cognitive EW: A Review* | RL을 **재머(공격자)** 쪽에 쓰는 선행 연구 |
| *Deep RL Based Decision Making for Complex Jamming Waveforms* | 위와 동일 — 우리는 반대로 **방어자** 쪽에 쓴다는 대비 |

## 06_시뮬레이터_멀티에이전트

| 논문 | 역할 |
|---|---|
| Panerati et al., *Learning to Fly* (IROS 2021, arXiv:2103.02142) | 우리가 쓰는 시뮬레이터. Phase 4(멀티 UAV)의 직접 선행 |

> 실제 사용 버전은 upstream이 아니라 **learnsyslab fork @ `24fccff`** 다.
> [../README.md](../README.md)의 시뮬레이터 핀 참조.

## 07_심층RL_백본 — 우리 알고리즘의 뼈대

| 논문 | 역할 |
|---|---|
| Silver et al., *Deterministic Policy Gradient Algorithms* (ICML 2014) | 결정론적 정책 그래디언트 정리. **"DPG 이론은 MDP를 전제한다"** 는 우리 POMDP 논증의 출발점 |
| Lillicrap et al., *Continuous Control with Deep RL* (ICLR 2016, arXiv:1509.02971) | DDPG. 액터-크리틱 + 리플레이 + 타깃망 |
| Fujimoto et al., *Addressing Function Approximation Error in Actor-Critic Methods* (ICML 2018, arXiv:1802.09477) | **TD3 — 우리 백본.** 지연 정책 갱신 d=2·타깃 스무딩은 그대로 쓰고, **twin critic만 껐다** (비용 최소화에서는 min의 부호가 반대. `Phase3.5_결과정리.md` §11) |

## 08_평가프로토콜_worstcase — worst-case를 어떻게 재는가

BR(best-response) 평가 설계의 근거. **BR 자체는 이후 폐기하고 `worst_corner`(8모서리 전수)로
바꿨지만**(학습된 BR의 ‖μ‖가 0.351에 그쳐 손으로 짠 모서리 돌진 1.446보다 약했다),
"왜 시도했고 왜 버렸는가"를 쓰려면 이 계열이 필요하다.

| 논문 | 역할 |
|---|---|
| Lanctot et al., *A Unified Game-Theoretic Approach to Multiagent RL* (NeurIPS 2017, arXiv:1711.00832) | PSRO/NashConv. **exploitability가 강건성 척도**라는 게임이론 근거 |
| Gleave et al., *Adversarial Policies: Attacking Deep RL* (ICLR 2020, arXiv:1905.10615) | 잘 학습된 고정 정책도 새로 학습한 적대자에게 무너진다 → BR 평가의 필요성 |
| Vinitsky et al., *Robust RL using Adversarial Populations* (arXiv:2008.01825) | 공동학습 적대자 재사용 = co-adaptation 낙관 편향. adversary population은 우리의 미해결 과제이기도 하다 |
| Zhang et al., *Robust Deep RL against Adversarial Perturbations on State Observations* (NeurIPS 2020, arXiv:2003.08938) | **SA-MDP** — 관측 교란 적대자의 정식화. 우리 privileged POMDP의 이론적 사촌 |
| Zhang et al., *Robust RL on State Observations with Learned Optimal Adversary* (ICLR 2021, arXiv:2101.08452) | **ATLA** — "학습된 적대자로 훈련하고 학습된 최적 공격자로 평가" |
| Sun et al., *Who Is the Strongest Enemy?* (ICLR 2022, arXiv:2106.05087) | **PA-AD** — worst-case는 최강 공격자를 학습시켜 재야 한다 |

## 09_도메인_랜덤화 — 주 결과의 절반

| 논문 | 역할 |
|---|---|
| Tobin et al., *Domain Randomization for Transferring DNNs from Simulation to the Real World* (IROS 2017, arXiv:1703.06907) | DR의 원전. **모서리 DR이 없으면 적대적 학습 단독은 baseline보다 나쁘다**(24.97 vs 22.47) — DR은 적대자가 만든 방향 편식을 교정한다 |

> Peng et al., *Sim-to-Real Transfer with Dynamics Randomization* (ICRA 2018, arXiv:1710.06537)이
> 두 번째 표준 인용인데 아직 없다 (아래 3순위).


## 10_기만추정과_탐지채널 — Phase 5(경계와 탐지) ★2026-09-04 추가

Phase 5 에서 드론에게 **기만량 μ 를 추정할 능력**을 주면서 새로 필요해진 문헌.
자세한 표·인용문·검증상태는 [`10_기만추정과_탐지채널/README.md`](10_기만추정과_탐지채널/README.md).

| 논문 | 역할 | 원문 확인 |
|---|---|---|
| Chen, Y. et al., *GNSS Spoofing Detection via Self-Consistent Verification of Receiver's Clock State*, Sensors 26(2):397 (2026) | 우리 **검사 B**(위치 − ∫속도)와 구조가 같은 탐지기. **부분 채널 기만**(위치만 건드리고 도플러는 두기)을 명시 — 우리의 ρ=0 | ✅ |
| Gao & Li, *A Slowly Varying Spoofing Algorithm on Loosely Coupled GNSS/IMU…*, Sensors 22(12):4503 (2022) | 공격자 쪽 선행연구. **속도를 위치와 정합하도록 제약**(우리 ρ=1)하고 두 탐지기를 회피 | ✅ |
| Chen, Wen & Lei, *Optimization of covert spoofing parameters…*, Sci Rep 15:7285 (2025) | ★★문헌의 최신 은밀 공격이 **위치만 기만(v=0)** — 정확히 우리 ρ=0 이고, 그것으로 카이제곱 innovation 탐지기를 뚫는다 | ✅ |
| Zhang et al., *Robust Deep RL against Adversarial Perturbations on State Observations*, NeurIPS 2020 | 관측 교란 SA-MDP. 우리 정식화의 이론틀이자 4프레임(0.133초) 정책의 한계 근거 | ⚠ |
| Panda, Perrusquia & Guo, arXiv:2506.21129 (2025) | **가장 가까운 이웃.** UAV+GNSS기만+로버스트 RL — 단 **추정기가 없고 적대자도 학습되지 않는다** | ✅ |

> ★ 이 폴더의 핵심 결론: 우리가 쓰는 두 탐지 채널은 **각각 확립된 선행연구가 있다.**
> 기여는 탐지기 발명이 아니라 **공격자가 어느 채널을 정합하게 둘지 고르는 게임**을
> 정식화하고, 단일 채널 방어의 최악 이득이 0 임을 정량화한 데 있다.

---

# 추가로 받아야 할 논문

문서가 인용하는데 이 폴더에 **없는** 것을 기계적으로 뽑았다(`*.md` 전체 대상).

## ✅ 1·2순위 — 2026-08-25 확보 완료

`발표자료_수정안` §5가 "반드시 추가"로 지정한 백본·DR 4편과, 평가 프로토콜 6편을
받아 `07`·`08`·`09` 폴더에 넣었다. 10편 모두 1면에서 서지를 대조해 확인했다.
(Silver et al. DPG는 arXiv가 없어 INRIA HAL 판 `hal-00938992` 를 받았다.)

## ★ Phase 4 착수에 필요

| 논문 | 왜 | 상태 |
|---|---|---|
| **Hou 2024** — 은밀 견인 146 m | `Phase3.5` §B.6·`Phase4` §8의 **박스 논거가 이것에 의존**하는데 파일도 서지도 없다 | ⚠ **서지 미상 — 저자·연도·출처를 먼저 확정할 것.** 위 §04 참고: DBSCAN 논문의 141 m로 대체 가능 |
| **Guo 2019** — 은닉 조건 = 가속도 정합 | Phase 4 갈래 A(속도 기만 정합화)의 이론 근거. Hou 2024 경유로만 인용돼 있다 | ⚠ 서지 미상 |
| EKF / loosely-coupled INS-GNSS의 innovation(NIS) 검정 표준 문헌 | 갈래 A 설계에 필요. 현재는 Kerns et al.의 서술에만 의존 | 교재 수준 문헌 1편 |
| Peng et al., *Sim-to-Real Dynamics Randomization* (ICRA 2018) | DR의 두 번째 표준 인용 | arXiv:1710.06537 |

## △ 보조 — 있으면 좋음

| 논문 | 왜 | 찾는 곳 |
|---|---|---|
| *Beyond Worst-case Attacks* | 비지배 정책 집합 — nominal/robust trade-off 완화안 (`Phase2_결과정리.md` §10) | arXiv:2402.12673 |
| Ebi et al., *Informed Asymmetric Actor-Critic* | 비대칭 크리틱 계열 최신. `Phase2_수행계획서_v1.md`가 인용 | arXiv:2509.26000 |
| Timbers et al., *Approximate Exploitability* (IJCAI 2022) | exploitability 근사 계산 | IJCAI 2022 |
| *EW 101: A First Course in Electronic Warfare* | EW 기본 교재. `reference 정리.txt`에 있으나 파일 없음 | 단행본 |

---

## 정리하면

**가진 것 25편.** 게임 정식화·비대칭 크리틱·백본·평가 프로토콜·DR·위협 모델까지
1차 출처가 전부 갖춰졌다. 위협 모델 상수 3개(박스 1.79 m / rate 1.0 m/s / NIS)는
원문에서 직접 확인했다(§04).

**남은 결손은 셋뿐이고, 어느 것도 지금 작업을 막지 않는다:**

| 결손 | 성격 |
|---|---|
| Hou 2024 / Guo 2019 | **서지 미상.** 저자·연도·출처를 먼저 확정해야 한다. 박스 논거는 §04의 DBSCAN 141 m로 대체 가능하므로 급하지 않다 |
| EKF innovation(NIS) 표준 문헌 | Phase 4 갈래 A 설계 시점에 필요 |
| Peng / Beyond Worst-case / Ebi / Timbers / EW 101 | 보조. 없어도 논지가 성립한다 |

---

# 슬라이드(A4 References)와의 대조 — 2026-08-25

가장 최근 발표본의 A4 슬라이드를 폴더 현황과 맞춰 봤다. 슬라이드는
`발표자료_수정안_2026-08-21.md` §5의 권고가 이미 반영되어 있다
(DEEP RL BACKBONE · SIMULATOR · DOMAIN RANDOMIZATION 절 신설). 어긋나는 것 두 가지:

### ① log-barrier 논문이 슬라이드에서 빠져 있다

PDF는 `03_크리틱_학습법_logbarrier/`에 있는데 슬라이드에는 없다.
`발표자료_수정안` §5는 명시적으로 넣으라고 했다:

> `– Approximate LP for MDPs with Log-Barrier → tried for the critic loss; DIVERGED (reported as a negative result)`

Phase 3을 통째로 쓴 시도이고 실패 조건까지 정량 규명했으므로(`Phase3_결과정리.md` §6),
**음성 결과로 실어두는 편이 방어에 유리하다.**

### ② THREAT MODEL 주석의 중간 산술이 맞지 않는다

슬라이드 현재 문구:

> `→ covert drift 0.0003° / 30 samples ≈ 0.1 m per 0.1 s ⇒ rate r = 1.0 m/s`

0.0003° × 111 km/° = 33.3 m이고 30샘플(10 Hz 기준 3초)이면 약 11 m/s다.
원문에도 0.0003(실험 절)과 0.00003(유도 절)이 섞여 있다.
**결론값 1.0 m/s 자체는 옳다** — 논문이 자기 문장으로 그렇게 유도한다.
중간 계산을 빼고 논문 문장을 인용하는 편이 안전하다:

> `→ the source derives "0.1 m every 0.1 s" for covert spoofing ⇒ rate r = 1.0 m/s`

### 슬라이드 절 ↔ 폴더 대응

| 슬라이드 절 | 폴더 |
|---|---|
| COGNITIVE ELECTRONIC WARFARE | `05_전자전_인지EW` |
| THREAT MODEL | `04_위협모델_GPS스푸핑` |
| SIMULATOR | `06_시뮬레이터_멀티에이전트` |
| DOMAIN RANDOMIZATION | `09_도메인_랜덤화` |
| ROBUST ADVERSARIAL RL & H∞ | `01_적대적RL_Hinf` |
| DEEP RL BACKBONE | `07_심층RL_백본` |
| ASYMMETRIC ACTOR-CRITIC (POMDP) | `02_비대칭_액터크리틱` |
| *(슬라이드에 없음 — ①)* | `03_크리틱_학습법_logbarrier` |
| *(슬라이드에 없음 — BR 폐기로 논문 단계에서 필요)* | `08_평가프로토콜_worstcase` |
