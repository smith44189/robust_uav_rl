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

---

# 추가로 받아야 할 논문

문서가 인용하는데 이 폴더에 **없는** 것을 기계적으로 뽑았다(`*.md` 전체 대상).

## ★★★ 필수 — 없으면 방법론이 성립하지 않는다

`발표자료_수정안_2026-08-21.md` §5가 "반드시 추가"로 지정한 것들. 백본과 주 결과의 근거인데
현재 References에 아예 없다.

| 논문 | 왜 필요한가 | 찾는 곳 |
|---|---|---|
| Fujimoto et al., **TD3** (ICML 2018) | **우리 백본이다.** twin critic·지연 갱신·타깃 스무딩이 전부 여기서 온다 | arXiv:1802.09477 |
| Lillicrap et al., **DDPG** (ICLR 2016) | TD3의 전신. 결정론적 액터-크리틱 | arXiv:1509.02971 |
| Silver et al., **DPG** (ICML 2014) | 결정론적 정책 그래디언트 정리. "DPG 이론은 MDP를 전제한다"는 우리 논증의 출발점 | PMLR 32 |
| Tobin et al., **Domain Randomization** (IROS 2017) | **모서리 DR이 주 결과의 절반이다.** 적대자만으로는 baseline보다 나쁘다 | arXiv:1703.06907 |

## ★★ 평가 프로토콜의 근거 — `Phase2_평가설계_근거.md`가 전적으로 의존

BR 평가와 DR baseline 설계의 논거 전체가 이 6편에서 나오는데 한 편도 없다.

| 논문 | 무엇의 근거인가 | 찾는 곳 |
|---|---|---|
| Gleave et al., *Adversarial Policies* (ICLR 2020) | "고정 정책은 새로 학습한 적대자에게 무너진다" — BR 평가의 필요성 | arXiv:1905.10615 |
| Vinitsky et al., *Robust RL using Adversarial Populations* | 공동학습 적대자 재사용 = co-adaptation 낙관 편향. **문서에서 7회 인용** | arXiv:2008.01825 |
| Zhang et al., **SA-MDP** (NeurIPS 2020) | 관측 교란 적대자의 MDP 정식화 — 우리 privileged POMDP의 이론적 사촌 | arXiv:2003.08938 |
| Zhang et al., **ATLA** (ICLR 2021) | "학습된 적대자로 훈련하고 학습된 최적 공격자로 평가" 프로토콜 | arXiv:2101.08452 |
| Sun et al., **PA-AD** (ICLR 2022) | "worst-case는 최강 공격자를 학습시켜 재야 한다" | arXiv:2106.05087 |
| Lanctot et al., **PSRO/NashConv** (NeurIPS 2017) | exploitability가 강건성 척도라는 게임이론 근거 | arXiv:1711.00832 |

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

- **가진 것 15편**: 게임 정식화·비대칭 크리틱·위협 모델 상수는 1차 출처가 다 있다.
  위협 모델 상수 3개는 원문에서 직접 확인했다.
- **가장 급한 결손은 TD3와 Tobin DR** — 백본과 주 결과의 절반인데 없다.
- **가장 위험한 결손은 평가 프로토콜 6편** — `Phase2_평가설계_근거.md`의 논거 전체가
  손에 없는 논문에 걸려 있다. 심사에서 "그 프로토콜의 근거는?"이 나오면 원문 없이 답해야 한다.
- **Hou 2024 / Guo 2019는 서지부터 확정해야 한다.** 문서가 박스 정당화에 쓰는데
  저자·연도·출처가 어디에도 없다.
