# 10_기만추정과_탐지채널 — Phase 5(경계와 탐지)의 근거 문헌

조사일 **2026-09-04**. 이 폴더는 Phase 5에서 드론에게 **기만량 μ 를 추정할 능력**을
준 뒤 나온 두 발견의 선행연구를 담는다.

| | 우리가 측정한 것 |
|---|---|
| **발견 A** | 정합성 검사 채널이 정확히 두 개이고 상보적이다. 공격자가 어느 채널을 정합하게 둘지 고를 수 있으면 **단일 채널 탐지기의 최악 이득은 0**(실측 +3.9%, 잔차 기준 0.0~0.4%)이고, 두 채널을 융합해야 이득이 남는다(실측 +19.7%) |
| **발견 B** | 추정기에는 대역폭이 있어 최악 공격이 "모서리로 최대속도"가 아니라 **필터 대역에 맞춘 진동**이다. 20초 임무에서 반전 주기 8~10초에 내부 최적점 |

**기호 약속** — ρ = 기만이 속도(도플러) 채널에도 반영되는 비율 ∈ [0,1].
ρ=1 이면 위치·속도가 서로 정합, ρ=0 이면 위치만 끌고 속도는 정직하다.
(강화학습 관례상 s 는 상태를 뜻하므로 겹치지 않도록 ρ 를 쓴다.)

표기: **✅** = 원문을 직접 열어 확인함(인용문 포함). **⚠** = 검색 결과·초록 수준.
저장소 기존 규약(`references/README.md` §04 "원문에서 직접 확인함")을 따른다.

---

## 10-1. 두 탐지 채널 — 발견 A 의 선행연구

우리가 쓰는 두 잔차는 **새로 만든 것이 아니다.** GNSS 문헌에 각각 확립되어 있다.
이 점은 방어에 유리하다 — 탐지기를 발명한 것이 아니라 **기존 탐지기 둘을 게임에 넣은 것**이다.

| 논문 | 역할 | 원문 확인 |
|---|---|---|
| **Chen, Y. et al., "GNSS Spoofing Detection via Self-Consistent Verification of Receiver's Clock State", *Sensors* **26(2):397** (2026), DOI 10.3390/s26020397** | ★**우리 검사 B 와 구조가 동일한 탐지기.** 직접 추정한 양에서 그 변화율의 적분을 뺀다. 그리고 **부분 채널 기만**(위치만 건드리고 도플러는 두는 경우)을 명시적으로 다룬다 — 우리의 ρ=0 이 바로 그것이다 | ✅ 통계량 `δ_k = dt_k − dt_int,k`, `dt_int,k = dt_0 + Σ(df_k·Δt)`. *"spoofed signals inject pseudorange delays without proportional Doppler corruption"*; *"In partial-channel spoofing specifically, authentic and spoofed signals generate contradictory constraints"*. TEXBAT ds3 에서 P_fa=10% 일 때 검출확률 95.03% (VSQM 77.31%, MSCD 54.63% 대비) |
| **Gao, Y. & Li, G., "A Slowly Varying Spoofing Algorithm on Loosely Coupled GNSS/IMU Avoiding Multiple Anti-Spoofing Techniques", *Sensors* **22(12):4503** (2022), DOI 10.3390/s22124503** | ★**공격자 쪽 선행연구.** 두 탐지기(innovation sequence monitoring + parameter rationality check)를 동시에 피하는 저속 견인. **속도 편차를 위치 편차와 정합하도록 제약** — 즉 우리 표기로 **ρ=1 을 강제한 설계**다. 우리가 ρ 를 공격자의 자유변수로 푼 것과 대비된다 | ✅ *"gradually pull the positioning results of the coupled system and successfully avoid the detection of anti-spoofing techniques"*; *"the difference between position velocity and time (PVT) and real PVT is large, the user can detect spoofing by comparing with the measurement results"*. 66초에 약 30 m 견인, 검정통계량이 문턱 T_u=50 아래 유지 |
| "GNSS Spoofing Detection Based on Consistency Check of Velocities", *Chinese Journal of Electronics*, DOI 10.1049/cje.2019.01.006 | 속도를 **두 경로**(도플러 직접 / 의사거리 차분)로 구해 비교. 관측량 수준에서 본 우리 검사 B | ⚠ 초록만 |
| "Velocity Consistency Checking Based GNSS Spoofing Detection Method", IEEE (2023), doc. 10269041 | 위와 같은 계열의 최신판. DVD(direct velocity determination) 대 의사거리 기반 속도 비교 | ⚠ 초록만 |
| "Analysis of Kalman Filter Innovation Based GNSS Spoofing Detection Method for INS/GNSS Integrated Navigation System" | 우리 검사 A(GNSS−INS innovation)의 표준 정식화 | ⚠ 초록만 |

> **정리** — 검사 A(GNSS/INS innovation)와 검사 B(위치·도플러 자기일관성)는 각각
> 확립된 탐지기다. **둘을 동시에 갖지 않은 방어자가 채널을 고르는 공격자에게
> 얼마나 무력해지는지를 정량화한 연구는 이번 조사에서 찾지 못했다.**

---

## 10-2. 은밀 공격의 최적화 — 발견 B 의 선행연구

| 논문 | 역할 | 원문 확인 |
|---|---|---|
| **Chen, H., Wen, Z. & Lei, C., "Optimization of covert spoofing parameters for loosely coupled GNSS/INS systems based on improved genetic algorithm", *Scientific Reports* **15:7285** (2025-03-01), DOI 10.1038/s41598-025-91560-5** | ★★**발견 A 의 결정적 근거.** 은밀 기만을 제약 하 단일목적 최적화로 세우고 유전알고리즘으로 푼다. **그런데 이 논문의 공격은 위치만 기만하고 속도는 건드리지 않는다** — 정확히 우리의 **ρ=0** 이다. 그리고 그것으로 카이제곱 innovation 탐지기를 뚫는다. 즉 **문헌의 최신 은밀 공격이 바로 우리 검사 A 를 무력화하는 공격**이다 | ✅ *"**v** = **0** denotes that we only perform positional spoofing"*; 최적화 변수는 ECEF 위치 편차 (Δx^e, Δy^e, Δz^e) 뿐. ±20 m 목표를 약 120초에 달성, 카이제곱 통계량이 문턱 아래 유지되어 경보 없음. 알고리즘 실행 0.3초 이내 |
| Kerns, Shepard, Bhatti & Humphreys, *Unmanned Aircraft Capture and Control via GPS Spoofing* | 은밀성 = 추정기 innovation 검정 통과. **이미 `04_위협모델_GPS스푸핑` 에 있음** | ✅ (기존 확인분) |
| **Bar-Shalom, Y., Li, X.-R. & Kirubarajan, T., *Estimation with Applications to Tracking and Navigation: Theory, Algorithms and Software*, John Wiley & Sons** (초판 2001, ISBN 047141655X · 2004 판 ISBN 0471465216, 592쪽) | 공정잡음 Q 의 고전적 절충 — Q 가 작으면 기동을 못 따라가고 크면 잡음에 민감. 우리 Q 오조율(1e-4 → 1e-2)이 이 절충의 전형임을 설명 | ⚠ **부분 확인 (2026-09-08).** 출판사·판·ISBN·쪽수·장 목록은 확인. 해당 논의는 **6장 "Estimation for Kinematic Models"** (이산화 백색가속도 모형의 공정잡음 크기 선택) 또는 **11장 "Adaptive Estimation and Maneuvering Targets"** 로 좁혀졌으나, **절·쪽 번호는 원문 없이 단정하지 않는다** |
| **★Guo, Z., Shi, D., Johansson, K. H. & Shi, L., "Worst-case stealthy innovation-based linear attack on remote state estimation", *Automatica* **89** (2018) 117–124**, DOI 10.1016/j.automatica.2017.11.018 | ★★**우리 적대자 정식화의 이론적 근거.** 은밀성 제약(KL 발산) 하에서 최악 공격을 2단 최적화로 풀고, **최악 공격 정책이 영평균 가우시안 분포임을 증명한다** — 즉 최적 은밀 공격은 **결정론적이 아니다.** 이 프로젝트가 적대자를 가우시안으로 재정식화한 것(`adv_stochastic`, `gauss_s*` 실험)이 임시방편이 아니라 **이론적으로 옳은 방향**이라는 근거다. 은밀성 측도가 우리(잔차 예산)와 다르므로 "같은 결과"가 아니라 **"다른 은밀성 정식화에서도 확률적 공격이 최적"** 으로 인용할 것 | ✅ **2026-09-08 원문(PDF, KTH 저자 페이지) 확인.** 초록 원문: *"The Kullback–Leibler divergence is adopted as a stealthiness metric… It is proved that the worst-case attack policy is zero-mean Gaussian distributed and the numerical solution is obtained by semi-definite programming."* 저자 소속: HKUST / Harvard SEAS / KTH ACCESS |
| **Bai, C.-Z., Pasqualetti, F. & Gupta, V., "Data-Injection Attacks in Stochastic Control Systems: Detectability and Performance Tradeoffs"**, arXiv:1704.00748 | 은밀성 수준을 고정했을 때의 **성능 저하 상한**. 임의의 탐지 알고리즘에 대한 ε-은밀성을 정의하고 그 하에서 공격자가 낼 수 있는 저하를 정량화한다. 우리 "잔차 예산 안의 최악 공격" 정식화의 제어이론 쪽 대응물 | ⚠ **초록만 확인 (2026-09-08).** 저자 순서·제목·초록은 arXiv 에서 확인. **학술지 게재본 서지는 미확인** — 인용 시 arXiv 판으로 쓰거나 게재본을 별도 확인할 것 |

> ### 검색 요약이 틀렸던 사례 — 기록해 둔다
> 처음 검색했을 때 요약에 *"매우 작은 기만 진폭이 반드시 탐지를 피하는 것은
> 아니며, 탐지 회피를 최대화하는 최적 기만 수준이 존재한다"* 는 취지의 문장이
> 나왔고, 이것이 Chen et al. 2025 의 주장인 것처럼 보였다. **원문을 열어 확인한
> 결과 그런 서술은 없다** — 검색엔진이 여러 출처를 종합해 만든 문장이었다.
> 따라서 **우리 발견 B(내부 최적 반전주기)의 직접 선행연구는 아직 없다.**
>
> 교훈: 검색 요약을 인용 근거로 쓰지 말 것. 이 폴더의 ⚠ 항목은 전부 같은 위험을
> 갖고 있으므로 논문에 쓰기 전에 하나씩 원문을 열어야 한다.

---

## 10-3. 관측 교란 로버스트 RL — 우리 정식화의 이론적 위치

| 논문 | 역할 | 원문 확인 |
|---|---|---|
| **Zhang, H., Chen, H., Xiao, C., Li, B., Liu, M., Boning, D. & Hsieh, C.-J., "Robust Deep Reinforcement Learning against Adversarial Perturbations on State Observations", NeurIPS 2020 (Spotlight)**, arXiv:2003.08938 | ★**우리 설정의 정확한 이론틀.** 적대자가 동역학이 아니라 **관측**을 교란하는 SA-MDP. **가장 유용한 것은 Theorem 3 이다**: *"There exists an SA-MDP and some stochastic policy π ∈ Π_MR such that we cannot find a better deterministic policy π′ ∈ Π_MD"* — 즉 SA-MDP 에서는 **확률적 정책이 모든 결정론적 정책을 엄격히 이길 수 있다.** 우리 사용자 액터는 결정론적(DDPG 계열)이므로 이것이 직접적인 한계 근거다. Theorem 4 는 *"Under the optimal ν*, an optimal policy π* ∈ Π_MR does not always exist"* 이고, 기제는 **상태 간 가치의 절충**(어떤 정책도 모든 상태의 가치를 동시에 최대화할 수 없다)이다 | ✅ **2026-09-08 원문(PDF) 확인** |
| **Panda, D.K., Perrusquia, A. & Guo, W., "Curriculum-Adapted Robust RL for UAV Deconfliction in Adversarial Environments", arXiv:2506.21129 (2025-06-26, v2 2026-06-02)** | ★**가장 가까운 이웃.** UAV + GNSS 기만 + 로버스트 RL. **결정적 차이 둘**: (1) 기만 추정기·탐지기가 **전혀 없고** 로버스트 정책만 씀, (2) 적대자가 **학습되지 않음**(고정·동적 스크립트 공격) | ✅ arXiv abs 확인. *"No spoof detector or estimator"*; 고정 기만에서 임무 성공률 near-perfect 대 기준선 20~56% |
| "The Curious Price of Distributional Robustness in RL", arXiv:2305.16589 (*Operations Research* 2025) | 로버스트성의 대가를 정량화하는 틀. 우리의 "평상시 +16%, 최악 −20%" 절충을 놓을 자리 | ⚠ 초록만 |

> **⚠ 이 항목의 옛 서술을 정정한다 (2026-09-08, 원문 PDF 확인).**
>
> 옛 서술: *"핵심 정리: under an optimal adversary, a stationary and Markovian optimal
> policy may not exist — 우리 정책이 0.133초 이력(4프레임)만 갖는다는 한계가 왜
> 본질적인지를 설명한다"*. **세 가지가 틀렸다.**
>
> 1. **저자 목록에 Mingyan Liu 가 빠져 있었다.** 정확한 순서는 Huan Zhang, Hongge Chen,
>    Chaowei Xiao, Bo Li, **Mingyan Liu**, Duane Boning, Cho-Jui Hsieh.
> 2. **Theorem 4 는 기억·이력 길이에 관한 정리가 아니다.** Π_MR(정상 마르코프 무작위화
>    정책류) **안에서** 최적 정책이 존재하지 않을 수 있다는 것이고, 그 기제는 논문의
>    말대로 *"sometimes we have to make a trade-off between the value of states and no
>    policy can maximize the values of all states"* — **상태 간 파레토 절충**이다.
>    이력을 늘리면 해결된다는 주장은 논문에 없다. 4프레임 스택의 한계를 이 정리로
>    정당화하면 **인용 과잉**이다.
> 3. **Assumption 1 이 우리 적대자를 배제한다.** 원문: *"Assumption 1 (Stationary,
>    Deterministic and Markovian Adversary). ν(s) is a deterministic function ν: S→S
>    which only depends on the current state s, and ν does not change over time. …
>    We leave the formal analysis of non-Markovian, non-stationary adversaries as
>    future work."* 우리 평가 공격은 **주기 8~20초의 시간 의존 공격**이고 학습된
>    적대자도 μ 누적 상태에 의존하므로, Theorem 3·4 의 적용 범위 밖이다.
>    **논문에 쓸 때는 "우리 설정을 포괄하는 정리"가 아니라 "정상·마르코프 적대자에
>    한정된 결과이며 우리는 그 가정을 벗어난 영역을 다룬다"로 써야 한다.**
>
> **그래서 실제로 쓸 인용은 Theorem 3 이다** — 확률적 정책의 필요성. 우리 사용자
> 액터가 결정론적이라는 것이 (가정 안에서는) 이론적 불이익이므로, 향후 확률적 사용자
> 정책을 시험할 근거가 된다. (적대자 쪽은 이미 가우시안 재정식화를 시험했다.)

---

## ★우리 결과와의 관계 — 무엇이 새롭고 무엇이 아닌가

### 발견 A (두 채널 상보성)

| | |
|---|---|
| **이미 있는 것** | 두 탐지기 각각. 특히 Chen 2026 은 **부분 채널 기만**을 명시하고 우리 검사 B 와 같은 구조의 통계량을 쓴다. 공격자 쪽에서는 Gao 2022 가 속도를 위치와 정합시키고(ρ=1), **Chen 2025 는 정반대로 위치만 기만한다(ρ=0)** — 즉 **두 선택지가 문헌에 이미 따로따로 존재한다** |
| **새로워 보이는 것** | 그 두 선택지를 **한 공격자의 자유변수 ρ 로 통합**하고, 방어자가 채널을 하나만 가질 때 **최악 이득이 0 이 되는 것을 정량화**한 것. 그리고 이 게임을 적대적 RL 루프 안에 넣은 것. **논거가 강해졌다** — Gao 2022(ρ=1)와 Chen 2025(ρ=0)가 각각 다른 탐지기를 뚫는다는 것이 이미 발표되어 있으므로, "공격자가 둘 중 고를 수 있다"는 전제는 우리가 만든 가정이 아니라 문헌이 이미 보여준 사실이다 |
| **심사에서 나올 반론** | "속도 정합성 검사는 이미 있다" → Chen 2026·CJE 2019 를 **우리가 쓰는 탐지기의 출처로** 인용하고, 기여는 탐지기가 아니라 **채널 선택 게임**임을 명시 |

### 발견 B (대역폭 정합 진동 공격)

| | |
|---|---|
| **이미 있는 것** | 은밀 기만을 제약 하 최적화로 푸는 것(Chen 2025 — 다만 **단조 견인만** 다루고 반전은 없다), 은밀성 = innovation 검정 통과(Kerns), Q 의 고전적 절충(Bar-Shalom) |
| **새로워 보이는 것** | **반전 주기**를 공격 매개변수로 놓고 내부 최적점을 실측한 것. Chen 2025 원문 확인 결과 그 논문에는 최적 기만 수준·반전 관련 서술이 없다. 문헌은 대체로 **단조 견인**을 가정한다 |
| **심사에서 나올 반론** | "Q 를 잘 맞추면 되지 않나" → 우리가 이미 답을 갖고 있다: Q 를 1e-4~1e0 전 구간 훑어도 **단일 채널로는 이득 0.0~0.4%** 다. Q 는 발견 B 를 완화하지만 발견 A 는 해결하지 못한다 |

---

## 찾지 못한 것

이번 조사(WebSearch 6회 + 원문 fetch 4회)에서 **찾지 못한** 것들:

1. 공격자가 **어느 관측 채널을 정합하게 유지할지 고르는** 것을 명시적 전략변수로 놓은 GNSS 기만 연구
2. 단일 채널 탐지기의 **최악의 경우 이득이 0(또는 음수)** 임을 보인 연구
3. 기만 **추정기를 루프에 넣은** 적대적 강화학습 (Panda 2025 는 추정기가 없음)
4. 필터 대역폭에 맞춘 **진동형** 기만 프로파일 (문헌은 대체로 단조 견인을 가정)

> ⚠ **단, 못 찾은 것이 없다는 뜻은 아니다.** 이 분야는 GNSS·제어·ML 세 커뮤니티에
> 흩어져 있고 용어가 다르다. 위 4항목은 "이번 검색 범위에서 안 보였다"는 약한 근거일
> 뿐이며, 논문 서론에 신규성 주장으로 쓰기 전에 최소한 (a) IEEE Xplore 의
> velocity consistency 계열 전문, ~~(b) FDI/stealthy attack 계열 서베이 한 편~~ **(b) 완료 — Guo 2018 / Bai 2017**,
> ~~(c) SA-MDP 원문을 더 확인해야 한다.~~ **(c) 확인 완료 (2026-09-08).** (Chen 2025 원문도 확인 완료.)

---

## 다음 조사에서 채울 것

- [x] ~~Chen, Wen & Lei 2025 원문~~ — **2026-09-04 확인 완료.** 위치만 기만(ρ=0), 최적 기만 수준 서술 없음
- [~] Bar-Shalom 교과서 — **2026-09-08 부분 확인.** 출판사·판·ISBN·쪽수·장 목록 확보, 6장/11장으로 좁힘. **절·쪽은 원문 필요** (도서관 또는 전자책)
- [x] ~~Zhang et al. NeurIPS 2020 원문에서 SA-MDP 비존재 정리의 정확한 진술~~ — **2026-09-08 확인 완료.** Theorem 3·4 와 Assumption 1 을 원문에서 인용, 옛 서술 3건 정정 (위 표 아래 주석)
- [x] ~~stealthy FDI 계열 서베이~~ — **2026-09-08 확인 완료.** Guo et al. *Automatica* 89(2018)117–124 (원문 PDF 확인, ★최악 공격이 영평균 가우시안임을 증명) + Bai, Pasqualetti & Gupta arXiv:1704.00748 (초록 확인). 서베이보다 **정리가 있는 원논문**이 우리 정식화에 더 직접적이었다
- [x] ~~MDPI `s26020397` HTTP 403~~ — **해결.** PMC 판(PMC12845604)으로 본문 확인 완료. 인용 시 DOI 10.3390/s26020397 과 PMC12845604 를 병기할 것
