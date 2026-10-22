# 기존 일반 정리로의 환원 감사

2026-10-15. 검토자: `/root/literature`. 이 문서는 신규성 확인서가 아니다. 기존 증명·자료는 수정하지 않았고 새 실험을 실행하지 않았다. 함께 저장한 JSON에 확인한 판본, 원문 범위와 입력 해시를 기록했다.

**판정:** 현재 결과 전체가 아래 정리 하나의 직접 corollary라는 증거는 확보하지 못했다. 그러나 `e_n/sqrt(eta)` 민감도, 그로 인한 `1/(eta epsilon^2)` 두 점 하한, 안전여유를 줄인 뒤 anchor와 섞는 절차, 알려진 모델에서의 conic 최적화는 일반 원리로 설명된다. 이들을 새 학습 원리로 제시하면 기여가 과장된다. 남은 구체적 후보는 **비퇴화 최적해를 가정하지 않고, 변하는 q와 실제 배치를 포함한 모델 클래스 전체에서 두 오차의 전달 계수와 동일 η 비교값을 명시하는 문제별 정리**다. 이 차이가 출판 가능한 신규성인지는 아직 확인되지 않았다.

## 1. 먼저 인정해야 하는 기존 결과

원래 correlated-proxy 논문의 Theorem 3은 유한 표본 occupancy-ratio 오차를, Theorem 4는 조건부 policy-gradient 정지점 수렴을 제공한다. Appendix I의 robust-value-regret 제안과 이 학습 결과를 구별해야 한다. 그 논문이 q를 항상 알고 있거나 학습 보장이 없다고 서술하면 틀린다. 기존 [문헌 감사](../joint_regime_varying_q_2026-10-14/literature_joint_regime.json)에서 원문·공식 ICLR 2026 판본을 확인했다. [Liu–Sun–Zheng 원문](https://arxiv.org/html/2604.12086v1)

기존 Vaswani–Yang–Szepesvari의 엄격한 CMDP 정리와 Hutchinson–Turan–Alizadeh의 안전집합 erosion/sharpness 정리는 계속 유효한 가장 가까운 비교다. 각각 역 Slater-margin 비용과 기하에 따른 보수화 비용이 이미 알려졌음을 뜻한다. 아래 네 원전은 그 ledger를 넓힌 추가 비교다.

## 2. 추가 확인한 네 원전과 직접 적용 조건

| 원전·확인 범위 | 실제 보장 | 현재 문제에 대입할 때 필요한 것 |
|---|---|---|
| Bonnans–Ramírez, *Perturbation analysis of second-order cone programming problems*, Mathematical Programming, 2005-07-14. Definitions 16,22,23 및 Theorems 24,29,30. | C² nonlinear SOCP에서 비퇴화와 곡률항을 포함한 강한 2차조건으로 KKT strong regularity를 특징짓는다. 국소 해의 Lipschitz 안정성이 핵심이다. | η마다 비퇴화·2차조건을 검증하고 상수의 η 의존성을 계산해야 한다. 같은 정리에서 η→0의 균일 상수가 자동으로 나오지는 않는다. [출판 정보](https://link.springer.com/article/10.1007/s10107-005-0613-4), [저자 업로드 원문](https://www.researchgate.net/publication/220589225_Perturbation_analysis_of_second-order_cone_programming_problems) |
| Camilleri et al., *Active Learning with Safety Constraints*, NeurIPS 2022. §1.1, Theorem 1, Corollary 2, supplement Theorem 14. | 알려진 유한 feature 집합과 선형 보상·안전 관측에서 안전 gap과 최적성 gap을 함께 고려한다. 출력은 ε-relaxed-safe이고 원래 안전집합의 최적해와 비교한다. 탐색 중 안전은 요구하지 않는다. | 전이 한 번이 nonlinear F와 R의 unbiased 선형 관측은 아니다. threshold를 η로 옮겨도 출력은 η+ε-safe여서 목표와 다르다. 타이트닝 후 comparator 손실, policy discretization, nonlinear remainder가 필요하다. [공식 원문](https://proceedings.neurips.cc/paper_files/paper/2022/file/d6929af3791b2cec21c136b573aa87f2-Paper-Conference.pdf) |
| Chen–Wen–Hu–Huang, *Robust Reinforcement Learning with General Utility*, NeurIPS 2024. Proposition 1, Assumptions 1–8, Theorems 2–3. | 제약 문제를 extended-value utility로 표현한다. Smooth utility 정지점 표본 보장과, 추가 s-rectangular polyhedral ambiguity·정책경로 조건에서 전역 최적화 수렴을 별도로 제공한다. | Indicator 표현 자체는 smooth theorem을 만족하지 않는다. q(P)·정규화·V_r(P)가 함께 바뀌는 효용, 구조 제약으로 결합된 모델 집합, 동일 η 비교값의 통계적 전달은 추가 검증 대상이다. [공식 원문](https://proceedings.neurips.cc/paper_files/paper/2024/file/1533b2d13d0e0078fd193ec78ac3f8a5-Paper-Conference.pdf) |
| Liu–Wu–Summa–Zheng, *Robust General Utility for Reinforcement Learning*, arXiv:2608.03562v1, 2026-08-04. Proposition 2, Assumptions 1–6, Theorem 2, Appendix B.8/Theorem 5. 학회 게재 상태는 확인하지 않았다. | Utility ambiguity를 다룬다. Smooth/inner strongly-concave 조건의 정지점 보장뿐 아니라, 알려진 occupancy polytope에서 전역 saddle-gap 보장도 있다. | Hard norm/안전 indicator를 그대로 smooth 가정에 넣을 수 없다. 모델별 효용과 feasible polytope를 함께 추정하는 η 의존 PAC 정리로 쓰려면 별도 오차 전달과 전역 비교값 통제가 필요하다. [판본](https://arxiv.org/abs/2608.03562), [원문](https://arxiv.org/html/2608.03562v1) |

네 논문을 모두 같은 문제로 취급해서도 안 되고, 가정 차이만 나열해 신규성으로 취급해서도 안 된다. 특히 두 general-utility 논문을 ‘정지점만 보장’한다고 축소하지 않았다. 원문에서 관련 정의·정리·가정을 읽었으며 논문 전체의 모든 증명을 재검증했다는 뜻은 아니다.

## 3. 구체 환원 1: 알려진 모델은 conic 문제

P를 고정하면 D=diag(sqrt(q)), v=sqrt(q)·normalized-proxy, z=D^{-1}(mu−q)이고

\[
 F_r(P,\mu)=r v^\top z-\sqrt{1-r^2}\|(I-vv^\top)z\|.
\]

따라서 r 하나에 대한 η-safety와 regret epigraph는 각각

\[
 \sqrt{1-r^2}\|(I-vv^\top)z\|\le r v^\top z+\eta,
\]
\[
 \sqrt{1-r^2}\|(I-vv^\top)z\|\le t-V_r(P)+r v^\top z
\]

라는 SOC 제약이다. 여기에 flow equality와 mu≥0을 붙인다. 전체 r 구간은 일단 semi-infinite conic 표현이며, **정확한 endpoint 최적화 환원은 추가 명제**다. Pareto 해에서의 endpoint 성질을 임의 후보의 continuum regret 계산에 적용하면 안 된다.

이번 단계에서 완성된 [reduction_theorem.md](reduction_theorem.md) §1을 추가 독립 검토했다. endpoint 목적의 optimizer가 Pareto efficient임을 보인 뒤 comparator 차이의 네 부호 경우를 나눠, 두 benchmark SOCP와 마지막 SOCP의 **전역 최적화 수준 정확성**을 증명한다. 이 환원 조건은 현재 증명으로 충족됐다. arbitrary deployed candidate의 endpoint 평가가 정확해지는 것은 아니다. 고정 모델의 계산 가능성이 미해결이라는 주장은 이제 사용하지 않는다.

q의 양의 하한과 proxy variance 하한이 있으면 q(P), whitening, normalization은 해당 모델 영역에서 매끄럽다. 모델 변화가 목적함수 계수와 제약 계수를 동시에 바꾸는 것은 parametric optimization의 범위 밖이 아니다. 또한 선택한 stationary policy를 true P에 배치한 occupancy의 변화는 discounted resolvent로 통제할 수 있다. 이 사실들은 각각 새로운 원리가 아니다.

직접 SOCP sensitivity corollary로 끝내려면, endpoint 환원 외에 multiplier/최적해 비퇴화, strong second-order condition, η에 따라 변하는 안정성 상수 및 V_r(P)의 비매끄러운 최적해 교체를 처리해야 한다. 현재 일반 upper는 그 비퇴화 가정을 요구하지 않는다. 그러므로 local KKT 정리만 인용하여 현재 upper 전체가 증명됐다고 할 수 없다. 반대로 실제 모든 관심 사례가 규칙적인 단일 active set으로 제한된다면, 문제별 미분 계산 이상의 차이가 훨씬 작아진다.

## 4. 구체 환원 2: 하한 지수는 비-RL 예제에서도 재현된다

아래는 검토자가 직접 만든 환원 예제이며, 위 논문의 정리라고 인용하지 않는다.

\[
 \max_{x\ge0}x\quad\text{s.t.}\quad x^2+\theta\le\eta,
 \qquad \theta\in[0,\eta/2].
\]

한 관측은 Bernoulli(1/2+theta), 0<η≤1/4라고 하자. 같은 η-safe 최적값은 x*(theta)=sqrt(η−theta)다. theta_1=0, theta_2=4εsqrt(η), ε≤sqrt(η)/8이면 두 성공 구간 [x*−ε,x*]는 분리된다. 최적값 차이가 적어도 2ε이기 때문이다. 한 표본 KL은 O((theta_2−theta_1)²)=O(ηε²)다. 표준 change-of-measure로 모든 균일 δ-correct 식별법은 Ω(log(1/δ)/(ηε²)) 표본을 요구한다.

상계도 confidence upper endpoint theta_U를 사용한 x=sqrt(max(0,η−theta_U))로 얻는다. 신뢰구간 폭 r이면 안전은 보존되고, r≤η/8에서 성능 손실은 O(r/sqrt(η))이다. r≲min(η,εsqrt(η))면 충분하다. 따라서 작은 ε 영역의 같은 지수는 일반 곡선 경계의 추정 문제에 이미 내재한다.

이 예제는 현재 MDP 하한을 무효화하지 않는다. 실제 flow·stationary policy·robust comparator로 이를 구현하고 모든 출력 정책의 성공집합을 분리한 증명은 별도 성과다. 다만 **η^-1 ε^-2라는 지수와 1/sqrt(η) 증폭 자체의 새로운 발견**을 주장할 근거는 아니다.

## 5. 구체 환원 3: 동일 η 비교값의 보존도 일반 repair lemma다

현재 upper를 다음 모듈로 분리할 수 있다. 각 모델의 occupancy 집합은 convex이고, 안전 functional은 concave, regret은 convex라고 하자. 실제 배치의 양방향 안전 전달 오차를 d, 모든 정책의 regret 전달 오차를 2δ_F라 하자. Q에는 b-safe anchor가 있고 η+d-safe 최적값과의 anchor 손실이 M(η+d) 이하라고 하자.

true η-optimum을 Q에서 평가하면 η+d-safe다. Q occupancy 안에서 anchor와

\[
 \lambda=\frac{2d}{\eta+d-b}
\]

만큼 섞으면 β=η−d-safe가 된다. d≤η−b이면 λ∈[0,1]. feasible한 전역 ξ-suboptimal β-safe 해를 배치하면 같은 η-safe 목표에 대해

\[
 \mathrm{excess}\le4\delta_F+\xi+
 \frac{2d}{\eta+d-b}M(\eta+d).
\]

이는 convexity와 양방향 전달만으로 나온다. 현재 theorem의 대입은

\[
 d=O(\sqrt{\eta+b}\,e_g+e_g^2+e_n),\qquad
 M(t)=O(\sqrt{t+b}+b),\qquad b\le\rho\eta<\eta.
\]

이때 excess의 e_n/sqrt(η) 항이 나온다. reference anchor를 사용해 M=O(1), d=O(e_g)로 두면 이전 일반 역-margin 상계도 그대로 복구된다. 이 abstract repair 자체를 새 알고리즘이라고 주장할 이유는 없다. 현재 문제에서 **어떤 모델 클래스가 위 d와 M을 만족하는가**, **그 상수가 η에 균일한가**가 실질적인 검증 대상이다.

## 6. 남는 주장과 중단 기준

현재 가장 방어 가능한 표현은 다음과 같다.

> Correlated-proxy 안전 정책학습에서 임계 scalar의 추정오차와 나머지 모델오차가 안전·성능에 다르게 전달되는 조건을 명시하고, 동일 η-safe full robust-value comparator를 보존하는 모델 클래스별 학습비용을 분석한다.

여기에 ‘최초’, ‘일반 safe RL의 새로운 지수’, ‘새 robust optimization 알고리즘’, ‘현재 실험으로 최적 sample complexity 확인’을 붙일 근거는 없다. e_g는 ambient error이며 독립적인 tangent 좌표가 아니다. e_n을 별도 관측한 것도 아니므로 같은 데이터의 joint confidence 또는 공개 구조로 제어해야 한다.

다음 판단을 위해 추가해야 할 것은 새 toy 성공 횟수가 아니다.

1. **정확한 차이 명제:** 비퇴화/unique optimizer를 쓰지 않는 class-uniform d,M과 기존 conic/sharpness 정리의 가정 차이를 하나의 정리 표로 고정한다. 그 둘을 기존 일반 정리와 공개 모델 상수의 짧은 대입으로 모두 얻을 수 있으면 이론의 범위는 ‘기존 결과의 문제별 특수화’로 낮춘다.
2. **비용까지 이어지는 조건:** class-valid 모델 추정, q 변화, e_n confidence, 전역 nominal solve를 실제로 제공하거나 계산 oracle 가정으로 분리한다. 단순 confidence set+global solve의 재명명은 알고리즘 기여가 아니다.
3. **공정한 주장:** 비교 대상은 같은 η-safe 전체 optimum이다. 현재 narrow lower의 극소 η·ε 범위와 practical experiment 범위를 합치지 않는다. 새로운 다차원 실험은 구현 범위를 확인할 수 있지만 신규성을 결정하지 않는다.

**최종 범위 판정:** 현재 자료를 보존하고 위 정리 차이를 계속 검증할 이유는 있다. ‘기존 관련 연구가 있으므로 전체가 해결됨’이라는 폐기는 근거가 부족하다. 동시에 ‘직접 동일 정리를 못 찾았으므로 새 논문 주제가 확정됨’이라는 승격도 근거가 부족하다. 강한 주장 후보는 여러 알려진 도구의 조합 자체가 아니라, 명시한 비정규 모델 클래스에서의 균일한 geometry-to-statistics characterization이다.
