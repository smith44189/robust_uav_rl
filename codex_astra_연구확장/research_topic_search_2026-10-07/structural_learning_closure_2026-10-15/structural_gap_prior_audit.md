# 구조를 아는 경우와 모르는 경우의 학습비용: 선행 정리 환원 감사

검토일·문헌 기준일: 2026-10-15. 검토자: /root/literature. 새로운 관측·학습·실험 없이 원전의 관련 정의와 정리를 읽었다. 기존 동결 파일은 수정하지 않았다.

**판정: 현재의 “공표된 정확한 임계 클래스에서는 \(\eta^{-1}\), 넓은 클래스에 정직해야 하면 실제 \(P_0\)에서도 \(\eta^{-2}\)” 차이만으로 NeurIPS/ICML/ICLR 주력 기여를 채택하는 것은 권고하지 않는다.** 넓은 모델 클래스에 대해 정답을 보장하는 학습자는 실제 모델이 작은 구조 클래스에 속하더라도 넓은 클래스의 대안을 배제해야 한다는 원리가 직접 선행에 있다. 현재 결과는 그 원리를 비선형 correlated-proxy 안전 정책 문제에 정량적으로 실현한 것이다. 원리의 중복과 해당 MDP 정리 전체의 선행 존재는 다른 주장이다. 후자는 이 감사에서 확인하지 못했으며, 확인하지 못했다는 이유로 신규성으로 인정하지도 않는다.

## 1. 추가 확인한 원전 네 편

### A. Réda, Tirinzoni, Degenne — NeurIPS 2021

**Dealing With Misspecification In Fixed-Confidence Linear Top-m Identification.** arXiv 최초 공개 2021-11-02. 공식 논문의 §2, 식 (2), Theorem 1, Lemma 2, §3.1을 읽었다. 유한 arm, 알려진 feature, bounded misspecification을 가진 선형 평균 모델과 fixed-confidence 정답 보장이 설정이다. 핵심 식은
\[
 E_\mu\tau\ge
 [\sup_w\inf_{\lambda\in\mathrm{Alt}_{\mathcal M}(\mu)}
 \sum_a w_a\,\mathrm{KL}(\mu_a,\lambda_a)]^{-1}
 \log(1/(2.4\delta)).
\]
§3.1은 \(\mathcal M_1\subset\mathcal M\)에서 실제 misspecification이 작아도 \(\mathcal M\) 전체에 대한 \(\delta\)-정답 보장이 요구되면 \(\mathcal M\)의 하한을 피할 수 없다고 명시한다. **이번 structural-information gap의 가장 직접적인 선행 원리다.** 모든 instance adaptation이 불가능하다는 뜻은 아니다. 실제 instance에 따라 위 복잡도가 달라질 수 있지만, 공표되지 않은 작은 클래스의 하한으로 대체할 수 없다는 뜻이다. [공식 원문](https://papers.nips.cc/paper_files/paper/2021/file/d5fcc35c94879a4afad61cacca56192c-Paper.pdf), [날짜·저자](https://arxiv.org/abs/2111.01479).

### B. Lindner, Tschiatschek, Hofmann, Krause — ICML 2022

**Interactively Learning Preference Constraints in Linear Bandits.** PMLR 162:13505–13527, 학회 2022-07-17–23. Definition 1, Theorem 1, Definition 2, Proposition 1, 부록의 policy-feature 적용을 읽었다. 알려진 유한 feature와 reward, 미지의 선형 constraint, Gaussian 하한/sub-Gaussian 학습 관측이다. 질의 도중 위험한 arm을 평가할 수 있고 최종 출력에 안전을 요구한다. 복잡도는
\[
 H_{\rm CLB}=\min_\lambda\max_{x:\theta^\top x\ge\theta^\top x^*}
 \frac{\|x\|^2_{A_\lambda^{-1}}}{(\varphi^\top x)^2}
\]
형태이며, 좋은 정책이 실제로 안전한지 확인하는 비용을 포함한다. 부록은 미리 계산한 정책들의 expected feature counts를 arm으로 옮긴다. **안전한 최적 정책 선택과 occupancy-feature embedding 자체는 이미 있다.** 우리 문제의 feature/constraint는 미지 \(P\)에 비선형으로 의존하므로 이 알고리즘을 그대로 적용한 것은 아니다. [공식 원문](https://proceedings.mlr.press/v162/lindner22a/lindner22a.pdf), [서지](https://proceedings.mlr.press/v162/lindner22a.html).

### C. Wang, Wagenmaker, Jamieson — AISTATS 2022

**Best Arm Identification with Safety Constraints.** PMLR 151:9114–9146, 학회 2022-03-28–30. §3 정의와 Theorem 1을 읽었다. Coordinate별 dose \(a\)의 reward/safety가 \(a\theta_i,a\mu_i\), 양의 계수, 알려진 초기 안전 dose이며 학습 중 질의도 안전해야 한다. Gaussian 단위 분산, 상한 dose가 무한인 경우 oracle가 허용한 안전 질의만 사용하는 더 강한 learner에도
\[
 E\tau\ge\tfrac23\log(1/(2.4\delta))
 \sum_{i\ne i^*}
 \frac{1+\theta_{i^*}^2/\mu_{i^*}^2+\theta_i^2/\mu_i^2}{\Delta_i^2}
\]
이다. \(\Delta_i\)는 최대 안전 reward 차이다. 안전 경계를 학습하는 비용이 이미 분리된다. **우리 generative model은 질의의 안전을 요구하지 않으므로 이 하한을 수치적으로 대입할 수 없다.** [공식 원문](https://proceedings.mlr.press/v151/wang22h/wang22h.pdf), [서지](https://proceedings.mlr.press/v151/wang22h.html).

### D. Cai, Low — Annals of Statistics 2004

**An adaptation theory for nonparametric confidence intervals.** 32(5):1805–1840, DOI 10.1214/009053604000000049. 저자 arXiv 공개는 2005-03-29이며 출판연도와 구분한다. Gaussian 모델의 linear functional에 대해 식 (5), Theorem 1, §2.2를 읽었다. 넓은 \(F\)에서 honest coverage를 유지하며 작은 \(F_1\subset F\)에서 길이를 평가하면
\[
 L_\alpha^*(F_1,F)\ge(1/2-\alpha)
 \omega_+(z_\alpha/\sqrt n,F_1,F)
\]
이다. 필요한 것은 작은 클래스 내부 modulus가 아니라 클래스 사이 modulus이다. **“좋은 실제 모형”만으로 더 강한 honest 적응률을 얻지 못한다는 오래된 통계적 선행이다.** 고정 표본 Gaussian 신뢰구간 정리이므로 sequential Bernoulli MDP 하한의 직접 대입은 아니다. [원문](https://arxiv.org/pdf/math/0503662), [출판정보·업로드 날짜](https://arxiv.org/abs/math/0503662).

## 2. 기존 BESIDE와 직접 비교

Camilleri 등, **Active Learning with Safety Constraints**, NeurIPS 2022의 supplemental Theorem 3, Lemma 4와 증명을 다시 읽었다. 유한한 알려진 선형 measurement/decision feature, 미지 reward·constraint, 독립 Gaussian 관측을 전제로 한다. 대안은 최적 arm을 unsafe하게 만들거나 더 좋은 safe arm을 만드는 모델이다. 하한에는 최적 arm의 safety gap을 검증하는 항도 있다. 저자들은 이것을 verification lower bound라고 부르며 모든 instance에서 알고리즘과 정확히 일치한다고 주장하지 않는다. [원문 부록](https://proceedings.neurips.cc/paper_files/paper/2022/file/d6929af3791b2cec21c136b573aa87f2-Supplemental-Conference.pdf).

따라서 “좋은 출력의 안전성을 가까운 대안에 대해 검증해야 하는 비용”은 직접 겹친다. 그러나 BESIDE의 선형 제약식에 \(F(P,\pi)\)를 적어 넣는 것만으로 정리의 가정이 충족되지는 않는다. 전이 관측의 통계모형, 연속 정책 출력, 변화하는 \(q(P)\), 동일 \(\eta\)-최적 비교자를 별도로 처리해야 한다. 이번 결과의 정확한 지위는 **BESIDE 전체의 단순한 매개변수 대입이 아니라, 같은 검정 원리를 별도의 비선형 출력 분리 계산에 적용한 것**이다.

## 3. 현재 \(P_0\) 하한이 정확히 어디에서 귀결되는가

동결된 `fixed_neighborhood_corollary.md`의 정답집합 계산을 그대로 사용한다. \(0<\eta\le\eta_r\), \(0<\varepsilon\le.02\), \(0<\delta<1/2\), a.s. finite stopping, 모든 stationary stochastic 출력 정책을 대상으로 한다.

1. \(P_0\)에서 동일 \(\eta\)-safe full-regret 기준의 성공이면 \(\alpha_0(\widehat\pi)\ge11/15\).
2. \(\phi_1=\arcsin(\eta/.4)<3\eta\)인 대안에서 \(\eta\)-safe이면, 실제 같은 정책의 occupancy 이동까지 포함하여 \(\alpha_0(\widehat\pi)<.58\).
3. 따라서 \(E=\{\alpha_0(\widehat\pi)>2/3\}\)에 대해 \(P_0(E)\ge1-\delta\), \(P_{\phi_1}(E)\le\delta\).
4. Generative state-action row를 arm으로 놓으면 순차 관측은 조건부 독립 Bernoulli이고, 각 row의 KL은 \(100\eta^2\) 이하이다.

이제 기존 change-of-measure lemma에 **직접** 대입하면
\[
 \sum_{s,a}E_{P_0}N_{sa}\,
 \mathrm{KL}(P_0^{sa},P_{\phi_1}^{sa})
 \ge\operatorname{kl}(1-\delta,\delta),
 \qquad
 E_{P_0}N\ge\frac{\operatorname{kl}(1-\delta,\delta)}{100\eta^2}.
\]
이 단계에는 새로운 bandit/MDP 정보이론 정리가 필요하지 않다. 출처는 Kaufmann, Cappé, Garivier, **On the Complexity of Best-Arm Identification in Multi-Armed Bandit Models**, JMLR 17(1), 2016, Lemma 1이다. Mutual absolute continuity와 a.s. finite stopping 조건도 현재 Bernoulli 가족이 만족한다. [공식 원문](https://jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf).

별도로 증명해야 했던 부분은 1–2의 **모든 stationary 출력에 대한 실제 배치 정답집합 분리**와 해당 MDP 가족의 존재다. 그 계산을 무시해서 “이미 완전히 같은 논문”이라고 말하는 것은 부정확하다. 반대로 3–4 이후의 \(\eta^{-2}\)와 구조 미지 적응 불가를 새로운 일반 원리라고 부르는 것도 부정확하다.

이 하한은 \(P_0\)에서 \(\varepsilon^{-2}\)를 보인 것이 아니며, 모든 critical instance나 임의의 낮은 차원 실험 클래스에 적용되는 것도 아니다. 대안이 공표된 클래스에 실제로 포함되어야 한다. Known exact-critical class는 해당 대안을 제외하므로 빠른 상계와 모순되지 않는다.

## 4. Conic 구조와 class-uniform 상계의 기여 경계

동결된 `reduction_theorem.md`는 고정 모형의 full optimizer/Pareto 해를 세 SOCP로 정확히 환원한다. 임의의 배치 정책에서 endpoint 두 개만 평가해도 된다는 뜻은 아니다. 새 `abstract_modulus_reduction.md`는 해의 미분가능성이나 KKT strong regularity 없이도 Taylor bound, quadratic near-safe error bound, occupancy anchor 혼합으로 동일-\(\eta\) 상계가 나오는 경로를 명시한다.

이 환원은 다음 두 판단을 동시에 요구한다.

- **기존 도구:** root-\(n\) 모델 신뢰집합, quadratic error bound로부터의 \(\sqrt\eta e+e^2\), convex anchor로 제약을 조이는 비교, KL 하한, class-dependent alternative set.
- **이 문제에서 실제 계산한 것:** correlated proxy의 norm cone, 모든 좋은 full-regret 해의 positive-axis floor, moving \(q\)/정규화/실제 policy occupancy의 균일 이동, ray-facet anchor gap, all-policy 하계 분리.

둘째 묶음이 정확한 수학적 산출물이라는 점은 인정한다. 하지만 현재는 첫째 묶음을 우회하는 새 일반 정리도, 공표된 구조 없이 빠른 비용을 회복하는 새 알고리즘도 확보되지 않았다. “KKT 강한 정칙성을 가정하지 않았다”만으로 독립 신규성을 주장하기 어렵다. 원래 proxy 논문의 Theorem 3/4가 이미 통계적 occupancy 추정과 policy-gradient 보장을 제공한다는 기존 감사를 그대로 유지한다. 원논문에 학습 보장이 없었다고 비교해서는 안 된다. [원논문](https://arxiv.org/html/2604.12086v1).

## 5. 추가 pointwise 정리의 완결 상태와 기여 평가

추가 [구조 정보 정리](structural_information_gap.md)는 공표된 \(|\theta|\le.08,\ 0\le\phi\le.01\) 가족의 같은 \(P_0\)에서
\(\widetilde\Theta(\eta^{-2}+\eta^{-1}\varepsilon^{-2})\)를 닫는다. \(\phi=0\)을 사전에 알려준 작은 클래스에는 \(O((1+\eta^{-1}+\varepsilon^{-2})\log(1/\delta))\)의 명시적 충분 표본 상계가 있다. 최종 원문을 독립 검토했고 material blocker는 없었다. 검토 hash와 항목은 [별도 리뷰](peer_review_structural_information.json)에 기록했다.

Wide-class matching 범위는 \(0<\eta\le10^{-6},\ 0<\varepsilon\le.02,\ 0<\delta\le1/4\)인 특정 \(P_0\)다. 두 번째 하계의 직접 정답집합 분리는 \(\varepsilon\le(3/40000)\sqrt\eta\)에서 성립하며, 그 밖에서는 큰 고정 상수를 감수하고 기존 \(\eta^{-2}\) 항으로 흡수한다. Known-class 쪽의 joint matching 하계를 주장하는 것은 아니다. 모든 출력 stationary policy에 대한 하계와 동일 \(\eta\)-safe full optimum이 유지된다.

명시적 contrast 추정기, 관측 가능한 종료 조건, current-stage 신뢰 사건을 이용한 예상 표본 비용, finite-precision 여유를 둔 전역 격자 solver까지 정리했다. 이로써 존재가 불명확한 projection/optimization oracle에 의존하던 학습기 조건을 이 가족에서 해소했다. 다만 격자 계산량과 충분 표본 상수는 매우 크다. 175,503개의 결정론적 검산은 원문의 보조 근거이며, 새 전이 관측이나 실제 stopping-time 실험이 아니다. 이 리뷰에서 checker를 재실행한 것으로 기록하지 않았다.

특정 비선형 문제에서 all-policy 하계와 명시적 learner의 예상 표본 상계를 맞춘 것은 단순 관찰보다 강한 결과다. 반면 time-uniform confidence, doubling, 좋은 사건에서의 종료, KL 대안 간격으로 각 항을 얻는 도구는 기존이다. Gaussian 선형 BESIDE의 정리와 문자 그대로 동일하지는 않지만, “더 어려운 모델까지 정답이어야 하면 구조 비용이 추가된다”는 핵심 메시지는 위 선행과 같다.

출판 독창성을 다시 인정하려면 **그 특정 sharp characterization이 기존 constrained identification 관점으로부터 예상하기 어려운, 충분히 일반적이고 유용한 내용을 제공하는지**가 입증되어야 한다. 공표된 두 매개변수 가족에서 지수를 하나 더 맞췄다는 사실이나 toy certificate 성공 수 증가만으로 이 기준을 통과시키지 않는다. 이는 심사 판단이며 수학적 불가능성 정리가 아니다.

## 6. 이번 gate의 최종 권고

**독립적인 “structural-information gap” 주력 논문으로는 현재 no-go다.** 직접 선행은 Réda §3.1, 직접 하계 도구는 Kaufmann Lemma 1, 안전 출력 식별의 가장 가까운 비교는 BESIDE/ACOL이다. 기존 실험을 더 확대하기 전에 이 결과를 **문제 특화된 기하·통계 특징화 및 한계 정리**로 정확히 정리하는 것이 적절하다.

“모든 결과가 기존 논문에 그대로 적혀 있다”, “신규성이 수학적으로 불가능하다”, “관련 이론 연구 전체를 중단해야 한다”는 결론은 아니다. 현재 검토된 자료만으로 목표 학회의 3개월 주력 투자를 정당화하는 독립 기여가 충분히 확인되지 않았다는 결론이다. 더 많은 사례나 같은 rate의 재표현을 자동 재개 사유로 삼지 않는다.

접근 한계: OpenReview 일부 PDF는 challenge로 열리지 않아 우회하지 않았고, 동일 논문의 공식 proceedings PDF를 읽었다. 원전 관련 부분을 확인했으며 전체 문헌의 부재 증명이나 출판 우선권 확정은 수행하지 않았다.

