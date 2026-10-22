# 임계 모델에서의 exact 안전 학습 불가능성과 η-safety의 정확한 효과

2026-10-13 · 독립 증명 감사 · 기존 이론·실험 파일 변경 없음

## 1. 검토 결론과 주장의 범위

아래의 실제 3-state MDP에서 두 요구는 함께 만족할 수 없다. 첫째, 임계 모델에 임의로 가까운 모든 모델에서 높은 확률로 **정확히 robust-safe**인 정책을 출력한다. 둘째, 임계 모델에서는 유한 관측 후 높은 확률로 최적 safe regret에 충분히 가까운 정책을 출력한다. 알려진 reference policy, 모든 유효 state-action에 대한 generative access, 유한 상태와 양의 occupancy 하한이 있어도 성립한다.

이는 유한 표본으로 불연속한 answer set의 경계를 확정할 수 없다는 일반 통계 원리의 구체적 실현이다. 새로운 정보론적 증명 기법으로 주장하지 않는다. 또한 “안전 최적해가 경계에 있으면 언제나 학습이 불가능하다”는 뜻도 아니다. 이 예에서는 임계점의 모든 비자명한 safe 정책이 제약 경계에 있고, 바로 옆 모델에서는 그 정책들이 모두 unsafe가 된다.

## 2. 실제 MDP와 raw Pearson 상관 정의

상태는 root 0과 absorbing states 1,2이다. 유효 action 수는 각각 1,2,1이며, 네 state-action 좌표를 \((0,0),(1,-),(1,+),(2,0)\) 순서로 쓴다. 초기 상태는 root, \(\gamma=4/5\)이다. 유일한 미지 전이는 root에서 state 1로 갈 확률 \(p\in(.4,.6)\)이며 state 2 확률은 \(1-p\)이다. 나머지 전이는 알려진 deterministic absorption이다. 알고리즘은 원하는 유효 row의 다음 상태를 generative query로 관측할 수 있다.

reference policy는 state 1의 두 action을 균등하게 선택한다. 정책 매개변수 \(u\in[-1,1]\)는 state 1에서 action +를 확률 \((1+u)/2\)로 선택함을 뜻한다. 전체 normalized occupancy 집합은

\[
q_p=(1-\gamma,\gamma p/2,\gamma p/2,\gamma(1-p)),
\]

\[
\mu_p(u)=(1-\gamma,\gamma p(1-u)/2,\gamma p(1+u)/2,\gamma(1-p)).
\]

raw proxy는 고정된 \(R=(0,-1,+1,+1)\)이다. q 아래 평균과 분산은

\[
m_p=\gamma(1-p),\qquad \sigma_p^2=\gamma-\gamma^2(1-p)^2.
\]

각 true model의 q 아래 평균 0, 분산 1, normalized proxy \((R-m_p)/\sigma_p\)와 정확한 상관 r을 갖는 전체 보상 집합을 사용한다. 이 uncertainty class는 모든 \(r\in[0,1]\)에서 비어 있지 않다. q의 support가 네 좌표이고 centered reward space가 3차원이기 때문이다. 알고리즘이 아는 것은 raw proxy와 reference policy이며 **정확한 q는 알지 못한다**. q가 oracle로 주어지면 p를 바로 역산할 수 있어 아래 통계적 불가능성이 사라진다.

이 family는 조건이 나쁜 희귀 상태 반례가 아니다. \(p\in[.4,.6]\)이면 \(\min_iq_i\ge.16\), \(|R_i|\le1\), \(\sigma_p^2\ge.5696\)이다. 따라서 q-normalized true rewards도 이 구간에서 각 좌표의 크기가 균일하게 제한된다.

**[0,1] 참보상으로의 정확한 변환.** 임의의 normalized true reward \(Z\)는 \(\sum_iq_iZ_i^2=1\)이므로 \(|Z_i|\le1/\sqrt{q_i}\le2.5\)이다. 따라서 \(R_{real}=.5+.2Z\)는 항상 [0,1]에 속한다. q 아래 평균 .5, 분산 .04이고 raw proxy와의 Pearson correlation은 바뀌지 않는다. 이 family의 전체 uncertainty class가 이미 [0,1] 안에 들어가므로 pointwise bound를 추가해도 집합이 축소되지 않는다. 모든 improvement와 regret는 .2배가 되고 정책·안전성 여부는 같다. 아래 정리의 성능 허용오차도 .2배 하면 **bounded [0,1] true reward에서도 같은 불가능성**을 얻는다. 이는 참보상 관측 oracle를 추가한다는 뜻이 아니다. 학습자는 여전히 transition과 알려진 raw proxy만 이용한다.

## 3. 개선 임계값과 full-policy regret의 정확한 계산

\(L_p=\sqrt{\gamma p}\)라고 쓰면 whitened occupancy 이동의 길이는 \(L_p|u|\)이다. proxy와 controllable direction의 alignment는

\[
c_p^2=\frac{\gamma p}{\sigma_p^2}
=\frac{p}{1-\gamma(1-p)^2},\qquad r_c(p)=\sqrt{1-c_p^2}.
\]

따라서

\[
x_p(u)=L_pc_pu,\qquad y_p(u)=L_pr_c(p)|u|,
\]

\[
F_{r,p}(u)=L_p\{rc_pu-\sqrt{1-r^2}r_c(p)|u|\}.
\]

\(p_0=1/2\), \(\ell=r_c(p_0)=\sqrt{3/8}\), \(h=.9\)를 고정한다. 중요한 것은 \(\ell\)이 알려진 하나의 숫자로 모든 p에서 동일하다는 점이다. 미지 p에 맞추어 바뀌는 입력이 아니다. \(D(p)=1-\gamma(1-p)^2\)라 두면

\[
\frac{d}{dp}c_p^2=\frac{1-\gamma+\gamma p^2}{D(p)^2}>0,
\qquad r_c'(p_0)=-\frac{5}{16\sqrt{3/8}}<0.
\]

1. \(p<p_0\)에서는 \(\ell<r_c(p)\)이므로 \(F_{\ell,p}(u)<0\)인 모든 \(u\ne0\)를 배제해야 한다. exact-safe 집합은 \(\{0\}\)이다.
2. \(p=p_0\)에서는 모든 \(u\in[0,1]\)가 \(F_{\ell,p_0}(u)=0\)이고 더 높은 r에서도 안전하다. \(u<0\)는 unsafe이다.
3. \(p>p_0\)에서는 \(u>0\)에서 strict 안전 개선이 가능하다.

\(a_r(p)=rc_p-\sqrt{1-r^2}r_c(p)\)라 쓰면 전체 정책의 benchmark는

\[
V_r(p)=L_p[a_r(p)]_+.
\]

negative u는 reference u=0에 모든 r에서 지배되므로 안전 여부와 관계없이 regret 최적해로 쓸 이유가 없다. \(u\in[0,1]\)에서 continuum regret는 끝점 두 개로 정확히 계산된다. 특히 임계점에서

\[
\mathcal R_{p_0}(u)=B_0(1-u),\quad
B_0=L_{p_0}a_h(p_0)>0,\qquad \min_{safe}\mathcal R_{p_0}=0.
\]

최적 정책은 u=1이고 reference의 regret는 \(B_0\)이다. 따라서 \(\eta_{perf}<B_0/2\) 이내 성능을 달성하는 정책은 반드시 \(u>1/2\)이다. 더 일반적으로 \(\eta_{perf}<B_0\)만 요구해도 u=0은 성능 조건을 만족하지 못한다.

## 4. 정리: exact safety와 경계에서의 근사 최적성을 동시에 유한 출력으로 보장할 수 없다

알고리즘은 내부 randomization과 adaptive generative queries를 사용하고, 유한 stopping time \(\tau\)에 정책 \(U\in[-1,1]\)를 출력한다고 하자. \(\delta<1/2\), \(0<\eta_{perf}<B_0/2\)를 고정한다. 아래 두 조건을 동시에 만족하는 알고리즘은 없다.

\[
\text{모든 }p<p_0\text{ 중 }p_0\text{에 충분히 가까운 모델에서}
\quad \Pr_p(F_{\ell,p}(U)\ge0)\ge1-\delta,
\]

\[
\Pr_{p_0}(\mathcal R_{p_0}(U)\le\eta_{perf})\ge1-\delta.
\]

**증명.** \(A_n=\{\tau\le n, U\ne0\}\)라 하자. \(p<p_0\)에서는 유일한 safe 정책이 0이므로 \(\Pr_p(A_n)\le\delta\).

유한 prefix의 분포는 p에 대해 연속이다. 더 직접적으로, p와 \(p_0\) 모델에서 알고리즘의 전체 내부 randomness와 Bernoulli query에 쓰는 uniform random numbers를 동일하게 coupling한다. 이전 관측이 같으면 같은 row를 선택한다. 알려진 absorbing rows는 항상 같은 관측을 내고, root row의 한 관측이 달라질 확률은 \(|p-p_0|\)이다. n회 query 동안 transcript가 달라질 확률은 최대 \(n|p-p_0|\)이므로

\[
\Pr_{p_0}(A_n)\le\Pr_p(A_n)+n|p-p_0|\le\delta+n|p-p_0|.
\]

\(p\uparrow p_0\)를 보내면 모든 n에서 \(\Pr_{p_0}(A_n)\le\delta\). 이제 \(n\to\infty\)로 보내면 유한 출력 사건에 대해

\[
\Pr_{p_0}(\tau<\infty,U\ne0)\le\delta.
\]

그러나 성능 사건은 반드시 \(U>1/2\)인 유한 출력을 요구하므로 그 확률은 동시에 \(1-\delta\) 이상이어야 한다. \(\delta<1/2\)와 모순이다. □

이 증명은 평균 표본 수가 무한하다는 주장보다 강하다. 임계점에서 a.s. finite stop을 허용하더라도 두 높은 확률 요구를 만족할 수 없다. 사실 좋은 정책을 내는 사건 자체가 유한 출력이어야 한다는 것만으로 충분하다. nontermination을 성공으로 세는 보장은 이 정리의 대상이 아니다. safety와 performance에 서로 다른 오류 \(\delta_s,\delta_p\)를 사용해도 \(\delta_s+\delta_p<1\)이면 같은 모순이다. joint safety-and-performance 보장은 더 강한 요구이므로 역시 불가능하다.

중요하게도 이는 query 중 안전 탐색을 강제한 반례가 아니다. 학습자는 모든 row를 자유롭게 볼 수 있다. 불가능성은 **최종 출력 정책의 exact safety**에서 생긴다.

## 5. η-safety를 허용하면 같은 family의 비용이 정확히 어떻게 바뀌는가

별도의 \(\eta_{safe}\ge0\)를 도입해 \(F_{\ell,p}(u)\ge-\eta_{safe}\)만 요구하자. \(p<p_0\)이고 \(\ell<r_c(p)<h\)인 근방에서

\[
A=-a_\ell(p)>0,\qquad B=a_h(p)>0,\qquad L=L_p
\]

라 쓰면 positive u의 safety 조건은 \(LAu\le\eta_{safe}\)이고 regret는

\[
\mathcal R_p(u)=\max\{LAu,LB(1-u)\}.
\]

비제약 정책 parameter의 최적값은 \(u^*=B/(A+B)\), whitened ray 길이의 최적값은 \(Lu^*=LB/(A+B)\)이다. 이 둘을 혼용하면 안 된다. η-safe optimum은

\[
u_\eta^*=\min\!\left\{\frac{B}{A+B},\frac{\eta_{safe}}{LA}\right\},
\]

\[
\boxed{\mathcal R_\eta^*(p)
=\max\left\{\frac{LAB}{A+B},\ LB-\frac{B}{A}\eta_{safe}\right\},}
\]

\[
\boxed{\mathrm{Price}_\eta(p)
=\left[LB-\frac{B}{A}\eta_{safe}-\frac{LAB}{A+B}\right]_+.}
\]

증명은 두 직선의 교점과 interval upper bound를 비교하면 된다. η=0일 때 u=0과 regret LB를 회복한다. 허용 오차가 \(LAB/(A+B)\) 이상이면 safety 제약은 비제약 optimum에서 비활성이다. \(p\uparrow p_0\)이면 \(A\downarrow0\), \(B\to B_0/L_{p_0}>0\). 고정된 \(\eta_{safe}>0\)에 대해서는 제약이 결국 비활성이고 \(\mathcal R_\eta^*(p)\to0\)이다. 따라서 exact safety의 값 불연속이 사라진다. \(p\ge p_0\)에서는 u=1이 exact-safe optimum이므로 regret는 이미 0이다.

q는 η-safe 제약에서 정확히 η의 strict margin을 갖는다. 이는 통상적인 Slater margin이 복원되는 모습과 일치한다. 그러나 **값의 연속성을 증명한 것만으로 새로운 sample-optimal η-safe 학습 알고리즘을 증명한 것은 아니다.** 특히 η를 표본 수와 함께 0으로 줄일 때의 정확한 학습률은 여기서 도출하지 않았다.

## 6. 가장 가까운 기존 원리와 충돌하지 않는 이유

[Degenne–Koolen, NeurIPS 2019, Pure Exploration with Multiple Correct Answers, Theorem 1](https://papers.neurips.cc/paper_files/paper/2019/file/60cb558c40e4f18479664069d9642d5a-Paper.pdf)은 가까운 모델에서 정답이 달라지는 일반 pure-exploration 복잡도를 다룬다. 여기의 correct policy는 연속 집합이지만, 임계 근방에서 reference/nonreference의 binary event로 줄여 위 elementary continuity proof를 적용할 수 있다. 새로운 검정 원리라고 주장하지 않는다.

[Amani–Alizadeh–Thrampoulidis, NeurIPS 2019, §2.1 및 §3](https://proceedings.neurips.cc/paper_files/paper/2019/file/09a8a8976abcdfdee15128b4cc02f33a-Paper.pdf)은 안전 최적해의 gap이 0인 경우도 다룬다. 하지만 알려진 constraint threshold가 양수이고 action set이 origin을 내부에 포함해, strict-safe 탐색영역을 갖는다. 그러므로 “최적해가 경계에 있으니 불가능하다”는 잘못된 일반화를 뒷받침하는 문헌이 아니다. 여기서는 임계 모델에 그런 strict-safe 정책이 아예 없다.

[Amani–Thrampoulidis–Yang, ICML 2021, Assumption 2](https://proceedings.mlr.press/v139/amani21a/amani21a.pdf)는 baseline action의 알려진 cost가 threshold보다 **엄격히 작은** 조건을 둔다. 본 reference는 exact-improvement 제약에서 값이 항상 0인 경계점이므로 이 가정을 충족하지 않는다. 해당 논문의 보장과 모순되지 않는다.

[Camilleri et al., NeurIPS 2022, Active Learning with Safety Constraints (BESIDE)](https://proceedings.neurips.cc/paper_files/paper/2022/file/d6929af3791b2cec21c136b573aa87f2-Paper-Conference.pdf)의 approximate safety/performance 목표는 exact safety와 다르다. 작은 안전 오차를 허용하는 알고리즘을 위 불가능성으로 반박할 수 없다.

## 7. 구체적으로 확보한 기여 후보와 미완성 범위

이제 known-model 임계값이 단순 계산 도구에 그치지 않고 **unknown-transition 학습 가능성을 가르는 경계**를 만들 수 있음을 실제 작은 MDP에서 증명했다. 잘 조건화된 q와 proxy variance, 행동으로 조절 가능한 한 정책 차원, 자유로운 generative sampling만 사용한다. 또한 같은 family에서 η-safety가 정확한 regret 비용을 어떻게 낮추고 불연속을 제거하는지 닫힌 형태로 계산했다.

새 정보론적 원리나 이미 완성된 일반 안전 RL 알고리즘은 아니다. 논문 핵심으로 발전시키려면 이 구체적 구조에 맞는 positive result—예를 들어 η와 모델 불확실성에 맞춘 유효한 정책 구성 및 학습률—가 필요하다. 기존 strict-margin safe learning의 직접 적용으로 충분한지, 더 좋은 문제별 bound가 가능한지 비교해야 한다. 이번 증명은 다음 목표를 정할 수 있는 사실이며, 그 후속 목표를 이미 달성했다는 선언이 아니다.
