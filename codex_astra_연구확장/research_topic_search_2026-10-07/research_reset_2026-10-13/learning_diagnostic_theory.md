# 미지 전이에서 안전 개선 가능성의 판정과 정책값 추정의 분리

2026-10-13 · 새 이론 검토 · 기존 `theory_safe_regret.*`는 변경하지 않음

이 노트는 알려진 reference policy와 generative transition access를 가정한다. **reference occupancy 자체는 알려져 있지 않다.** known-model 임계값 정리를 표본 confidence로 연결하고, 모든 정책의 robust value를 일정 절대오차로 추정하는 것보다 임계값 판정이 쉬울 수 있다는 구체적인 두 환경 하한을 증명한다. 아래 결론은 positive safe policy learning의 sample-optimality 정리가 아니다.

## 1. 정확한 접근 가정

상태 수 S, 행동 수 A, discount \(0<\gamma<1\), 초기 분포 \(\rho\), full-support \(\pi_0(a\mid s)>0\)가 알려져 있다. 전이 P는 미지이며 어느 (s,a) row에서도 독립적인 다음 상태를 요청할 수 있다. 이 호출이 표본 비용이다. 알려진 raw proxy \(R\)는 \(|R(s,a)|\le R_{max}\)이다. 기준 occupancy는

\[
d=(1-\gamma)(I-\gamma P_{\pi_0}^{T})^{-1}\rho,
\qquad q(s,a)=d(s)\pi_0(a\mid s)
\]

이다. 추정 stochastic kernel \(\widehat P\)로 같은 방식의 \(\widehat d,\widehat q\)를 만든다. q, proxy 평균·분산, flow matrix를 **같은 표본**에서 계산해도 아래 uniform model event 위의 결정적 부등식은 유지된다. 데이터 분할이나 독립 q 추정은 필요하지 않다.

이 주장은 \(\pi_0\)로 생성한 offline trajectories만 이용하는 경우와 다르다. 모든 row를 일정 횟수 관측하는 비용은 generative access에서만 reference action 확률과 무관하다. 정확한 q를 외부 oracle가 제공하는 상황도 아래 하한과 다르다.

## 2. 명제 L1: 최소 action 확률을 쓰지 않는 임계값 confidence bound

모든 row에서 \(\|\widehat P(\cdot\mid s,a)-P(\cdot\mid s,a)\|_1\le\epsilon_P\)인 사건을 가정한다. 그러면 표준 resolvent identity로

\[
\|\widehat d-d\|_1\le e_d:=\frac{\gamma\epsilon_P}{1-\gamma},
\qquad \|\widehat q-q\|_1=\|\widehat d-d\|_1.
\]

양쪽 state marginal에 공통 하한 \(d_s,\widehat d_s\ge a_d>0\), raw proxy의 두 표준편차에 \(\sigma,\widehat\sigma\ge s_0>0\)가 있다고 하자. 다음을 정의한다.

\[
w=\frac{R-\mathbb E_qR}{\sigma},\quad
\widehat w=\frac{R-\mathbb E_{\widehat q}R}{\widehat\sigma},\quad
v=\operatorname{diag}(\sqrt q)w,\quad
\widehat v=\operatorname{diag}(\sqrt{\widehat q})\widehat w.
\]

같은 알려진 \(\pi_0\)를 사용하므로

\[
\|\sqrt q-\sqrt{\widehat q}\|_2
=\|\sqrt d-\sqrt{\widehat d}\|_2
\le\frac{e_d}{2\sqrt{a_d}}.
\]

proxy 평균 오차는 \(R_{max}e_d\), 분산 오차는 \(3R_{max}^2e_d\) 이하이다. 따라서

\[
W=\frac{2R_{max}}{s_0},\qquad
C_w=\frac{R_{max}}{s_0}+\frac{3R_{max}^3}{s_0^3},
\quad \|w-\widehat w\|_\infty\le C_we_d,
\]

\[
\boxed{\|v-\widehat v\|_2\le\epsilon_v
:=\left(\frac{W}{2\sqrt{a_d}}+C_w\right)e_d.}
\]

flow matrices \(E,\widehat E\)와 \(A_q=E\operatorname{diag}(\sqrt q)\), \(\widehat A_q=\widehat E\operatorname{diag}(\sqrt{\widehat q})\)를 사용한다. 각 transition-error column의 norm이 \(\gamma\epsilon_P\) 이하이고 \(\sum_iq_i=1\)이므로 weighted Frobenius bound는

\[
\|(E-\widehat E)\operatorname{diag}(\sqrt q)\|_{op}
\le\gamma\epsilon_P.
\]

또 각 \(\widehat E\) column의 norm은 \(1+\gamma\) 이하이고 \(\sum_a\pi_0(a\mid s)=1\)이므로

\[
\|\widehat E\operatorname{diag}(\sqrt q-\sqrt{\widehat q})\|_{op}
\le(1+\gamma)\|\sqrt d-\sqrt{\widehat d}\|_2.
\]

결국

\[
\boxed{\|A_q-\widehat A_q\|_{op}\le\epsilon_A
:=\gamma\epsilon_P+\frac{(1+\gamma)e_d}{2\sqrt{a_d}}.}
\]

이 둘째 항은 \(\|\widehat E\|_{op}e_d/(2\sqrt{a_d})\)를 쓰는 단순 bound보다 action 수 의존성이 적다.

**Row-space perturbation.** 두 행렬은 모두 full row rank S이다. discounted stochastic flow는 full row rank이고 양의 diagonal을 곱해도 rank가 보존된다. 같은 rank인 두 subspace의 최대 principal angle은 한쪽 projection norm과 같다. 단위 \(u\in\operatorname{row}(\widehat A_q)\)를 \(u=\widehat A_q^Tz\), \(\|z\|\le1/\sigma_{min}(\widehat A_q)\)로 표현하면

\[
\|\Pi_{\ker A_q}u\|
=\|\Pi_{\ker A_q}(\widehat A_q-A_q)^Tz\|
\le\epsilon_A/\sigma_{min}(\widehat A_q).
\]

따라서

\[
\|\Pi_{\operatorname{row}A_q}-\Pi_{\operatorname{row}\widehat A_q}\|_{op}
\le \min\{1,\epsilon_A/\sigma_{min}(\widehat A_q)\}.
\]

known-model 임계값은 \(r_c=\|\Pi_{\operatorname{row}A_q}v\|\)이므로,

\[
\boxed{|r_c-\widehat r_c|\le \xi
:=\epsilon_v+\min\{1,\epsilon_A/\sigma_{min}(\widehat A_q)\}.}
\]

confidence interval은 \([\max(0,\widehat r_c-\xi),\min(1,\widehat r_c+\xi)]\)이다. \(\ell\)이 하한보다 작으면 strict 안전 개선은 불가능하며, \(\ell>0\)이면 safe set은 q뿐이다. \(\ell\)이 상한보다 크면 strict 안전 개선 정책이 존재한다. 경계 안이면 판정을 유보한다. 존재 판정은 정책을 직접 학습하거나 실제 개선량을 인증한 것은 아니다.

## 3. 관측 가능한 floor와 표본 수

별도로 true floor를 알 필요 없이

\[
a_d=\min_s\widehat d_s-e_d,\qquad
s_0=\sqrt{\widehat\sigma^2-3R_{max}^2e_d}
\]

를 사용할 수 있다. 둘 중 양수가 아닌 값이 있으면 이 공식은 vacuous로 반환해야 한다. 불가능한 임의 epsilon floor로 수치를 잘라서 confidence를 주장해서는 안 된다.

또 모든 \(z\)에 대해 Jensen 부등식과 stochastic resolvent norm으로

\[
\|\widehat A_q^Tz\|^2\ge
\sum_s\widehat d_s[z_s-\gamma(\widehat P_{\pi_0}z)_s]^2,
\quad \sigma_{min}(\widehat A_q)
\ge\frac{(1-\gamma)\sqrt{\min_s\widehat d_s}}{\sqrt S}.
\]

즉 state floor가 유지되면 \(\min_{s,a}\pi_0(a\mid s)\to0\) 때문에 이 singular value가 자동으로 0이 되는 것은 아니다.

각 row에 n개 독립 generative 표본을 주면 subset Hoeffding와 union bound로

\[
\Pr(\max_{s,a}\|\widehat P-P\|_1>\epsilon_P)
\le SA\,2^S\exp(-n\epsilon_P^2/2).
\]

따라서 \(\epsilon_P=\sqrt{2\log(SA2^S/\delta)/n}\)를 사용할 수 있다. 같은 fixed n에서 joint event 하나로 모든 normalization과 projection을 처리한다. 반복적으로 확인하려면 각 확인 회차의 \(\delta_m\)을 합이 \(\delta\) 이하가 되도록 나누거나 유효한 time-uniform model confidence를 사용해야 한다.

state/variance floor와 \(\gamma,S,A\)가 고정되고 임계값까지의 margin \(|\ell-r_c|\ge\Delta>0\)이면, 위 bound는 \(n=O(\Delta^{-2}\log(1/\delta))\)에 판정할 수 있다. 여기서 상수는 명시한 floor·discount·차원에 의존한다. **실제 종료 보장에는 \(2\xi<\Delta\)가 충분하다**: empirical center 자체가 최대 \(\xi\)만큼 움직일 수 있기 때문이다. 이 상수들은 보수적일 수 있으며 이 식을 최적 표본 수나 실용적인 비용 우위로 주장하지 않는다.

이 명제의 도구들은 resolvent identity, normalization perturbation, 같은-rank subspace perturbation, Hoeffding union bound이다. 각각은 표준이다. 여기서 얻은 구조적 결론은 q의 최소 state-action mass 대신 **최소 state marginal**만으로 이 특정 임계값을 인증할 수 있다는 것이다.

## 4. 정확한 두 상태 family

상태 \(s\in\{0,1\}\), 행동 \(a\in\{0,1\}\), 초기 state 1 확률 \(1/2\), \(\pi_0(a=1\mid s)=\varepsilon\)로 둔다. \(0<\varepsilon<1\)는 알려져 있다. 전이는

\[
P_p(s'=1\mid s,a)=p+\kappa a,
\quad \kappa=.2,\quad p\in[.4,.6],
\quad R(s,a)=s.
\]

\(b=\gamma\kappa\), \(m=(1-\gamma)/2+\gamma p\)라 두면 기준의 state 1 occupancy는 \(d=m+b\varepsilon\)이고 q는 Bernoulli(d)와 Bernoulli(\(\varepsilon\))의 product이다. 최소 state marginal과 proxy 분산은 \(\varepsilon\to0\)에서도 양수로 유지된다.

flow row space는 상수와 centered potential
\(s-m-ba=(s-d)-b(a-\varepsilon)\)로 생성된다. q 아래 두 항이 uncorrelated이므로 직접 projection하면

\[
\boxed{r_c^2=\frac{d(1-d)}{d(1-d)+b^2\varepsilon(1-\varepsilon)}.}
\]

이 family에는 실제 action control이 있다(\(\kappa>0\)). 그러나 \(\varepsilon\to0\)이면 \(r_c\to1\). 따라서 예를 들어 \(\ell=.8\)에서는 일정 margin을 가진 **안전 개선 불가능 판정**이 된다. 명제 L1은 작은 action probability의 역수 없이 이를 인증한다. 특정 family의 구조와 parameter 범위까지 알고 있다면 더 직접적인 혹은 표본 없는 보수적 판정이 가능할 수 있다. L1은 그런 구조를 알지 못하는 일반 tabular 모델에도 적용하는 상한이다.

## 5. 명제 L2: uniform absolute robust-value 추정에는 1/ε 표본이 필요하다

두 세계 \(p_\pm=p_0\pm t\sqrt\varepsilon\), \(p_0=.5\), 고정 \(t>0\)를 비교한다. 충분히 작은 \(\varepsilon\)에서 두 parameter는 위 범위 안에 있다. 동일한 고정 정책 \(a=s\)의 state 1 occupancy는

\[
d_\mu=\frac{m}{1-b}.
\]

이 정책의 normalized proxy gain과 residual은

\[
x=\frac{d_\mu-d}{\sqrt{d(1-d)}},\qquad
y^2=\frac{(1-d_\mu)^2}{(1-d)(1-\varepsilon)}+
\frac{d_\mu^2}{d\varepsilon}-1-x^2.
\]

동일한 y를 더 안정적으로 쓰면

\[
y^2=\frac{\varepsilon}{1-\varepsilon}\frac{(1-d_\mu)^2}{1-d}
+\frac{1-\varepsilon}{\varepsilon}\frac{d_\mu^2}{d}.
\]

따라서 \(y=\varepsilon^{-1/2}H(m,\varepsilon)\),
\(H(m,0)=\sqrt m/(1-b)\)이다. m이 compact 내부에 있으므로 H와 그 m-미분은 \(\varepsilon=0\)까지 연속이다. 평균값정리를 적용하면

\[
\boxed{F_\ell(p_+,\varepsilon)-F_\ell(p_-,\varepsilon)
\longrightarrow
-\frac{\sqrt{1-\ell^2}\,\gamma t}{(1-\gamma\kappa)\sqrt{m_0}},
\quad m_0=(1-\gamma)/2+\gamma p_0.}
\]

이는 **두 세계 사이 전체 차이**이며 중심 대비 한쪽 변화의 두 배다. x의 차이는 \(O(\sqrt\varepsilon)\)로 사라진다. \(\gamma=.9,\kappa=.2,\ell=.8,t=.25\)이면 극한의 절댓값은 약 .2328이다. 따라서 고정 정확도 \(\eta=.05\)에 대해 충분히 작은 \(\varepsilon\)에서 두 값 사이 간격이 \(2\eta\)보다 크다.

임의의 adaptive generative 알고리즘이 이 고정 정책값을 두 세계에서 각각 확률 \(1-\delta\) 이상으로 \(\eta\) 이내 추정한다고 하자. 출력이 두 true value의 중점 어느 쪽인지를 이용하면 오류 확률이 \(\delta\) 이하인 두 세계 검정이 된다. 알고리즘은 매번 어떤 (s,a)를 관측할지 과거에 따라 선택해도 된다. transcript KL chain rule과 data processing으로

\[
\mathbb E_-N\cdot\max_a\operatorname{KL}
(\operatorname{Ber}(p_-+\kappa a)\Vert\operatorname{Ber}(p_++\kappa a))
\ge\operatorname{kl}(1-\delta,\delta).
\]

이는 [Kaufmann–Cappé–Garivier, JMLR 2016, Lemma 1](https://www.jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf)의 표준 adaptive change-of-measure 논리이다. 해당 일반 도구를 새로운 하한 기법으로 주장하지 않는다.

모든 parameter가 [.4,.8]에 있으므로 각 row KL은
\(4t^2\varepsilon/[.8(1-.8)]=25t^2\varepsilon\) 이하이다. 따라서

\[
\boxed{\mathbb E_-N\ge
\frac{\operatorname{kl}(1-\delta,\delta)}{25t^2\varepsilon}
=\Omega(\varepsilon^{-1}\log(1/\delta)).}
\]

고정 정책 하나에 대한 하한이므로 모든 공통 정책을 균일하게 추정하는 알고리즘에도 적용된다. lower bound는 정해진 sample schedule에 한정되지 않는다. 추가적인 exact-q oracle은 허용하지 않는다. 이 family에서는 \(p=[d-(1-\gamma)/2-\gamma\kappa\varepsilon]/\gamma\)라 q를 정확히 알면 미지 p를 즉시 복원할 수 있기 때문이다.

## 6. 분리가 말하는 것과 말하지 않는 것

동일한 unknown-MDP sampling model에서, \(\ell=.8\)의 feasibility 진단은 \(\varepsilon\)에 독립적인 고정 model accuracy로 가능하지만 all-policy absolute value estimation은 최소 \(\varepsilon^{-1}\)의 표본을 요구한다. 이는 무조건 모든 정책값을 먼저 정확히 추정하는 방식이 이 진단에 불필요할 수 있음을 보여준다. 데이터가 서로 다른 normalization에 쓰인다는 이유로 독립 표본을 가정한 결과가 아니다.

다만 다음 제한이 중요하다.

- 하한의 고정 정책 \(a=s\)는 두 세계 모두에서 \(F_\ell=-\Theta(\varepsilon^{-1/2})\)인 좋지 않은 정책이다. 비교 대상은 **고정 절대오차의 uniform value estimation**이다. relative error, 안전 집합 안의 값만 추정, near-optimal policy만 구별하는 문제의 하한은 아니다.
- 두 세계 모두 strict 안전 개선이 불가능하다. 이 정리는 negative feasibility 판정이 쉬운 경우를 보인다. 유익한 새 정책을 찾아내는 positive-case 학습 비용을 분리한 것은 아니다.
- correlated reward class는 q-weighted variance만 고정하며 pointwise true reward의 ε-independent bound를 두지 않는다. 희귀 action에서 가능한 true reward 크기가 커지는 구조가 절대값 추정의 민감도를 만든다. 그런 reward bound를 추가하면 원래 F 공식과 하한을 다시 분석해야 한다.
- model confidence의 상수는 보수적일 수 있다. asymptotic sample-dependence의 분리이지, 현재 구현의 실제 표본 수 우위라는 뜻은 아니다.
- generative row access가 필수다. offline reference trajectories에서 같은 row coverage를 얻는 비용을 이 상한에 숨기면 안 된다.

## 7. 이 연구에서 확보한 추가 결과와 다음 핵심

확보한 것은 known-model projection 정리를 넘어선 **같은 데이터의 q 정규화까지 포함하는 유효한 임계값 confidence**와, minimum-action probability가 사라지는 이유 및 정확한 두 환경 하한이다. 주장의 핵심은 서로 다른 추론 목표의 비용 차이이며, 같은 objective를 두 방법으로 계산해서 더 빠르다고 주장한 것이 아니다.

정리의 부품은 표준이고 두 환경 검정 하한도 표준 도구다. 신규성은 문제별 결론과 구체적인 적용 범위에 대해 별도로 검토해야 한다. 특히 uniform-value baseline을 이기는 것만으로 가장 강한 직접 feasibility estimator를 이기는 알고리즘이 되는 것은 아니다. 이후 논문 수준의 목표는 (a) 임계값 근처의 positive/negative 진단에 맞는 더 날카로운 표본 복잡도, (b) 유효한 safe policy construction, (c) 모델 전체보다 적은 양을 추정하는 quotient estimator 중 하나를 구체적으로 완성하는 것이다. 이 노트가 그 세 목표를 이미 해결했다고 쓰면 안 된다.
