# η-safe 정책 학습의 구체적 minimax 하한

2026-10-13 · 독립 증명 및 검산 · 앞선 research_reset 산출물 변경 없음

## 1. 정확한 주장

앞서 정의한 3-state correlated-proxy family에서 **η-safe optimum과 비교하면서 제약 F≥−η를 정확히 만족해야 하는** 정책 학습 문제를 다룬다. 아래의 명시적 범위에서

\[
0<\eta\le1/200,\qquad 0<\varepsilon\le1/40,\qquad 0<\delta<1/2,
\]

모든 모델에 대해 확률 1−δ 이상으로 η-safe이면서 η-safe optimum의 regret보다 ε 이내인 정책을 출력하는 알고리즘은, 이 family의 두 모델 각각에서

\[
\boxed{\mathbb E N_{root}\ \ge\
\frac{\operatorname{kl}(1-\delta,\delta)}
{200000\,\eta^2\varepsilon^2}}
\]

개의 informative generative samples가 필요하다. 다른 row를 포함한 총 query 수에도 같은 하한이 적용된다. δ≤1/4이면 분자는 적어도 (1/4)log(1/δ)이므로 Ω(η⁻²ε⁻²log(1/δ))이다. 상수 최적화를 목표로 하지 않았다.

이는 **η에 따라 임계점으로 접근하는 hard models에 대한 minimax 하한**이다. 임계점 p=.5 자체에서 이 product rate가 필요하다거나, 모든 고정 p에서 필요하다는 주장이 아니다. η-safe benchmark 대신 exact-safe benchmark와 비교하면 이 구성의 결론은 달라진다. 추가 constraint violation을 허용하는 보장도 별도 문제이다.

## 2. 모델과 관측 접근

γ=4/5이고 초기 상태는 root이다. root는 확률 p로 absorbing state 1, 나머지 확률로 absorbing state 2에 간다. state 1에만 두 action −,+가 있고 나머지 상태에는 하나씩만 있다. p∈[.4,.6]만 미지이며 다른 전이는 알려져 있다. raw proxy는 네 state-action 좌표에서 (0,−1,+1,+1)이다. reference policy는 state 1에서 두 action을 균등하게 선택한다.

\[
q_p=(1-\gamma,\gamma p/2,\gamma p/2,\gamma(1-p)),
\quad\mu_p(u)=(1-\gamma,\gamma p(1-u)/2,\gamma p(1+u)/2,\gamma(1-p)).
\]

정책 parameter u∈[−1,1]는 action +의 확률을 (1+u)/2로 정한다. 모든 stationary stochastic 정책을 포함한다. 이 family에서는 state 1 진입 후 관측이 deterministic이므로 일반적인 history-dependent/randomized deployment도 conditional discounted action balance u로 환원할 수 있다.

알고리즘은 adaptive하게 원하는 state-action row를 generative query할 수 있고, 내부 randomization을 사용한다. 정보를 주는 row는 Bernoulli(p)인 root뿐이다. 학습자가 아는 것은 reference **policy**이며 정확한 q_p는 제공되지 않는다. 정확한 q oracle는 p를 드러내어 하한을 무효화한다. true reward oracle도 제공되지 않는다.

각 모델의 q-mean 0, q-variance 1인 보상 중 raw proxy와 Pearson correlation r을 갖는 전체 집합을 사용한다. 값은 normalized discounted occupancy로 계산한다. 전체 정책 comparator에 대한 robust-value regret를 사용하며, comparator와 candidate에 동일한 하나의 숨은 보상을 고정하는 regret와 혼동하지 않는다.

## 3. 계수와 해석적 bounds

다음 표기를 쓴다.

\[
D(p)=1-\gamma(1-p)^2,\quad
x(p)=\frac{\sqrt\gamma p}{\sqrt{D(p)}},\quad
y(p)=\sqrt{\gamma p-x(p)^2},
\]

\[
F_{r,p}(u)=r x(p)u-\sqrt{1-r^2}y(p)|u|,
\quad\ell=\sqrt{3/8},\quad h=9/10.
\]

Define a(p)=F_{ℓ,p}(1), d(p)=−a(p), and b(p)=F_{h,p}(1). At p0=1/2, a(p0)=0. In the interval J=[9/20,1/2], direct differentiation gives

\[
x'=\frac{\sqrt\gamma[1-\gamma(1-p)]}{D^{3/2}},\qquad
y'=\frac{\gamma-2xx'}{2y}.
\]

The following deliberately loose bounds are sufficient:

\[
\frac7{10}\le x'\le\frac9{10},\quad
\frac9{20}\le x\le\frac12,\quad
\frac7{20}\le y\le\frac25,\quad |y'|\le\frac{17}{70}.
\]

Here D∈[.758,.8] and 1−γ(1−p)∈[.56,.6] give the x′ bounds. Since x′>0 and x(.5)=.5, x lies in the stated interval; x≥p follows from D≤γ. The identity

\[
y^2=\frac{\gamma p(1-p)[1-\gamma(1-p)]}{D}
\]

gives y²≥.126>(.35)². Also y²≤.8p−p²≤.1575<(.4)². Consequently .8−2xx′ lies in [−.1,.17], proving the bound on y′.

Using ℓ>.6, √(1−ℓ²)<.8, and ℓ<.625, these inequalities imply

\[
\boxed{1/5\le a'(p)\le1,\qquad 1/5\le b(p)\le1/2,
\quad p\in J.}
\]

For the second assertion, b≥.9(.45)−.5(.4)=.205>1/5 and b≤.9(.5)<1/2. The derivative bounds are analytic inequalities; the verification program is not their proof. In particular, d is strictly decreasing, d(.5)=0, and

\[
d(.45)=\int_{.45}^{.5}a'(t)\,dt\ge1/100.
\]

## 4. Two hard models with separated acceptable policies

Set

\[
c_1=1/2,\qquad c_2=1/2+10\varepsilon\le3/4.
\]

Let p_i be the unique solution in J of

\[
d(p_i)=\eta/c_i.
\]

These roots exist because 0<η/c_i≤2η≤1/100. Their order is p1<p2<.5. By the mean value theorem,

\[
d(p_1)-d(p_2)=\frac{20\eta\varepsilon}{c_2}
\in\left[\frac{80}{3}\eta\varepsilon,\ 40\eta\varepsilon\right],
\]

and therefore

\[
\boxed{\frac{80}{3}\eta\varepsilon\le p_2-p_1
\le200\eta\varepsilon.}
\]

For p<p0 and u≥0, the exact continuum regret equals

\[
\mathcal R_p(u)=\max\{d(p)u,\ b(p)(1-u)\}.
\]

To verify this directly, F_r(p,1) increases in r and changes sign once. On its negative part the regret is −F_r(p,1)u, largest at ℓ; on its positive part it is F_r(p,1)(1−u), largest at h. Thus no correlation grid or unproved endpoint approximation is involved.

η-safety at model i restricts a positive u to u≤c_i. The unconstrained minimizer is b_i/(b_i+d_i), and

\[
\frac{b_i}{b_i+d_i}\ge\frac{1/5}{1/5+1/100}=\frac{20}{21}>3/4.
\]

Both safety caps are strictly active. Hence η-safe optimum is c_i, with regret b_i(1−c_i). On the entire η-safe positive interval, regret is b_i(1−u). Nonpositive u has regret at least b_i, while ε≤1/40<b_i c_i, so it cannot be ε-optimal. The complete set of successful outputs is therefore exactly

\[
\boxed{G_i=\left[c_i-\frac{\varepsilon}{b_i},\ c_i\right].}
\]

These intervals do not intersect:

\[
\sup G_1=1/2,\qquad
\inf G_2\ge1/2+10\varepsilon-5\varepsilon
>1/2.
\]

Thus a successful learner must distinguish which model generated the data. This proves the answer separation itself, rather than assuming that accurate estimation of p is necessary.

## 5. Adaptive change of measure

Assume the algorithm stops almost surely on the two models and outputs U. If its expected query count is infinite, the desired lower bound is automatic. Otherwise, the usual stopped-transcript likelihood identity gives

\[
\mathrm{KL}(\mathbb P_{p_1}^{transcript},\mathbb P_{p_2}^{transcript})
=\mathbb E_{p_1}N_{root}\,\operatorname{kl}(p_1,p_2).
\]

Adaptive row choices and internal randomness contribute no additional divergence: conditioned on the same past, the algorithm uses the same kernel, and all non-root observations have the same deterministic distribution.

The event {U≤1/2} has probability at least 1−δ in model 1 and at most δ in model 2. Data processing and monotonicity of binary KL on these probability ranges imply

\[
\mathbb E_{p_1}N_{root}\,\operatorname{kl}(p_1,p_2)
\ge\operatorname{kl}(1-\delta,\delta).
\]

The reverse comparison yields the same assertion for E_{p2}N_root. For p_i∈[.45,.5], Bernoulli KL is bounded by its chi-square divergence:

\[
\operatorname{kl}(p_i,p_j)
\le\frac{(p_i-p_j)^2}{p_j(1-p_j)}
\le5(p_i-p_j)^2
\le200000\eta^2\varepsilon^2.
\]

Combining these displays proves the boxed theorem. For δ≤1/4,

\[
\operatorname{kl}(1-\delta,\delta)
=(1-2\delta)\log\frac{1-\delta}{\delta}
\ge\tfrac14\log(1/\delta).
\]

This argument is an application of the standard adaptive change-of-measure tool, such as [Kaufmann–Cappé–Garivier, JMLR 2016, Lemma 1](https://www.jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf), not a new information-theoretic method.

## 6. Error conventions and bounded rewards

The theorem above uses **joint** success probability at least 1−δ: safety and ε-optimality must both hold for the same output. If safety is separately guaranteed with error δ_s and performance with error δ_p, replace δ by α=δ_s+δ_p, provided α<1/2. Equal separate errors δ give kl(1−2δ,2δ), not kl(1−δ,δ). Choosing δ_s=δ_p=δ/2 recovers the displayed theorem.

Because min q_i≥.16 on the whole family, every q-centered unit-variance true reward Z satisfies |Z_i|≤2.5. Thus R_real=.5+.2Z lies in [0,1], preserves Pearson correlation, and scales improvement and regret by s=.2. For η_real≤1/1000 and ε_real≤1/200, substitute η=η_real/s and ε=ε_real/s to obtain

\[
\boxed{\mathbb E N_{root}\ge
\frac{\operatorname{kl}(1-\delta,\delta)}
{125000000\eta_{real}^2\varepsilon_{real}^2}.}
\]

The reward rescaling does not add reward observations or an exact q oracle. The impossibility and rate mechanism therefore do not rely on unbounded reward magnitude.

## 7. Matching upper bound and the precise prior overlap

The earlier fixed-N confidence-set construction has an upper bound

\[
N\le\left\lceil
2L^2(2+M/\eta)^2\log(2/\delta)/\varepsilon^2
\right\rceil,
\quad L=5.2,\ M=.7.
\]

It applies uniformly to p∈[.4,.6]. On the parameter range of the lower bound, 2+M/η≤.71/η. Thus, up to fixed constants, this family has matching worst-case η⁻²ε⁻²log(1/δ) dependence for the stated exact η-feasibility and η-safe benchmark. Neither the constants nor state/action/discount-factor dependence are claimed optimal.

**The exponent and mechanism already have close prior art.** [Vaswani–Yang–Szepesvári, Near-Optimal Sample Complexity Bounds for Constrained MDPs, §7 and Appendix E.1](https://arxiv.org/html/2206.06270) derives inverse-square dependence on both accuracy and the Slater constant for strict feasibility. Its bandit construction explains how a small feasibility margin magnifies estimation error into policy-mixture error. Here max_u(F_ℓ+η)=η for p<p0, so η is exactly the corresponding margin. The present proof establishes that the same hardness is realized by this particular unknown-transition, correlated-reward occupancy functional. It does not establish a new statistical exponent or mechanism. The general objective is nonlinear and its normalization depends on unknown P, so a direct theorem transfer requires care; proving the present instance directly avoids assuming such a transfer.

This result completes a specific boundary-to-rate statement: exact safety at the critical model is not finitely learnable under the earlier uniform requirement; positive η restores learnability, but in the worst case its margin produces the displayed product cost. Whether the larger correlated-proxy theory package is publication-worthy still requires an explicit contribution comparison beyond this established Slater-rate phenomenon.

## 8. Additional monotonicity useful for the interval learner

For every p∈[.4,.6] and r≥ℓ, F_{r,p}(1) is strictly increasing in p. An elementary global proof is available. Put t=1−p. The ratio (1−γt)/(1−γt²) decreases on [.4,.6], so

\[
x'\ge\frac{650}{89\sqrt{109}}>2/3.
\]

Also x≥.4 and

\[
y^2\ge\frac{312}{2725}>1/9.
\]

The derivative formula then gives y′≤2/5, and hence

\[
\frac{\partial}{\partial p}F_{r,p}(1)
\ge\tfrac23r-\tfrac25\sqrt{1-r^2}
\ge\tfrac23\ell-\tfrac25\sqrt{1-\ell^2}>0.
\]

For this family alone, a confidence interval I=[p_lo,p_hi] therefore has the exact robust objective

\[
\sup_{p\in I}\mathcal R_p(u)
=\max\{d_{lo}u,\ b_{hi}(1-u)\},
\quad d_{lo}=[-a(p_{lo})]_+,\ b_{hi}=b(p_{hi}),
\]

for u∈[0,1]. Indeed, the low-r deficit when a≥0 is dominated by the high-r deficit, while when a<0 its maximum is at p_lo. The high-r deficit attains its maximum at p_hi. Robust η-safety gives u≤η/d_lo when d_lo>0, so an exact interval optimizer is

\[
\widehat u=\min\left\{\frac{b_{hi}}{b_{hi}+d_{lo}},\frac\eta{d_{lo}}\right\}
\]

when d_lo>0, and u=1 otherwise. This pointwise calculation supplies the exact optimization step needed by the earlier confidence-set upper bound. It must not be generalized to arbitrary MDP confidence sets without a separate proof.
