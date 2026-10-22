# η-safety의 유한 학습 가능성: 보수적인 충분조건

2026-10-13 · boundary_learnability_theory.md의 별도 보충 · 기존 파일 변경 없음

## 대상과 결론

앞 문서의 3-state family만 다룬다. 알려진 것은 family 구조, reference policy, raw proxy, γ=.8, 상관 구간 [ℓ,h]=[√(3/8),.9]이며, 유일한 미지수는 root transition의 p∈[.4,.6]이다. 정확한 q를 제공하지 않는다. root에서 독립 Bernoulli(p) 표본 N개를 얻을 수 있다. true-reward 관측은 필요하지 않다.

임의의 고정 η>0에 대해, 높은 확률의 **η-safety와 η-safe 최적 regret에 대한 ε 근사**는 유한 N으로 가능하다. 아래는 표준 confidence-set robustification의 구체적 충분 상한이다. 일반 MDP의 새 알고리즘, 최적 표본복잡도, 또는 matching lower bound를 증명한 결과가 아니다.

negative policy parameter u는 reference u=0에 지배되므로 u∈[0,1]만 고려해도 최적값이 바뀌지 않는다. 이 구간에서는 모든 p에 대해 continuum regret가 점별로 endpoint regret와 같다. 따라서 여기에는 endpoint-to-continuum 계수 κ가 필요 없다.

## 1. 균일 연속성 상수

D(p)=1−γ(1−p)², x(p)=√γ p/√D(p), y(p)=√(γp−x(p)²)라 두면

\[
F_{r,p}(u)=u\{r x(p)-\sqrt{1-r^2}y(p)\},\qquad 0\le u\le1.
\]

분모의 하한은 D≥.712이다. 직접 미분하면

\[
x'(p)=\frac{\sqrt\gamma[1-\gamma(1-p)]}{D(p)^{3/2}},
\quad y'(p)=\frac{\gamma-2x(p)x'(p)}{2y(p)}.
\]

compact interval에서 다음 보수적 bounds를 쓸 수 있다.

\[
x\le\frac{\sqrt{.8}(.6)}{\sqrt{.712}}<.637,
\quad x'\le\frac{\sqrt{.8}(.68)}{.712^{3/2}}<1.013,
\]

\[
y^2=\frac{\gamma p(1-p)[1-\gamma(1-p)]}{D(p)}
\ge .8(.4)(.4)(.52),
\]

where the last bound uses D≤1. Consequently |y'|<4.1. Because the coefficient vector (r,√(1−r²)) has norm one, **L=5.2** is a valid conservative constant in

\[
|F_{j,p}(u)-F_{j,p'}(u)|\le L|p-p'|,
\quad j\in\{\ell,h\},\ u\in[0,1].
\]

Also **M=.7** satisfies 0≤V_j(p)≤M and [F_{j,p}(u)]₊≤M. These constants were chosen for an elementary explicit guarantee, not estimated from simulation outcomes.

Let V_j(p)=max_{u∈[−1,1]}F_{j,p}(u) denote the full-policy benchmark, and

\[
H_p(u)=\max_{j\in\{\ell,h\}}\{V_j(p)-F_{j,p}(u)\}.
\]

Taking maxima preserves the L-Lipschitz bound for V_j. Hence H_p(u) is **2L-Lipschitz in p**, uniformly in u. Recomputing the benchmark when p changes is essential; bounding only the candidate utility would omit half of this uncertainty.

## 2. Robust interval construction

For fixed N, set

\[
\widehat p=N^{-1}\sum_{i=1}^N X_i,\qquad
b_N=\sqrt{\frac{\log(2/\delta)}{2N}},\qquad
I=[\widehat p-b_N,\widehat p+b_N]\cap[.4,.6].
\]

Hoeffding gives P(p∈I)≥1−δ. If I is empty off this confidence event, return the reference. Define an exact robust solution on a nonempty I by

\[
\widehat u\in\arg\min_{0\le u\le1}\sup_{p'\in I}H_{p'}(u)
\quad\text{subject to}\quad
\inf_{p'\in I}F_{\ell,p'}(u)\ge-\eta.
\]

Reference u=0 is feasible, and compactness gives an optimum. This definition requires global interval maximization and minimization; it does **not** assert that the worst model always lies at the interval endpoints. A numerically approximate optimizer must separately guarantee feasibility; a small objective tolerance alone does not certify safety.

On p∈I, the output is η-safe. Let u* be a true η-safe minimizer and k=2Lb_N. For every p'∈I,

\[
F_{\ell,p'}(u^*)\ge-\eta-k.
\]

Positive-ray homogeneity makes a u* robust feasible for a=η/(η+k). Moreover,

\[
H_p(a u^*)\le H_p(u^*)+(1-a)M.
\]

Using the diameter of I, the benchmark-inclusive Lipschitz bound, and the robust optimizer's defining inequality yields

\[
\begin{aligned}
H_p(\widehat u)
&\le\sup_{p'\in I}H_{p'}(\widehat u)
\le\sup_{p'\in I}H_{p'}(a u^*)\\
&\le H_p(u^*)+4Lb_N+\frac{2MLb_N}{\eta+2Lb_N}.
\end{aligned}
\]

Therefore, with probability at least 1−δ, both η-safety and

\[
\boxed{\mathcal R_p(\widehat u)-\mathcal R^*_{p,\eta}
\le 4Lb_N+\frac{2MLb_N}{\eta+2Lb_N}
\le 2Lb_N(2+M/\eta)}
\]

hold. An additive certified global objective error ε_opt adds ε_opt to the right hand side. It does not alter the feasibility requirement.

One explicit sufficient fixed sample size is

\[
\boxed{N\ge\left\lceil
\frac{2L^2(2+M/\eta)^2\log(2/\delta)}{\varepsilon_{perf}^2}
\right\rceil.}
\]

This is finite for every η,ε_perf>0 and is O(η⁻² ε_perf⁻² log(1/δ)) in the small-η regime. It is deliberately conservative and is **not** yet an optimal-rate statement. Only the unknown root row needs samples because the other rows are known in this family. The same formula cannot be advertised as the sample complexity of a general unknown tabular MDP.

## 3. A simpler computable comparator

An interval optimizer is not necessary to demonstrate finite learnability. Clip the empirical mean into [.4,.6], obtaining p_tilde. On the same event |p_tilde−p|≤b_N. If e=Lb_N<η, solve the **single estimated-model** problem

\[
\min_{u\in[0,1]}H_{p_{tilde}}(u)
\quad\text{subject to}\quad
F_{\ell,p_{tilde}}(u)\ge-\eta+e.
\]

The output is truly η-safe. Shrink the true optimizer by a=(η−e)/(η+e); it is feasible for this tightened problem. Two benchmark-inclusive transfers between p and p_tilde give

\[
\mathcal R_p(\widehat u)-\mathcal R^*_{p,\eta}
\le4e+\frac{2Me}{\eta+e}.
\]

This construction is explicit. Write d=−F_{ℓ,p_tilde}(1), b=F_{h,p_tilde}(1)>0. If d≤0, choose u=1. If d>0, choose

\[
\widehat u=\min\left\{\frac{b}{b+d},\frac{\eta-e}{d}\right\}.
\]

For this comparator, N must also ensure e<η. For example N≥2L² log(2/δ)/η² ensures e≤η/2. The interval method above does not require this additional condition. This simple confidence-tightening comparator is a required baseline for any more elaborate proposed learner; its formula and guarantee are standard robust optimization reasoning specialized to the family.

## 4. Scope, reward scaling, and the next unproved target

The result uses **one fixed-N confidence event**. No confidence claim is made for adaptively chosen checkpoints without a confidence sequence or explicit δ allocation. Sampling is independent of the final policy output, but policies and q estimates may be computed from the same data: uniformity over p and u covers this dependence. No exact q oracle or independent q-estimation dataset is assumed.

Under R_real=.5+.2R_normalized, replace L,M by 1.04,.14 and measure both η and ε_perf in the scaled improvement units. Safety signs, selected policy coordinates, and the reasoning are unchanged. Thus both the exact-safety impossibility and the positive η-safety result also have a bounded [0,1] reward realization.

An interesting **unproved next target** is a matching lower bound. In the active-constraint region p<p0, let d(p)=−F_{ℓ,p}(1)>0 and b(p)=F_{h,p}(1)>0. The η-safe near-optimal answers then lie in

\[
\left[\frac\eta{d(p)}-\frac{\varepsilon_{perf}}{b(p)},\frac\eta{d(p)}\right].
\]

Choosing two models with safety caps separated by a suitable constant times ε_perf may force distinct answers while their Bernoulli parameters differ by order η ε_perf, suggesting a change-of-measure lower bound of order η⁻² ε_perf⁻². This still requires explicit uniform constants, a range of η and ε_perf, verification that both models remain in the active-constraint regime, and correct treatment of joint versus separately allocated error probabilities. **No matching lower bound is claimed here.** This is a concrete next two-week proof target rather than an accomplished result.

Existing safe learning results already exploit strict margin or allow approximate safety; see [Amani et al., ICML 2021, Assumption 2](https://proceedings.mlr.press/v139/amani21a/amani21a.pdf) and [Camilleri et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/d6929af3791b2cec21c136b573aa87f2-Paper-Conference.pdf). The present positive proof is a standard sufficient construction. Its role is to complete the specific unknown-transition boundary example with an explicit learnable relaxation, not to rename a generic confidence-set method as a new algorithm.
