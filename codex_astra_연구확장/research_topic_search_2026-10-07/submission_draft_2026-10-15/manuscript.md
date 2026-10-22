# When Is Safe Policy Improvement Possible with Correlated Proxy Rewards?

Research draft for discussion · 15 October 2026

## Abstract

A proxy reward can correlate with a desired objective while providing no direction of policy change that is guaranteed to improve that objective. We study this distinction in finite discounted Markov decision processes with a full-support reference occupancy and a reward ambiguity set defined by reference-weighted Pearson correlation and fixed moments. Using the established correlated-proxy robust utility, we characterize when strict robust improvement is possible: the correlation must exceed a threshold determined by the fraction of proxy energy in feasible occupancy directions. We then study the cost of requiring reference-relative safety when minimizing regret across a correlation interval. The continuous interval reduces exactly at a global optimum to its two endpoints, and the price of safety admits an instance-specific identity with the unrestricted policy benchmark preserved. Finally, a well-conditioned three-state family exhibits a discontinuous exact-safe optimum and rules out uniformly safe, finite-output learning with good boundary performance. Allowing a positive safety tolerance restores finite learnability in that family. These results characterize a specified reward ambiguity model; they do not establish a new general-purpose learning algorithm.

## 1 Introduction

Reinforcement learning often optimizes a score that approximates the intended objective. A policy can increase this proxy score while decreasing the true objective, a failure commonly called reward hacking. Correlated-proxy models formalize the initial usefulness of a score through its correlation with the true reward under a reference policy [1, 2]. Their improvement guarantees depend on how the learned policy changes the distribution of visited states and actions.

A positive correlation is not itself a certificate that a strictly improving policy exists. Some of the proxy's variation may come from features whose expected contribution cannot be changed by any policy. For example, an externally determined initial condition can explain both high proxy scores and high true outcomes without indicating how the agent should act. This motivates a model-specific attainability question: given the dynamics, reference behavior, and correlation information, is any nontrivial improvement guaranteed against the entire reward ambiguity set?

We connect this attainability question to two decisions. First, how much robust performance must be sacrificed to remain no worse than the reference when the correlation is uncertain? Second, can a learner infer an adequate safe policy from transitions near the attainability boundary? Our results distinguish an exactly known environment from a favorable true environment that must be identified through data.

The known-model results apply to the full stationary stochastic policy class of a finite discounted MDP. The learning obstruction and its positive relaxation use an explicit three-state family. The proofs use standard occupancy geometry, convex optimization, and statistical continuity. Together they characterize attainability, the exact cost of safety, and a learning obstruction in a single specified reward ambiguity model.

<!-- pagebreak -->

## 2 Setting and decision criterion

Let the normalized discounted occupancy polytope of a finite MDP be

$$
\mathcal U=\{\mu\geq0:E\mu=b\},\qquad b=(1-\gamma)d_0.
$$

Here the column of $E$ for $(s,a)$ is the state basis vector minus $\gamma$ times its next-state distribution. A feasible occupancy corresponds to a stationary stochastic policy; on a state with positive marginal occupancy, the policy is obtained by normalizing that state's action occupancies. Let $q$ be a reference occupancy positive on every retained state-action coordinate. The known-model sections take the dynamics and $q$ as given.

Write $w$ for a proxy normalized under $q$, with $q$-weighted mean zero and variance one. At correlation $r$, the normalized true reward $Z$ ranges over the complete set

$$
\mathcal Z_r=\{Z:q^TZ=0,\quad \sum_iq_iZ_i^2=1,\quad \sum_iq_iw_iZ_i=r\}.
$$

Assume these sets are nonempty for the correlations considered. Additional feature restrictions or pointwise reward bounds generally change this ambiguity set. We use a fixed positive interval $0<\ell\leq h<1$; the finite-state results also have separately handled endpoint cases.

The established correlated-proxy formula [2] gives the exact worst normalized improvement over $q$:

$$
x(\mu)=w^T\mu,\quad y(\mu)=\sqrt{\chi^2(\mu\Vert q)-x(\mu)^2},
$$

$$
F_r(\mu)=\min_{Z\in\mathcal Z_r}(\mu-q)^TZ
          =rx(\mu)-\sqrt{1-r^2}\,y(\mu).
$$

The quantity $y$ is a norm of a linear occupancy displacement, so $F_r$ is concave. Since $F_r(q)=0$, maximizing $F_r$ at a known fixed $r$ already admits a safe solution. Our additional decision is how to trade performance across uncertain correlations while requiring reference-relative safety.

Define the unrestricted robust benchmark and interval regret by

$$
V_r=\max_{\nu\in\mathcal U}F_r(\nu),\qquad
\mathcal R(\mu)=\sup_{r\in[\ell,h]}\{V_r-F_r(\mu)\}.
$$

This is robust-value regret: $V_r$ and $F_r$ each concern worst-case reward performance. It is not regret against the optimal policy for one common realized hidden reward. The criterion, already suggested as a future direction in [2], measures the loss in guaranteed performance from selecting one policy before fixing $r$. Safety requires $F_r(\mu)\geq0$ for every $r$ in the interval. Since this condition implies $x\geq0$, safety is equivalent to $F_\ell(\mu)\geq0$. Let $\mathcal{S}$ denote this safe decision set. The benchmark $\mathcal{U}$ is not restricted to $\mathcal{S}$.

For comparison, the normalized ORPO bound [1] is $L_r=(x-\sqrt{1-r^2}\sqrt{x^2+y^2})/r$. For $r>0$, $L_r\geq0$ if and only if $F_r\geq0$. Thus the zero-safety set is already implicit in ORPO; defining that set is not a new result here. Pearson correlation, its normalization, and the interval are assumptions supplied to the decision problem, not quantities inferred without true-reward observations.

<!-- pagebreak -->

## 3 An exact threshold for attainable improvement

Set $D=\operatorname{diag}(\sqrt{q})$, $v=Dw$, and let $K=\operatorname{ker}(ED)$ be the subspace of feasible whitened occupancy displacements. Define

$$
a=\operatorname{Proj}_K v,\quad c=\|a\|\in[0,1],\quad
r_{\rm crit}=\sqrt{1-c^2}.
$$

Theorem 1 (attainability). A policy with $F_\ell(\mu)>0$ exists if and only if $\ell>r_{\rm crit}$. If $0<\ell<r_{\rm crit}$, $\mathcal{S}=\{q\}$. If $0<c<1$ and $\ell=r_{\rm crit}$, then

$$
\mathcal S=\{q+tDa:t\geq0,\ q+tDa\geq0\},
$$

and every point of this segment has $F_\ell=0$. These statements concern the full occupancy polytope with an interior reference, without an additional policy-class restriction.

Proof. For $z=D^{-1}(\mu-q)$, feasibility gives $z\in K$. Proxy normalization and unit mass yield

$$
x=v^Tz=a^Tz,\qquad \chi^2=\|z\|^2,\qquad
y=\sqrt{\|z\|^2-x^2}.
$$

For a nonzero $z$ and positive $\ell$, $F_\ell\geq0$ is equivalent to $x\geq0$ and $x/\|z\|\geq\sqrt{1-\ell^2}$. The maximum feasible directional ratio is $c$ by Cauchy-Schwarz. Because $q$ has full support, a sufficiently small positive displacement along any direction in $K$ is feasible. Strict improvement therefore exists precisely when $c>\sqrt{1-\ell^2}$. At equality, Cauchy-Schwarz forces $z$ to be a nonnegative multiple of $a$. Below equality, no nonzero displacement is safe. This proves all nondegenerate claims.

If $c=0$, all policies have $x=0$ and strict improvement is impossible, including at $\ell=1$. If $c=1$, strict improvement is possible for every $\ell>0$. For $0<\ell<1$ the stated singleton conclusion includes $c=0$. For $\ell=0<h$, safety requires $y=0$ and $x\geq0$, rather than $F_0\geq0$ alone. For the singleton interval $[0,0]$, safety requires only $y=0$.

The squared norm $c^2$ is the fraction of normalized proxy energy that survives after removing directions that cannot change expected return under any policy. The removed component lies in $\operatorname{row}(ED)$ and has zero inner product with every feasible occupancy displacement. This projection is a standard form of dynamics-aware reward canonicalization [3, 4]. The consequence established here is the exact threshold for the original raw correlation ambiguity set.

For example, $c=0.6$ gives $r_{\rm crit}=0.8$, whereas $c=0.9$ gives $r_{\rm crit}$ approximately 0.436. The same correlation lower bound 0.7 excludes strict guaranteed improvement in the first geometry and permits it in the second. These are algebraic illustrations, not learned-policy experiments. Absence of a robust improvement does not mean that every true reward in the ambiguity set disfavors change: a policy may improve a particular true reward while failing the uniform guarantee.

Raw correlation is not invariant to adding policy-irrelevant reward components. Such additions preserve policy rankings but change how much of a fixed raw correlation budget is informative about policy choice. The threshold exposes this dependence; it does not remove it. Its practical interpretation requires defending the chosen reward representation and reference distribution.

<!-- pagebreak -->

## 4 The exact price of reference-relative safety

Let $s_r=\sqrt{1-r^2}$, and write

$$
H(\mu)=\max\{V_\ell-F_\ell(\mu),V_h-F_h(\mu)\},\quad
t_0=\min_{\mu\in\mathcal U}H(\mu),\quad
t_S=\min_{\mu\in\mathcal S}H(\mu).
$$

Lemma 2 (endpoint optimization). The minima of continuous-interval regret over $\mathcal{U}$ and $\mathcal{S}$ equal the corresponding minima of $H$. Every exact $H$-minimizer in either decision set satisfies $\mathcal{R}=H$. For a safe approximate minimizer, $\mathcal{R}(\mu)-t_S\leq\kappa[H(\mu)-t_S]$, where $\kappa=\sec((\arccos\ell-\arccos h)/2)\leq\sqrt{2}$.

Proof. For a candidate $\mu$ and comparator $\nu$, their utility difference is $d_r=Ar+Bs_r$, where $A=x(\nu)-x(\mu)$ and $B=y(\mu)-y(\nu)$. If $A$ and $B$ have opposite signs or one vanishes, the difference is monotone; if both are nonpositive, it cannot exceed the zero available from $\nu=\mu$. An interior maximum beyond both endpoints can therefore matter only when $A,B>0$. Such a comparator strictly dominates $\mu$ in both coordinates. If $\mu$ is safe, $\nu$ is also safe. It decreases both endpoint regrets strictly, contradicting global optimality of $\mu$ for $H$. The same argument applies over $\mathcal{U}$. Compactness ensures attainment.

For the approximate claim, set $e=H(\mu)-t_S$. A dominating comparator $\nu$ is safe, so $H(\nu)\leq H(\mu)-\min(d_\ell,d_h)$ implies $\min(d_\ell,d_h)\leq e$. The interior unit weight vector $(r,s_r)$ is a nonnegative combination of the endpoint vectors, with each coefficient at most one and their sum at most $\kappa$. Therefore

$$
d_r\leq\max(d_\ell,d_h)+(\kappa-1)\min(d_\ell,d_h)\leq H(\mu)+(\kappa-1)e.
$$

Other comparators contribute at most $H(\mu)$. Subtracting $t_S$ proves the claim. If $\ell=h$, $\mathcal{R}=H$ and $\kappa=1$ directly.

This lemma concerns global optimization. An arbitrary current policy can have an interior worst correlation; its regret cannot generally be evaluated by the two endpoints alone.

Theorem 3 (price identity). Set $M_h^S=\max_{\mu\in\mathcal{S}}F_h(\mu)$. Then

$$
t_S=\max\{t_0,V_h-M_h^S\},\qquad
\operatorname{Price}_{\rm safe}=[V_h-M_h^S-t_0]_+.
$$

Proof. Both expressions inside the maximum are lower bounds on $t_S$. If $t_0<V_\ell$, every unrestricted endpoint minimizer has $F_\ell\geq V_\ell-t_0>0$, and is already safe. Hence $t_S=t_0$. Otherwise choose a safe policy attaining $M_h^S$. Its low-end regret is at most $V_\ell\leq t_0$ and its high-end regret is $V_h-M_h^S$, so it attains the maximum of the two lower bounds. Lemma 2 transfers this endpoint statement to continuous-interval regret.

The result preserves the unrestricted comparator and isolates the additional cost of restricting the decision policy. It does not imply a positive cost in every instance. It also gives a known-model computation: solve the two unrestricted endpoint benchmarks, then a minimax problem with the norm epigraph $z\geq y(\mu)$, endpoint inequalities $V_j-r_jx+s_jz\leq t$, and safety $s_\ell z\leq\ell x$. These are second-order cone constraints. A constrained maximization of $F_h$ separately checks the price formula. This is tractability of a known finite occupancy problem, not a guarantee for a local neural policy optimizer.

<!-- pagebreak -->

## 5 A realizable example with a positive safety price

Consider a contextual bandit with two equiprobable contexts. The first has two actions and the second has one. The entire stationary policy class has occupancies

$$
q=(1/4,1/4,1/2),\quad
\mu(t)=(1/4+t/4,1/4-t/4,1/2),\quad -1\leq t\leq1.
$$

Choose orthonormal $k=(1,-1,0)/\sqrt{2}$ and $u=(1/2,1/2,-1/\sqrt{2})$; let $v=(3/5)k+(4/5)u$ and $w=D^{-1}v$. The proxy is $q$-centered and normalized. Direct calculation gives

$$
x(t)=\frac{3t}{5\sqrt2},\quad y(t)=\frac{4|t|}{5\sqrt2},\quad
c=3/5,\quad r_{\rm crit}=4/5.
$$

Take $[\ell,h]=[3/5,24/25]$. Only $t=0$ is safe. For $t\geq0$ the low-end utility is $-At$ and high-end utility is $Bt$, where $A=7/(25\sqrt{2})$ and $B=44/(125\sqrt{2})$. Consequently

$$
\mathcal R(t)=\max\{At,B(1-t)\},\quad
t^*=\frac{44}{79},\quad t_0=\frac{AB}{A+B},\quad t_S=B.
$$

The unrestricted regret is approximately 0.110273, the safe regret is 0.248902, and the price is 0.138629. These are full-policy population values. They do not compare a finite policy menu to an unrestricted benchmark.

![Exact safety price in a realizable contextual bandit](figures/exact_price.png)

Figure 1. Analytic regret curves for the undominated nonnegative policy interval. Negative policies are dominated by the reference. The unconstrained compromise improves high-correlation performance while accepting a negative robust improvement at the low correlation. The exact-safe set contains only the reference. Curves are deterministic evaluations of the displayed formulas.

This example also rules out a uniform multiplicative bound on the price. Fix $h>4/5$ and increase $\ell$ toward $4/5$ from below. Then $A$ tends to zero while $B$ stays positive, so $t_S/t_0=1+B/A$ diverges. At $\ell=4/5$ the entire positive ray becomes safe and $t=1$ has zero regret. Thus the optimal exact-safe value jumps at the threshold, even in a realizable full-support bandit.

The phenomenon is not evidence that the reference is the best policy for the realized true reward. It is the price of defending against all rewards in the stipulated ambiguity set. More reward information could shrink that set and change the answer.

<!-- pagebreak -->

## 6 A transition-learning obstruction at the boundary

We now keep a raw proxy fixed and make one transition unknown. There are three states: root 0 and absorbing states 1 and 2. The root goes to state 1 with probability $p$ and to state 2 otherwise. State 1 has two actions, denoted minus and plus; all other states have one. Let $\gamma=4/5$ and $p$ lie in $[0.4,0.6]$. The reference chooses the two actions equally. A stationary policy $u\in[-1,1]$ chooses plus with probability $(1+u)/2$. In the coordinate order (root,minus,plus,state 2),

$$
q_p=(1-\gamma,\gamma p/2,\gamma p/2,\gamma(1-p)),
$$

$$
\mu_p(u)=(1-\gamma,\gamma p(1-u)/2,\gamma p(1+u)/2,\gamma(1-p)).
$$

The known raw proxy is $(0,-1,1,1)$. Its reference mean is $m_p=\gamma(1-p)$, and variance is $\sigma_p^2=\gamma-\gamma^2(1-p)^2$. Each true model defines its own normalization and ambiguity set; the learner is not given $q_p$. Exact $q_p$ would reveal $p$ and remove the estimation problem. A generative query may request any valid transition row, without a safety restriction on data collection.

Set $L_p=\sqrt{\gamma p}$, $c_p^2=p/[1-\gamma(1-p)^2]$, and $r_c(p)=\sqrt{1-c_p^2}$. Then

$$
F_{r,p}(u)=L_p\{r c_pu-\sqrt{1-r^2}\,r_c(p)|u|\}.
$$

Fix $p_0=1/2$, $\ell=\sqrt{3/8}$, and $h=0.9$ across the family. Since $c_p$ increases strictly with $p$, the only exact-safe policy for $p<p_0$ is $u=0$. At $p_0$, every $u\in[0,1]$ is safe, and the optimal safe regret is zero at $u=1$. The reference regret is

$$
B_0=L_{p_0}\left(hc_{p_0}-\sqrt{1-h^2}\,r_c(p_0)\right)\approx0.281181.
$$

Every policy within $\varepsilon<B_0/2$ of the boundary optimum has $u>1/2$.

Theorem 4 (no uniformly exact-safe finite output). Fix $\delta<1/2$ and $0<\varepsilon<B_0/2$. No adaptive randomized generative-query learner can both output an exact-safe policy with probability at least $1-\delta$ at every $p<p_0$ sufficiently near $p_0$, and output a policy with regret at most $\varepsilon$ in finite time with probability at least $1-\delta$ at $p_0$.

Proof. Let $A_n=\{\tau\leq n,U\neq0\}$. Below $p_0$, safety requires $\operatorname{Pr}_p(A_n)\leq\delta$. Couple the learner's randomness and next-state uniforms at $p$ and $p_0$. At most $n$ informative Bernoulli observations occur, so the transcript laws differ in total variation by at most $n|p-p_0|$. Thus $\operatorname{Pr}_{p_0}(A_n)\leq\delta+n|p-p_0|$. Sending $p$ to $p_0$ and then $n$ to infinity bounds the probability of any finite nonzero output by $\delta$, contradicting the performance event's required probability $1-\delta$. The success event includes finite output; nontermination is not successful learning.

This is not a rare-state construction: $\min_i(q_p)_i\geq0.16$ and $\sigma_p^2\geq0.5696$. Every normalized true reward $Z$ satisfies $|Z_i|\leq2.5$, so $0.5+0.2Z$ lies in $[0,1]$ throughout the family. All improvements and regrets then scale by 0.2, while safety signs and correlation are preserved. The obstruction therefore has a bounded-reward realization and follows from the exact-safe answer boundary, not unbounded rewards or unsafe exploration.

<!-- pagebreak -->

## 7 Positive safety tolerance restores finite learnability in the family

Replace exact safety by $F_{\ell,p}(u)\geq-\eta$, for $\eta>0$. Near $p_0$ from below, write $A=-a_\ell(p)>0$, $B=a_h(p)>0$, $L=L_p$, where $a_r(p)=rc_p-\sqrt{1-r^2}\,r_c(p)$. Negative $u$ is dominated by the reference. For $u\in[0,1]$, the safety cap is $u\leq\eta/(LA)$, and regret is $\max\{LAu,LB(1-u)\}$. Therefore

$$
u_\eta^*=\min\left\{\frac{B}{A+B},\frac{\eta}{LA}\right\},\qquad
\mathcal R_{p,\eta}^*=\max\left\{\frac{LAB}{A+B},LB-\frac{B\eta}{A}\right\}.
$$

For every fixed $\eta>0$, the cap is eventually inactive as $p$ tends to $p_0$. The optimum converges to zero; exact safety's value discontinuity disappears. This is consistent with the strict feasibility margin supplied by the reference when $\eta$ is positive.

![Safety tolerance and the boundary discontinuity](figures/boundary_tolerance.png)

Figure 2. Population formulas for the three-state family, in bounded-reward units after the transformation $0.5+0.2Z$. At $p=0.5$ the exact-safe optimum is zero; its left limit is positive. Positive tolerances remove that jump. These are analytic curves, not learning runs.

A concrete fixed-sample learner shows more than continuity. Estimate $p$ from $N$ independent root transitions and set

$$
b_N=\sqrt{\frac{\log(2/\delta)}{2N}},\qquad
I=[\widehat p-b_N,\widehat p+b_N]\cap[0.4,0.6].
$$

Minimize $\sup_{p'\in I}H_{p'}(u)$ over $u\in[0,1]$, subject to $\inf_{p'\in I}F_{\ell,p'}(u)\geq-\eta$. If $I$ is empty, return the reference. This specifies a global interval problem; it does not assume the worst model is an interval endpoint. The endpoint equality for regret is valid for all $u\geq0$ in this one-dimensional family.

Proposition 5 (sufficient finite-sample guarantee). In normalized reward units, $K=5.2$ is a uniform Lipschitz constant for each $F_{j,p}(u)$ in $p$, and $M=0.7$ bounds the positive utilities. With probability at least $1-\delta$, the exact robust optimizer is $\eta$-safe and

$$
\mathcal R_p(\widehat u)-\mathcal R_{p,\eta}^*
\leq4K b_N+\frac{2MK b_N}{\eta+2K b_N}.
$$

In particular,

$$
N\geq\left\lceil\frac{2K^2(2+M/\eta)^2\log(2/\delta)}{\varepsilon^2}\right\rceil
$$

suffices for $\varepsilon$-optimality at the same $\eta$-safe optimum. The proof shrinks the true optimizer by $\eta/(\eta+2Kb_N)$, uses homogeneity to make it feasible throughout $I$, and transfers both candidate utilities and their benchmarks. A certified global objective error adds to the bound; feasibility needs its own certificate. This conservative sufficient rate is $O(\eta^{-2}\varepsilon^{-2}\log(1/\delta))$, uses only the unknown root row, and is not a general tabular or sample-optimal theorem. The construction instantiates standard confidence-set reasoning with a positive safety margin [5, 6].

<!-- pagebreak -->

## 8 Interpretation, prior scope, and limitations

The results separate three issues. Correlation establishes how proxy and true reward align under reference data. Feasible occupancy geometry determines which part of that alignment can inform a policy change. Statistical observation then determines whether the learner can distinguish the safe answers of nearby transition models. Conflating these issues can turn an attainability calculation into an unjustified deployment guarantee.

The attainability threshold is closely related to canonical reward geometry. STARC [3] identifies weighted-L2 minimal canonicalization as an orthogonal projection. Goodhart's Law in Reinforcement Learning [4] uses projected reward angles and a robust objective. Our analysis uses these established geometric tools while retaining the raw reference-weighted Pearson ambiguity set before projection. The distinction matters because normalizing after canonicalization generally changes that raw ambiguity set: the same raw correlation may admit strict robust improvement in one occupancy geometry and exclude it in another.

ORPO [1] contains the same zero-safety cone, and Max-Min [2] supplies $F_r$, a learning algorithm, statistical analysis, and the correlation-uncertain regret proposal. The exact price identity describes the additional restriction imposed by baseline safety on that interval objective while preserving its unrestricted comparator. The boundary family connects attainable safe directions to a discontinuous learning target. Its impossibility proof is a standard continuity argument related to pure exploration with multiple correct answers [7]. The positive $\eta$ guarantee likewise uses familiar strict-margin reasoning. The results concern the consequences of this specified ambiguity model, rather than new generic optimization or testing principles.

Existing numerical evidence checks the identities in known finite models. Four previously studied MDPs at $[\ell,h]=[0.1,0.9]$ all fall below their computed critical correlations. Their unrestricted and exact-safe regrets are:

| Known MDP | Critical correlation | Unrestricted regret | Exact-safe regret |
|---|---:|---:|---:|
| Balanced | 0.48524 | 0.19222 | 0.47198 |
| Weak action dynamics | 0.58142 | 0.23356 | 0.45851 |
| Rare visits | 0.16841 | 0.05625 | 0.67471 |
| Long horizon | 0.51983 | 0.19522 | 0.44038 |

These are normalized, full-policy, known-model optimization values. Independent numerical primal/dual bounds support the calculations; floating-point checks do not replace the proofs. They establish no neural-learning, UAV, GPU, or sample-efficiency advantage. The figures in this draft evaluate population formulas and introduce no new environmental observations.

The assumptions matter. The known-model threshold uses full support and the complete stationary class; restricted policy sets can require a tangent cone instead of a subspace. Reference-weighted moments are imposed on the reward ambiguity set, and correlation reliability is given rather than learned. Raw correlation depends on reward representation. Robust-value regret is a choice of guaranteed-performance compromise, not single-reward regret. The learning theorem's one-parameter family does not imply impossibility in all safe RL problems, and the positive theorem does not give a practical large-scale solver. Safety concerns expected return, not physical constraint satisfaction or safety during training.

The characterization links when robust improvement exists, its exact price under an interval compromise, and how its boundary can obstruct exact-safe learning. It provides a diagnostic for interpreting guarantees obtained from imperfect scores, while leaving practical estimation and large-scale policy optimization open.

<!-- pagebreak -->

## References

[1] Cassidy Laidlaw, Shivam Singhal, and Anca Dragan. Correlated Proxies: A New Definition and Improved Mitigation for Reward Hacking. ICLR, 2025. [Primary text](https://arxiv.org/html/2403.03185v4).

[2] Zixuan Liu, Xiaolin Sun, and Zizhan Zheng. Robust Optimization for Mitigating Reward Hacking with Correlated Proxies. ICLR, 2026. [Primary text](https://arxiv.org/html/2604.12086v1).

[3] Joar Skalse, Lucy Farnik, Sumeet Motwani, Erik Jenner, Adam Gleave, and Alessandro Abate. STARC: A General Framework for Quantifying Differences Between Reward Functions. ICLR, 2024. [Conference paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/20bd42d82998bc61732c00452228e814-Paper-Conference.pdf).

[4] Jacek Karwowski, Oliver Hayman, Xingjian Bai, Klaus Kiendlhofer, Charlie Griffin, and Joar Skalse. Goodhart's Law in Reinforcement Learning. ICLR, 2024. [Conference paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/6ad68a54eaa8f9bf6ac698b02ec05048-Paper-Conference.pdf).

[5] Sanae Amani, Christos Thrampoulidis, and Lin Yang. Safe Reinforcement Learning with Linear Function Approximation. ICML, 2021. [Conference paper](https://proceedings.mlr.press/v139/amani21a/amani21a.pdf).

[6] Romain Camilleri, Andrew Wagenmaker, Jamie Morgenstern, Lalit Jain, and Kevin Jamieson. Active Learning with Safety Constraints. NeurIPS, 2022. [Conference paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/d6929af3791b2cec21c136b573aa87f2-Paper-Conference.pdf).

[7] Remy Degenne and Wouter M. Koolen. Pure Exploration with Multiple Correct Answers. NeurIPS, 2019. [Conference paper](https://papers.neurips.cc/paper_files/paper/2019/file/60cb558c40e4f18479664069d9642d5a-Paper.pdf).

## Evidence record

The draft's theorem sources are `research_reset_2026-10-13/theory_safe_regret.md`, `boundary_learnability_theory.md`, and `eta_safe_learning_upper_bound.md`. The known-model table comes from `viability_probe_results.json`. Earlier artifacts remain unchanged. Figure 1 is a new rendering of an existing closed-form bandit example; Figure 2 renders the existing boundary formulas. Neither figure adds environment observations. The renderer records source hashes and page checks in `draft_validation.json`.

This is an internal manuscript draft for evaluating the contribution. It is not a conference-format submission, and theorem correctness does not by itself establish literature priority or venue competitiveness.

<!-- pagebreak -->

## Contribution comparison for research discussion

This page separates established ingredients from the conclusions to be evaluated. It is a research discussion aid, outside the eight-page main text.

**Attainability threshold.** ORPO [1, Theorem 5.1] already has the same zero-safety cone. STARC [3, Proposition 10] and Goodhart [4, Theorem 1 and Proposition 4] already supply projection and angular reward geometry. Theorem 1 here combines that geometry with the raw reference-weighted moment set and full-support feasibility to give an explicit necessary-and-sufficient threshold and its boundary ray. This is a short problem-specific specialization, not a new canonicalizer. Its importance depends on what the exact threshold explains about existing guarantees.

**Exact price of safety.** Max-Min [2, Equation 9 and Appendix I] already supplies the robust utility and proposes regret across uncertain correlations. The separate conclusion here is that a global safe interval-regret optimum reduces to the two endpoints, yielding $t_S=\max\{t_0,V_h-M_h^S\}$ with an unrestricted full-policy comparator. The reviewed cited propositions do not directly state this identity. Its proof is elementary; the question for contribution assessment is whether the identity provides a consequential decision characterization beyond a straightforward application of the existing setup.

**Boundary learning obstruction.** Pure exploration [7] already studies the need to distinguish nearby models with different correct answers. Theorem 4 realizes that obstruction in an explicit correlated-proxy MDP with a fixed raw proxy, no $q$ oracle, well-conditioned occupancies, and bounded true rewards after an affine transformation. The statistical continuity argument is established. The result does not exclude positive safety tolerance or favorable structural promises, nor does it apply to all safe RL.

**Defensible paper claim.** Under the specified correlated-proxy ambiguity model, the paper characterizes the attainability of robust baseline improvement, its exact cost in correlation-interval regret, and a transition-learning obstruction at its boundary. It does not introduce the reward-hacking definition, robust inner solution, projection method, or a superior neural learning algorithm.

**Decision still required.** Are the exact price identity and the connection to attainability and learnability sufficiently independent and important to justify a theory paper? The manuscript makes that question reviewable. Correctness checks alone cannot settle its answer, and the absence of an algorithmic performance win is not itself a refutation of the theory contribution. The next assessment should focus on this fixed claim, its closest prior statements, and the value of its assumptions.
