# Orientation uncertainty: stationary-policy lower bound for the same safe-regret objective

2026-10-14 · New proof supplement. Earlier artifacts are unchanged.

## Statement and scope

Consider the fixed 2-state, 2-action orientation family defined below. A learner knows the family, the proxy, the reference policy and its common occupancy, but does not know the transition parameter θ. It may adaptively query any state-action transition row. After sampling, it returns an arbitrary stationary stochastic policy π; its output itself may be randomized.

Let F be the normalized worst correlated-reward improvement over the reference, let

\[
\mathcal R_\theta(\pi)=\sup_{r\in[\ell,h]}
\{V_r(\theta)-F_{r,\theta}(\pi)\},\qquad
V_r(\theta)=\max_{\pi'}F_{r,\theta}(\pi'),
\]

and let R*η(θ) minimize this **full-policy, full-correlation-interval robust-value regret** subject to Fℓ,θ(π)≥−η. This is the same objective as the earlier maximum-safe-ray upper bound; it is not fixed-gain performance, and it is not regret evaluated against a single common hidden reward.

Suppose, uniformly over θ∈[−.1,.1], the learner stops almost surely and satisfies

\[
\Pr_\theta\{F_{\ell,\theta}(\widehat\pi)\ge-\eta,
\quad \mathcal R_\theta(\widehat\pi)
\le\mathcal R^*_\eta(\theta)+\varepsilon\}\ge1-\delta.
\]

For 0<η≤1/160000, 0<ε≤1/20 and 0<δ<1/2, define θ±=±40√η. **At each of these two models**, the expected total number N of generative transition samples obeys

\[
\boxed{\mathbb E_{\theta_\pm}N
\ \ge\ \frac{\operatorname{kl}(1-\delta,\delta)}{80000\eta}.}
\]

For fixed ε and 0<δ≤1/4, this is Ω(η⁻¹ log(1/δ)). The proof separates the successful outputs of **all stationary stochastic policies**, including policies not produced by the proposed maximum-ray estimator. It explicitly uses each policy's actual occupancy in each model.

This is a structured-family result. The hard parameters depend on η. It does not assert the same lower bound at every fixed θ, optimal dependence on ε, an algorithmic advantage over other efficient estimators, or novelty of the change-of-measure principle. Deployment-time hidden mixtures of stationary policies and general history-dependent deployment policies are not included in the output class of this proof.

## 1. The valid MDP family

Set γ=4/5, ρ=(1/2,1/2), and q=(1/4,1/4,1/4,1/4). Coordinates are (state 0/action 0, state 0/action 1, state 1/action 0, state 1/action 1). Define orthonormal vectors

\[
g=(1,1,-1,-1)/2,\quad b=(1,-1,1,-1)/2,\quad
k=(1,-1,-1,1)/2,
\]
\[
n=(-17g+4b)/\sqrt{305},\quad m=(4g+17b)/\sqrt{305},
\quad v=(n+m)/\sqrt2,\quad e=(m-n)/\sqrt2.
\]

The known standardized proxy is w=2v. It has q-mean zero and q-variance one. Let C be the state-indicator matrix, let P0(next state 1)=(.2,.4,.6,.8), and set E0=C−γP0ᵀ. Define

\[
R_\theta=I+(\cos\theta-1)(ee^T+kk^T)
 +\sin\theta(ke^T-ek^T),\quad
E_\theta=E_0R_\theta,\quad
P_\theta^T=(C-E_\theta)/\gamma.
\]

Rθ fixes the all-ones direction and v. For |θ|≤.1, Pθ is stochastic with all entries in [.1,.9]. Indeed, each E0 row has squared norm 66/125<γ², and ||Rθ−Rθ′||op≤|θ−θ′|, so every transition coordinate is 1-Lipschitz in θ. Moreover Eθq=(1−γ)ρ. Thus the uniform-action reference has the **same known full-support occupancy q in every model**; knowing q does not identify θ.

Let uθ=Rθᵀm and kθ=Rθᵀk. Every true feasible occupancy μ has

\[
z=2(\mu-q)=\alpha u_\theta+\beta k_\theta.
\]

The attainable proxy fraction is constantly c=1/√2. Use ℓ=c and h=.9. Then

\[
F_{\ell,\theta}(\pi)
=\frac{\alpha-\sqrt{\alpha^2+2\beta^2}}2,
\qquad
F_{h,\theta}(\pi)
=\frac{h\alpha}{\sqrt2}
-\sqrt{1-h^2}\sqrt{\alpha^2/2+\beta^2}.
\]

Since μ is a probability vector, ||z||²≤3. η-safety implies α≥−η and β²≤2η(α+η). In particular, for η≤10⁻⁴,

\[
\boxed{|\beta|\le2\sqrt\eta.}\tag{1}
\]

If η-safety is instead defined by F_r≥−η for every r∈[ℓ,h], the same theorem and optimum apply. A policy with α<0 is dominated at every r by the exact-safe reference and cannot improve the optimum. For α≥0, F_r is nondecreasing in r, so its worst value is F_ℓ. Moreover the near-optimal outputs relevant below have F_h>0 and hence α>0. This avoids assuming that F_ℓ alone controls every r for arbitrary negative-gain policies.

## 2. Full-regret near-optimality forces a nontrivial policy

The exact-safe policies lie on the nonnegative ray z=t uθ. Its maximum feasible length t0=.5/(−uθ,4) lies in [5/7,1]; coordinate 4 is the active facet throughout this interval. The high-endpoint utility on this ray is a_h t, with

\[
a_h=(.9-\sqrt{.19})/\sqrt2\in(.32,.4).
\]

Write M0=a_h t0, so M0≥8/35. The maximum exact-safe ray is Pareto efficient for increasing x and decreasing y. Its full continuum regret is Vh−M0: a comparator difference A r+B√(1−r²) is monotone when A,B have opposite signs, is nonpositive when both are nonpositive, and cannot have both positive because that would dominate the ray. The low-endpoint deficit is zero. These observations also establish exact-safe optimality, since every shorter safe-ray policy has smaller high utility.

Therefore R*η≤Vh−M0. Any ε-near-optimal output has

\[
F_h\ge M_0-\varepsilon\ge8/35-1/20=5/28>0.
\]

Positive Fh implies α>0, and Fh≤a_hα<.4α. Consequently

\[
\boxed{\alpha\ge25/56>11/25.}\tag{2}
\]

No computation or estimate of Vh or R*η is supplied to the learner. Their elimination above is an analysis of the success criterion only.

## 3. A policy-only statistic that detects the orientation

For a stationary policy define ai=2π(action 1|state i)−1. Write the actual state marginal as (d0,d1), and the coordinates of z in the (g,b,k) basis as (Gz,Bz,Kz). Directly from μ(s,a)=dsπ(a|s),

\[
G_z=d_0-d_1,\quad B_z=-d_0a_0-d_1a_1,
\quad K_z=-d_0a_0+d_1a_1,
\]
\[
a_0=-\frac{B_z+K_z}{1+G_z},\qquad
a_1=-\frac{B_z-K_z}{1-G_z}.
\]

All transition probabilities lie in [.1,.9], so di∈[9/50,41/50], |Gz|≤16/25, |Bz|,|Kz|≤1, and 1−Gz²≥369/625.

Write uθ=(Gθ,Bθ,−Jθ) in this basis, where

\[
G_\theta=\frac{-13+21\cos\theta}{2\sqrt{305}},\quad
B_\theta=\frac{21+13\cos\theta}{2\sqrt{305}},\quad
J_\theta=\frac{\sin\theta}{\sqrt2}.
\]

For |θ|≤.1, Bθ≥.96 and |Jθ|≤.08. The unit normal nθ=Rθᵀn has component bounds (1,.25,.1). Define

\[
L_\theta(a)=B_\theta(a_0-a_1)+J_\theta(a_0+a_1)
-2G_\theta a_0a_1.
\]

Substitution gives the exact algebraic identity

\[
L_\theta(a)=-\frac{2}{1-G_z^2}
\left[(u_\theta\mathbin\times z)_g
+K_z(u_\theta\mathbin\times z)_b
+B_z(u_\theta\mathbin\times z)_k\right].
\]

The cross product is taken in the orthonormal (g,b,k) coordinates. Since z=αuθ+βkθ, its magnitude and components are those of ±βnθ. Hence

\[
|L_\theta(a)|\le
\frac{2(1+.25+.1)}{369/625}|\beta|<5|\beta|
\le10\sqrt\eta.\tag{3}
\]

This controls **the same policy parameters** a0,a1, even though the two models give them different occupancies.

Next, Bz±Kz≥α(Bθ∓Jθ)−√2|β|. From (1), (2), and η≤10⁻⁴, each is strictly greater than

\[
(.44)(.88)-.03=.3572>.35.
\]

The denominators 1±Gz are at most1.64. Thus every successful policy satisfies a0,a1<−35/164<−1/5, and

\[
\boxed{a_0+a_1\le-2/5.}\tag{4}
\]

## 4. Disjoint successful output sets

Let t=40√η≤.1. Gθ and Bθ are even; Jθ is odd. Also Jt≥(2/3)t for t∈[0,.1]. Define the common output statistic

\[
D(a)=B_t(a_0-a_1)-2G_t a_0a_1.
\]

If a policy succeeds at θ+=t, (3) and (4) yield

\[
D=L_t-J_t(a_0+a_1)
\ge-10\sqrt\eta+(2/5)(2/3)40\sqrt\eta
=\tfrac23\sqrt\eta>0.
\]

If it succeeds at θ−=−t, the analogous calculation gives D≤−(2/3)√η<0. The successful stationary-policy output sets are therefore disjoint. This argument never assumes the output is a ray policy, an estimated-model policy, or a member of a finite menu.

## 5. Adaptive change of measure

Each query is a Bernoulli transition from one of four rows. For either ordered pair of models,

\[
\operatorname{kl}(P_{\theta_+}(1|s,a),P_{\theta_-}(1|s,a))
\le\frac{(80\sqrt\eta)^2}{.1(.9)}
<80000\eta.
\]

The standard adaptive change-of-measure inequality applied to the output event {D>0} gives

\[
\sum_{s,a}\mathbb E_{\theta_+}N_{sa}
\operatorname{kl}(P_{\theta_+}^{sa},P_{\theta_-}^{sa})
\ge\operatorname{kl}(1-\delta,\delta).
\]

Interchanging the models and using {D<0} gives the other direction. This proves the displayed lower bound. Infinite expected sample size already satisfies it. For δ≤1/4, kl(1−δ,δ)≥(1/4)log(1/δ).

The sequential inequality is standard, e.g. [Kaufmann, Cappé and Garivier, JMLR 2016, Lemma 1](https://www.jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf). The work here is the concrete deployed-policy answer-set separation. If safety and near-optimality have separate failure allowances δs and δp, their intersection has failure at most δs+δp; replace δ by that sum when it is below1/2. Equal separate error δ therefore leads to kl(1−2δ,2δ), not kl(1−δ,δ).

## 6. Bounded rewards and comparison with the existing upper bound

Because q=.25, every q-standardized admissible true reward Z satisfies |Zi|≤2. The affine map Rreal=.5+sZ with s=.2 puts every reward in [.1,.9]⊂[0,1], preserves correlation, and scales improvement and regret by s. We retain this declared common mean/variance class; this is not a claim about an unconstrained arbitrary [0,1] reward class.

In bounded units, the theorem becomes

\[
0<\eta_{real}\le1/800000,\quad
0<\varepsilon_{real}\le1/100,\qquad
\boxed{\mathbb E N\ge
\frac{\operatorname{kl}(1-\delta,\delta)}{400000\eta_{real}}.}
\]

The earlier max-ray upper bound attains O((s/ηreal+s²/εreal²)log(1/δ)) total queries when ηreal≤εreal²/(16s). Combining that upper bound with this lower bound gives matching **η dependence for fixed ε** in the common small-η regime. It does not establish jointly optimal dependence on η and ε or sharp constants.

For the current experiment's bounded ε=.005, this lower proof covers bounded η≤1.25×10⁻⁶. Its η=10⁻⁶ setting is inside this explicit range; η=2×10⁻⁶ and3×10⁻⁶ remain upper-bound experiments outside this conservative lower-constant range. No old fixed-gain experiment is relabeled as a full-regret experiment.

## 7. Exact-safety corollary

There is no learner that is uniformly jointly δ-correct for η=0, ε≤1/20, δ<1/2 and stops almost surely at θ=0. Let G0 be the set of stationary-policy outputs that are exact-safe and ε-near-optimal at θ=0. Every policy in G0 has L0=0 and a0+a1≤−2/5. For 0<|θ|≤.1,

\[
L_\theta=(B_\theta-B_0)(a_0-a_1)
-2(G_\theta-G_0)a_0a_1+J_\theta(a_0+a_1).
\]

The absolute value of the even part is at most
(34/√305)(1−cosθ)<θ². The odd part has magnitude at least4|θ|/15, so Lθ≠0. Exact safety in model θ requires βθ=0 and hence Lθ=0. Thus every output in G0 is unsafe in every sufficiently close nonzero model.

For each finite n, the event {N≤n, output∈G0} has probability at most δ in the neighboring model. Its probability is continuous at θ=0: couple at most n adaptive row samples, each with transition total-variation distance at most |θ|. Passing θ→0 and then n→∞ shows P0(output∈G0,N<∞)≤δ, contradicting its required probability at least1−δ. This uses the familiar exact-boundary learnability obstruction; it is not a new general impossibility principle.

## Verification and contribution boundary

The accompanying independent script constructs P directly, solves actual policy occupancies, checks the rational algebra, checks all constants, and evaluates deterministic policy meshes plus near-ray deployed policies. It generates no environment samples and does not import producer code. Numerical checks support the calculations; the continuum and adaptive-sampling claims rest on the analytic proof above.

The outcome is a proved structured-model η⁻¹ lower bound, paired with an existing same-objective upper bound. The exponent's publication novelty is not established by this document. Extending the normal-versus-orientation classification to broader perturbation classes, or developing a learning result beyond this known one-parameter family, remains a separate research requirement.
