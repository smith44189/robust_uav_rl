# Existing three-state optimizer: a finite-sample validation certificate

2026-10-14 · Validation layer and positive control; not a new optimizer.

The continuous policy rule below is already implemented as `ci_minimax` in the frozen `eta_policy_learning_2026-10-13/eta_core.py`. The additions here are a Clopper–Pearson model confidence set, validation of a candidate bank, and an explicit certificate relative to the **full η-safe regret optimum**. No claim is made that splitting data or using this layer improves on that existing all-data baseline.

## 1. Model, units and sampling

Use the existing 3-state family: γ=.8, root transition Bernoulli(p), p∈[.4,.6], two absorbing states, and two actions only at state 1. The fixed raw proxy is (0,−1,+1,+1), the reference randomizes its two actions uniformly, and

\[
q_p=(.2,.4p,.4p,.8(1-p)).
\]

The learner knows this family and the raw proxy/reference policy. It receives root transition observations, not true p, q, or a true-reward oracle. Public correlation endpoints are ℓ=√(3/8) and h=.9. This is not a certificate for arbitrary 3-state MDPs.

Policies are signed action balances u∈[−1,1]. Negative u has negative utility at every correlation in the interval and is dominated by the reference, so the full safe-regret optimum can be sought in [0,1]. Candidate banks contain at most8 values in [0,1], optionally chosen using independent training data. A fresh validation set contains n Bernoulli(p) draws, with n fixed before seeing them (it may depend on training). Let K be its success count.

Default module units are standardized-reward improvement/regret, so η=.003 means normalized η. The optional `reward_scale=.2` uses bounded true rewards .5+.2Z; η and ε must then be supplied in those same bounded units.

## 2. One model confidence set covers every candidate

For confidence error δ, use the equal-tail Clopper–Pearson interval

\[
L_K=\begin{cases}0&K=0,\\
\operatorname{Beta}^{-1}(\delta/2;K,n-K+1)&K>0,
\end{cases}
\]
\[
U_K=\begin{cases}1&K=n,\\
\operatorname{Beta}^{-1}(1-\delta/2;K+1,n-K)&K<n.
\end{cases}
\]

Intersect it with [.4,.6] to obtain I=[pL,pU]. Binomial-tail inversion guarantees Pp{p∈I}≥1−δ. If the intersection is empty, the implementation returns the structurally safe reference and reports that no performance certificate was obtained.

This is a model confidence set, not a pointwise interval for a validation-selected policy. On its coverage event, all the following bounds hold **simultaneously for every u∈[0,1]**. No candidate-count union penalty or separate validation split per candidate is needed. Conditional independence from training makes the fixed-n coverage statement straightforward. In fact, selecting a continuous u after seeing this same confidence set is also legitimate, because the bounds are uniform over u. This does not justify choosing n by optional stopping without correction, repeatedly trying new unaccounted confidence levels, or exporting the result to a misspecified family.

For multiple fixed validation checkpoints, allocate δ across them or use a confidence sequence. The fixed-n interval is not automatically anytime-valid. A Bayesian beta credible interval or Jeffreys interval is not substituted for this exact-coverage statement. The statistical construction is classical [Clopper and Pearson, 1934](https://www.barestatistics.nl/uploads/1/1/7/9/11797954/clopper__pearson_1934.pdf).

The implementation uses floating-point beta quantiles with a declared outward guard; this is a statistically exact construction, not a machine-verified interval-arithmetic proof. Independent binomial-tail and coverage calculations check the implementation.

## 3. Exact interval safety and full-regret upper bound

Let D(p)=1−.8(1−p)² and

\[
x(p)=\sqrt{.8}\,p/\sqrt{D(p)},\qquad
y(p)=\sqrt{.8p-x(p)^2},
\]
\[
a(p)=\ell x(p)-\sqrt{1-\ell^2}y(p),\qquad
b(p)=h x(p)-\sqrt{1-h^2}y(p).
\]

The earlier proof establishes that a(p),b(p) are strictly increasing on [.4,.6], with b(p)>0. These functions include the change in q(p) and raw-proxy normalization. They are not computed with a frozen estimated q.

For u≥0 the worst correlation is ℓ. The full comparator and full correlation-interval regret simplify exactly to

\[
F_{min}(p,u)=u a(p),\qquad
\mathcal R_p(u)=\max\{[-a(p)]_+u,\ b(p)(1-u)\}.
\]

When a≥0, the low-endpoint deficit is a(1−u), dominated by b(1−u); when a<0, the low comparator is the reference and its deficit is −au. Thus this formula covers both sides of the critical point.

Define dH=[−a(pL)]+ and bH=b(pU). For every p∈I,

\[
\boxed{F_{min}(p,u)\ge u a(p_L),\qquad
\mathcal R_p(u)\le U_I(u):=\max\{d_Hu,b_H(1-u)\}.}
\]

Both are exact worst-case bounds over I, although the two terms in the regret maximum can attain their maxima at different endpoints.

Validate every bank candidate with u a(pL)≥−η. Among certified candidates, select one minimizing UI(u); if none is certified, return the reference. **The largest certified u is not always best:** even if u=1 is safe, the regret-balancing point bH/(bH+dH) can be smaller and have lower regret.

For continuous selection, the existing interval-minimax rule is

\[
\widehat u=\begin{cases}
1,&d_H=0,\\
\min\{b_H/(b_H+d_H),\eta/d_H,1\},&d_H>0.
\end{cases}
\]

The program applies a tiny downward numerical guard to this continuous action. The robust objective and safety guarantee are unchanged in substance; this is not presented as a new algorithm.

## 4. A certificate against the full η-safe optimum

For d≥0,b>0, the exact full η-safe optimal regret is

\[
G_\eta(d,b)=\begin{cases}
0,&d=0,\\
\max\{db/(d+b),\ b(1-\eta/d)_+\},&d>0.
\end{cases}
\]

Both terms are nondecreasing in d and b. With dL=[−a(pU)]+ and bL=b(pL),

\[
\boxed{L_I:=G_\eta(d_L,b_L)\le\mathcal R_\eta^*(p)
\quad\text{for every }p\in I.}
\]

Hence any selected certified candidate has a data-dependent full-optimum gap certificate

\[
\boxed{\mathcal R_p(\widehat u)-\mathcal R_\eta^*(p)
\le U_I(\widehat u)-L_I.}
\]

The reference is included in the full comparator and policy optimum. This does not compare only with the best member of the finite bank. If the displayed bound exceeds a requested ε, the correct output is **safety only / no ε-certificate**, not a claim that the candidate is ε-optimal.

The benchmark lower bound uses a rectangular relaxation of (d(p),b(p)); these quantities are oppositely monotone in p, so LI need not be the exact minimum of the true optimum over I. Its direction is valid and its potential conservatism is explicit.

## 5. Standard sample-complexity interpretation

For the continuous interval optimizer, let w=pU−pL. The previous L=5.2 uniform utility Lipschitz bound and M=.7 action-Lipschitz bound imply

\[
\mathcal R_p(\widehat u)-\mathcal R_\eta^*(p)
\le 2Lw+\frac{MLw}{\eta+Lw}
\le L(2+M/\eta)w.
\]

Indeed, shrink a true η-safe optimum by λ=η/(η+Lw). Linearity in nonnegative u makes it feasible for every p′∈I. The action shrink changes regret by at most M(1−λ), and taking the worst model in I changes regret by at most2Lw, including the comparator change. This is the already-known robust interval argument. It has the same η⁻²ε⁻² sufficient sampling dependence as the previous confidence-set method; it does not defeat the existing normal-family lower bound. A finite bank additionally needs adequate candidate coverage or a sufficiently small observed UI−LI certificate.

## 6. Interface and intended interpretation

`certify_bank(K,n,candidates_u,eta=.003,delta=.05,epsilon=None,reward_scale=1)` returns the CP model interval, candidate safety lower bounds, full-regret upper bounds, a full-optimum lower bound, and the selected policy's gap upper bound.

`certify_continuous(...)` exposes the existing continuous interval-minimax optimizer with the same certificates. The frozen all-data `ci_minimax` remains a strong comparator. No performance advantage from sample splitting or CP rather than Hoeffding is claimed.

Independent verification checks binomial coverage by summing exact probability masses, interval formulas, full continuum regret against the actual one-dimensional policy class, bank/continuous choices, scale consistency, numerical edge cases, and frozen source hashes. These are deterministic calculations; no new root observations or trajectories are generated.
