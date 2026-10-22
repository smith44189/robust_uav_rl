# Exact tradeoff between robust value regret and common reward regret

19 October 2026

The separation is not confined to an exactly computed robust-value optimum. In the fixed bandit below, every policy whose robust-value regret is within any fixed factor less than two of its optimum has an unbounded common-reward regret ratio along the same shrinking correlation intervals. An exact frontier identifies the approximation threshold and the absolute-error limitation.

## Fixed model and complete policy class

There are two equiprobable contexts. Both actions at the first context self-loop, and the sole action at the second context self-loops. Use any fixed discount in (0,1), for example 1/2. Normalized occupancies of all stationary randomized policies are

\[
q=(1/4,1/4,1/2),\qquad
\mu(t)=(1/4+t/4,1/4-t/4,1/2),\quad -1\le t\le1.
\]

Let D=diag(sqrt(q)), m=sqrt(q), k=(1,-1,0)/sqrt(2), and u=(1/2,1/2,-1/sqrt(2)). These three vectors are orthonormal. Fix v=(3k+4u)/5, w=D^{-1}v, and e=(4k-3u)/5. The raw proxy w, reference q, transitions, and tolerance η=1/100 remain fixed throughout. The complete raw-moment reward set at correlation r consists of

\[
Z_\pm(r)=D^{-1}(rv\pm\sqrt{1-r^2}e).
\]

These rewards have q-mean zero, q-variance one, and q-correlation r with w. Their returns relative to q are t s_±(r), with

\[
s_\pm(r)=\frac{3r\pm4\sqrt{1-r^2}}{5\sqrt2}.
\]

All candidate and comparator policies range over [-1,1]. Only the deployed candidate is safety constrained. An oracle for one realized slope s has value |s|, so its regret is |s|-ts.

## Interval family and reduction

For 0<a≤1/100 define

\[
\ell_a=\frac{4\sqrt{1-a^2}-3a}{5},\quad
h_a=\frac{4\sqrt{1-a^2}+3a}{5},\quad
P_a=\frac{24\sqrt{1-a^2}+7a}{25}.
\]

Write P=P_a below. Direct completion of the squared roots gives s_-(ℓ_a)=-a/sqrt(2) and s_-(h_a)=a/sqrt(2). The minus slope increases with r. Since ℓ_a>3/5, the plus slope decreases with r and its maximum is P/sqrt(2) at ℓ_a. Furthermore P>3a. The full-interval objectives on t≥0 are therefore

\[
\mathcal R_a(t)=\frac a{\sqrt2}\max\{t,1-t\},\qquad
G_a(t)=\frac1{\sqrt2}\max\{P(1-t),a(1+t)\}.
\tag{1}
\]

To derive the first expression, F_r(t)=t s_-(r) and V_r=max(0,s_-(r)). The worst gap for negative s_- occurs at ℓ_a; for positive s_- it occurs at h_a. To derive the second, maximize |s|-ts using the largest positive and most negative attainable slopes. Holes in the attainable scalar-slope set do not affect this maximum.

For t<0, the high endpoint alone gives

\[
\mathcal R_a(t)\ge V_{h_a}-F_{h_a}(t)
>a/\sqrt2,
\tag{2}
\]

because V_h=a/sqrt(2)>0 and F_h(t)=t s_+(h)<0. It follows that the global R optimum is unique at t_R=1/2, with R_a^*=a/(2sqrt(2)). Also G_a(t)≥P(1-t)/sqrt(2)>P/sqrt(2) for negative t; such a policy cannot improve the optimum of G under any constraint already permitting t=1/2.

All t∈[0,1] are safe: C_a(t)=a t/sqrt(2)<η. Consequently the safe-class R optimum and G optimum equal their unrestricted optima. Safety does not shrink the relevant decision interval, but it is a genuine positive-tolerance constraint on the full policy class; large negative policies are unsafe.

## The exact approximation frontier

For k≥1 put

\[
\mathcal A_{a,k}=\{t\in[-1,1]:C_a(t)\le\eta,
\ \mathcal R_a(t)\le k\mathcal R_a^*\},\qquad
\Psi_a(k)=\min_{t\in\mathcal A_{a,k}}G_a(t).
\]

**Theorem.** Define

\[
t_G=\frac{P-a}{P+a},\quad
g_a^*=\frac{\sqrt2 Pa}{P+a},\quad
k_c=2t_G=\frac{2(P-a)}{P+a}\in(1,2).
\]

For every k≥1,

\[
\Psi_a(k)=
\begin{cases}
P(1-k/2)/\sqrt2,&1\le k\le k_c,\\
g_a^*,&k\ge k_c.
\end{cases}
\tag{3}
\]

A frontier minimizer is t_k=min(k/2,t_G). In the first range, every admissible approximate R optimizer obeys

\[
\frac{G_a(t)}{g_a^*}\ge
\frac{(2-k)(P+a)}{4a}.
\tag{4}
\]

**Proof.** For 1≤k<2, (2) excludes t<0. Equation (1) gives precisely 1-k/2≤t≤k/2, which is automatically safe. The two branches of G intersect at t_G>1/2. G decreases up to t_G and increases afterwards. Therefore the smallest G in that interval is attained at min(k/2,t_G), yielding (3). For k≥2, t_G is feasible because R_a(t_G)/R_a^*=2t_G<2. No policy can beat the unconstrained G optimum, so the second branch applies. Division by g_a^* gives (4). ∎

For each fixed k∈[1,2), k≤k_c eventually as a decreases. Hence, uniformly over all k-approximate R solutions,

\[
\inf_{t\in\mathcal A_{a,k}}\frac{G_a(t)}{g_a^*}\longrightarrow\infty,
\qquad
\Psi_a(k)-g_a^*\longrightarrow
\frac{12(2-k)}{25\sqrt2}>0.
\tag{5}
\]

This extends the earlier k=1 ratio family. It is an impossibility of transferring an R approximation guarantee to a uniform G approximation guarantee, even in a known model and at a fixed positive safety tolerance. It is not computational hardness: G is trivial to optimize in this bandit.

## Additive error and a useful comparison policy

If an optimizer promises R≤R*+δ, substitute k=1+2sqrt(2)δ/a. The smallest additive relaxation that admits the G optimum is

\[
\delta_c=\frac{a(P-3a)}{2\sqrt2(P+a)}.
\tag{6}
\]

Thus the universal bad-policy conclusion requires additive precision proportional to a. For any fixed δ>0, eventually δ≥δ_c, and a δ-accurate R guarantee permits the G optimum. An unbounded-ratio claim for every fixed absolute optimization tolerance would be false.

The proxy-maximizing policy t=1 is safe in this family. It has R_a(1)=2R_a^*, but

\[
\frac{G_a(1)}{g_a^*}=1+\frac aP\longrightarrow1.
\tag{7}
\]

This simple contrast explains the tradeoff: tightening the robust-value compromise toward its own optimum can exclude policies that are nearly optimal for common-reward regret. It does not establish that proxy maximization is safe in general MDPs.

At a=.01: R*=.003535534, k_c≈1.958879550, G(t_R)≈.340384233, g*≈.013996753. Every 1.5-approximate R policy has G/g*≥12.159399985 and G≥.170192117. The safe proxy maximizer has G/g*≈1.010387.

## Scope and review status

Only the correlation interval changes, with width 6a/5 tending to zero around the fixed threshold 4/5. The positive benchmark V_h=a/sqrt(2) and the best common regret also tend to zero; absolute loss remains bounded. There is no fixed-width, high-dimensional, or real-task separation here. The exact frontier follows from two affine branches. Its importance is the complete approximate-solution quantifier and a realizable raw-Pearson construction; novelty relative to decision theory is a separate question.

The proof was rederived in this work session and checked by a separately implemented verifier, including full occupancy LPs. This is same-agent review and computational cross-checking, not an independent human or independent-agent mathematical review.
