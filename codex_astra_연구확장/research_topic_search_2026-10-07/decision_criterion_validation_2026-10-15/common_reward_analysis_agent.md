# Common hidden reward regret and the limits of endpoint reduction

15 October 2026

The draft's robust-value regret and regret against an oracle for one common hidden reward are different decision criteria. Under exactly the draft's reward moments, raw correlation ambiguity, full occupancy class, and unrestricted benchmark, the common-reward criterion has an exact finite second-order cone formulation. However, the draft's endpoint optimization lemma and high-end safety-price identity do not transfer. A rational counterexample uses the draft's existing full-policy contextual bandit, without restricting the comparator to a candidate menu.

## Exact common reward criterion

Use the draft's notation \(\mathcal U=\{\mu\geq0:E\mu=b\}\), full-support reference occupancy \(q\), \(D=\operatorname{diag}(\sqrt q)\), and reference-centered, unit-variance proxy \(w\). Define

\[
m=D\mathbf1,\qquad v=Dw,\qquad
T=I-mm^T-vv^T,\qquad z_\mu=D^{-1}(\mu-q).
\]

The vectors \(m,v\) are orthonormal. Every occupancy displacement is orthogonal to \(m\). Write \(p_\mu=Tz_\mu\), so \(x_\mu=v^Tz_\mu=w^T\mu\) and \(y_\mu=\|p_\mu\|\). Assume the residual reward subspace has positive dimension, as is necessary for nonempty moment sets at \(0<r<1\).

At a fixed correlation, the regret for a common hidden reward is

\[
G_r(\mu)=\sup_{Z\in\mathcal Z_r}
\left\{\max_{\nu\in\mathcal U}\nu^TZ-\mu^TZ\right\}.
\]

Both the oracle and the returned policy are evaluated using the same \(Z\) inside each realization. Parameterize

\[
DZ=rv+\sqrt{1-r^2}\,u,
\qquad u\perp m,v,\qquad\|u\|=1.
\]

Taking the two suprema in either order gives the exact formula

\[
\boxed{
G_r(\mu)=\max_{\nu\in\mathcal U}
\left[r(x_\nu-x_\mu)
+\sqrt{1-r^2}\,\|p_\nu-p_\mu\|\right].
}
\]

The corresponding uncertain-correlation criterion is

\[
G(\mu)=\sup_{r\in[\ell,h]}G_r(\mu).
\]

For comparison, the draft's criterion at fixed correlation is

\[
V_r-F_r(\mu)=\max_{\nu\in\mathcal U}
\left[r(x_\nu-x_\mu)
+\sqrt{1-r^2}\,(\|p_\mu\|-\|p_\nu\|)\right].
\]

The difference of norms cannot be replaced by the norm of a difference. The triangle inequality implies \(G_r(\mu)\geq V_r-F_r(\mu)\), but equality need not hold, including at globally optimal decisions.

## Correlation maximization for one comparator

For \(A\in\mathbb R\), \(B\geq0\), define

\[
\phi_{\ell,h}(A,B)=\max_{r\in[\ell,h]}
\{Ar+B\sqrt{1-r^2}\}.
\]

If \(B>0\) and \(A>0\), the unconstrained maximizer is

\[
r_*={A\over\sqrt{A^2+B^2}},
\]

and the interval maximizer is its clipping to \([\ell,h]\). In particular, an interior maximizer gives \(\phi=\sqrt{A^2+B^2}\). If \(A\leq0\), the maximizer is \(\ell\). If \(B=0\), use \(h\) when \(A\geq0\) and \(\ell\) otherwise. Therefore

\[
G(\mu)=\max_{\nu\in\mathcal U}
\phi_{\ell,h}(x_\nu-x_\mu,\|p_\nu-p_\mu\|).
\]

The draft's domination argument has no corresponding implication here: the nonnegative norm \(\|p_\nu-p_\mu\|\) need not represent an improvement in the comparator's guaranteed utility coordinates.

## Full policy contextual bandit counterexample

Reuse the draft's two-context bandit. Contexts have probabilities \(1/2,1/2\); the first context has two actions and the second one action. Its entire policy class has

\[
q=(1/4,1/4,1/2),\quad
\mu(t)=(1/4+t/4,1/4-t/4,1/2),\quad -1\leq t\leq1.
\]

Set

\[
k=(1,-1,0)/\sqrt2,\quad
u=(1/2,1/2,-1/\sqrt2),\quad
v={3\over5}k+{4\over5}u,\quad w=D^{-1}v.
\]

The vectors \(m,k,u\) are orthonormal, \(z_t=(t/\sqrt2)k\), and the draft's attainability threshold is \(r_{\rm crit}=4/5\). The residual reward subspace is one dimensional. Its unit vector can be chosen as

\[
e={4\over5}k-{3\over5}u.
\]

Thus the complete ambiguity set at correlation \(r\) contains precisely the two normalized rewards

\[
DZ_\pm=rv\pm\sqrt{1-r^2}\,e.
\]

Their reference-relative policy returns are

\[
(\mu(t)-q)^TZ_\pm
={t\over\sqrt2}\left({3r\over5}
\pm{4\sqrt{1-r^2}\over5}\right).
\]

Choose the rational interval

\[
[\ell,h]=[5/13,4/5].
\]

Throughout this interval, the plus reward has nonnegative slope in \(t\), and the minus reward has nonpositive slope. Their unrestricted oracle policies are respectively \(t=1\) and \(t=-1\), with ties allowed at a zero slope. Consequently, for every policy in the full interval \([-1,1]\),

\[
G_r(t)={1\over\sqrt2}\max\left\{
(1-t)\left({3r\over5}+{4\sqrt{1-r^2}\over5}\right),
(1+t)\left({4\sqrt{1-r^2}\over5}-{3r\over5}\right)
\right\}.
\]

The first coefficient has its maximum 1 at the strictly interior correlation \(r=3/5\). The second coefficient decreases in \(r\) and has maximum \(33/65\) at \(\ell\). Thus

\[
G(t)={1\over\sqrt2}\max\{1-t,(33/65)(1+t)\}.
\]

The true interval minimax decision and value are

\[
t_G={16\over49},\qquad
g_0:=\min_tG(t)={33\over49\sqrt2}
\approx0.4762147710.
\]

Now optimize only the two correlation endpoints. Their positive-direction coefficients are \(63/65\) at \(\ell\) and \(24/25\) at \(h\); the larger is \(63/65\). Their negative-direction coefficients are \(33/65\) and 0. Hence the endpoint objective is

\[
H_G(t)={1\over\sqrt2}
\max\{(63/65)(1-t),(33/65)(1+t)\}.
\]

Its unique minimizer and optimal value are

\[
t_E={5\over16},\qquad
\min_tH_G(t)={693\over1040\sqrt2}
\approx0.4711778840.
\]

But at that endpoint minimizer,

\[
G(t_E)={11\over16\sqrt2}
\approx0.4861359121
>{33\over49\sqrt2}.
\]

Thus endpoint-only optimization has both a strictly smaller reported optimal value and a strictly suboptimal returned policy for common-reward regret. This is failure at a global endpoint minimizer, not merely an arbitrary-policy evaluation issue.

## Safety and the price identity

The reference-relative safety definition is unchanged: \(F_\ell(t)\geq0\). Since \(\ell<r_{\rm crit}\), its feasible set is exactly \(\mathcal S=\{t=0\}\). Therefore

\[
g_S:=\min_{t\in\mathcal S}G(t)={1\over\sqrt2}
\approx0.7071067812,
\]

whereas

\[
\min_{t\in\mathcal S}H_G(t)={63\over65\sqrt2}
<g_S.
\]

Even the unique safe global minimizer has a strictly interior worst correlation. The actual common-reward price of safety is

\[
g_S-g_0={16\over49\sqrt2}\approx0.2308920102.
\]

The original theorem is about the original criterion and remains unaffected. A mechanical transfer to \(g_S,g_0\), while retaining the draft's gap \(V_h-M_h^S\), is false: here \(h=r_{\rm crit}\), so \(V_h=M_h^S=0\), and the proposed right-hand side would be \(g_0<g_S\).

A more natural common-reward analogue also fails:

\[
\max\{g_0,\min_{\mu\in\mathcal S}G_h(\mu)\}
={24\over25\sqrt2}
<{1\over\sqrt2}=g_S.
\]

Even adding the low-end safe value to that maximum gives only \(63/(65\sqrt2)<g_S\). Thus neither two correlation endpoints nor a high-end common-reward safety penalty recover the interval common-reward optimum.

This particular interval gives a direct interpretive contrast. Because \(r\leq r_{\rm crit}\), the robust benchmark \(V_r\) is zero at every correlation; the reference has robust-value regret zero over the entire interval. It nevertheless has common-reward regret \(1/\sqrt2\). Zero loss in guaranteed performance does not imply small loss to the oracle for a realized reward.

## Exact finite conic formulation

Let \(\nu_1,\ldots,\nu_J\) be all vertices of the normalized occupancy polytope. Equivalently, enumerate all deterministic stationary policies and remove duplicate occupancies if desired. For fixed \(\mu\), the function maximized over \(\nu\) is convex in \(\nu\); a convex combination cannot exceed the maximum at its constituent vertices. Therefore these full-policy vertices give an exact finite representation, not an approximate candidate bank.

For \(0<\ell<h<1\),

\[
\phi_{\ell,h}(A,B)
=\min_{\lambda,\rho\geq0}
\left\{h\lambda-\ell\rho
+\sqrt{(A-\lambda+\rho)^2+B^2}\right\}.
\]

Proof: for \(B\geq0\), optimizing \(Ar+Bs\) over

\[
r^2+s^2\leq1,\qquad\ell\leq r\leq h
\]

has the same value as optimizing on the upper circular arc: the largest available \(s\) can always be chosen, and if \(B=0\) its value is irrelevant. Dualize only the two strip constraints with multipliers \(\lambda\) for \(r\leq h\) and \(\rho\) for \(r\geq\ell\). The disk's support is the displayed Euclidean norm. Slater's condition holds, giving equality and a dual optimizer. This argument also handles \(B=0\).

For each vertex define affine expressions

\[
A_j=w^T(\nu_j-\mu),\qquad
d_j=T D^{-1}(\nu_j-\mu).
\]

The unrestricted common-reward decision problem is exactly the SOCP

\[
\begin{aligned}
\min_{\mu,t,\lambda,\rho}\quad&t\\
\text{subject to}\quad&E\mu=b,\quad\mu\geq0,\quad t\geq0,\\
&\lambda_j,\rho_j\geq0\quad(j=1,\ldots,J),\\
&\left\|\begin{pmatrix}A_j-\lambda_j+\rho_j\\d_j\end{pmatrix}\right\|_2
\leq t-h\lambda_j+\ell\rho_j\quad(j=1,\ldots,J).
\end{aligned}
\]

Reference-relative safety adds the single SOC constraint

\[
\sqrt{1-\ell^2}\,
\|T D^{-1}(\mu-q)\|_2\leq\ell w^T\mu.
\]

For a singleton interval use directly
\(\sqrt{1-r^2}\|d_j\|_2\leq t-rA_j\).

The formulation is finite and exact, but the number of comparator vertices can grow exponentially with the number of states. The existence of this representation is not a polynomial-size formulation claim for arbitrary MDPs. A vertex enumeration or an independently justified oracle is needed for implementation.

## Scope of the finding

The counterexample is analytic, realizable, full support, and uses the entire stationary policy class for both decisions and unrestricted benchmarks. The reward moments and raw correlation interval are identical in the two compared criteria. No transition estimation, confidence intervals, neural training, or finite-policy approximation enters the discrepancy.

The manuscript already names its criterion correctly. The useful research question is whether the robust-value compromise is the intended scientific target, or whether realized-reward regret is required. The present derivation supplies a concrete distinction and a correct optimization route for the latter; it does not turn the existing endpoint theorem into a theorem for the latter.
