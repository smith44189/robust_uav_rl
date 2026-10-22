# Reduction to conic optimization, shadow prices, and a genuinely two-parameter test family

2026-10-15. Publication-scope audit. This note changes no previous result. Its computations are deterministic population calculations, not new sampling or learning experiments.

## 1. Fixed-model full regret is a conic problem

Fix a discounted finite MDP, reference occupancy q>0, standardized proxy w, and 0<ell<h<1. Write D=diag(sqrt(q)), v=Dw, E for the occupancy flow matrix and b_flow for its right-hand side. For a feasible normalized occupancy mu, define

\[
 z=D^{-1}(\mu-q),\quad x=v^Tz=w^T(\mu-q),\quad
 y=\|(I-vv^T)z\|,\quad F_r=r x-\sqrt{1-r^2}y.
\]

Each benchmark V_r=max_mu F_r is an SOCP. After obtaining V_ell and V_h, solve

\[
 \min_{\mu,y,t}\ t
\]
\[
 E\mu=b_{flow},\quad \mu\ge0,\quad
 y\ge\|(I-vv^T)D^{-1}(\mu-q)\|,
\]
\[
 t\ge V_j-jx+\sqrt{1-j^2}y\quad(j=\ell,h),
 \qquad \ell x-\sqrt{1-\ell^2}y\ge-\eta.
\]

This program has the same optimum and an optimal stationary policy for the **full correlation interval and full eta-safe regret problem**, not merely an endpoint surrogate. The reasons are:

1. At an optimum y equals the actual norm: decreasing excess y improves both endpoint deficits and safety.
2. A point with x<0 is strictly dominated by the reference (x,y)=(0,0), which improves both endpoint values and is feasible. Thus every optimal point has x>=0. For such a point F_r is nondecreasing on [ell,h], so lower-endpoint safety implies full-interval safety.
3. The endpoint objective strictly improves under Pareto improvement of (x maximized,y minimized); safety is preserved by that improvement. An optimizer is therefore Pareto efficient. For a competing point put Delta_x=x_alt-x and Delta_y=y_alt-y. Its value difference is `r Delta_x-sqrt(1-r^2)Delta_y`, with derivative `Delta_x+r Delta_y/sqrt(1-r^2)`. If both deltas are nonnegative, the difference is nondecreasing; if both are nonpositive, it is nonincreasing. If Delta_x<=0 and Delta_y>=0, the competing point is dominated and its difference is nonpositive. If Delta_x>=0 and Delta_y<=0 with at least one strict, it would dominate the candidate and is excluded by Pareto efficiency. Equality cases obey the same weak inequalities. Hence the largest nonnegative comparator deficit occurs at an endpoint. Taking the full comparator maximum proves the exact continuum reduction at the optimizer.

This is an optimizer-level statement. It does **not** say that every arbitrary candidate's continuum regret equals its endpoint regret. Both benchmark SOCPs and the final SOCP must be solved with controlled error for a certified implementation. A nominal optimizer deployed in another confidence-set model need not remain Pareto efficient there. Consequently this reduction does not authorize replacing the existing 129-point correlation grid plus its valid between-grid error control when certifying arbitrary actually deployed policies over a model-confidence set.

For eta>0, q gives strict safety slack. Its positive coordinates permit a standard relative-interior Slater construction: choose norm epigraph y>0 sufficiently small, and t sufficiently large. Thus standard conic duality applies. The fixed-model optimization is not, by itself, a newly discovered difficult learning problem.

## 2. The relevant rate is a shadow-price calculation

Let W_M(eta)=R_eta^*(M), with the model M held fixed. Denote the nonnegative multiplier of `-F_ell-eta<=0` by lambda_M(eta). Where W is differentiable, standard convex sensitivity gives

\[
 W_M'(\eta)=-\lambda_M(\eta).
\]

At nonsmooth values, the corresponding dual solutions give subgradients. This is the usual perturbation result in [Boyd and Vandenberghe, Section 5.6](https://stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf). A multiplier at one tolerance gives a supporting-line bound, not automatically a finite-step upper bound. On an interval with an integrable derivative,

\[
 W_M(\eta-d)-W_M(\eta)
 =\int_{\eta-d}^{\eta}\lambda_M(t)\,dt.
\]

A uniform bound on multipliers over that interval gives an upper bound on tightening cost. Without such a bound, a single computed dual multiplier cannot replace the earlier global proof.

The previous statistical results have the standard structure

\[
 \text{regret error}\ \lesssim\
 \text{objective/comparator error}
 +\text{constraint-error modulus}\times\text{constraint perturbation}.
\]

The explicit MDP geometry determines the two factors. Generic KKT calculus does not itself establish uniform actual-policy deployment, moving q/proxy normalization, or statistical separation of all policy-output success sets. Once those ingredients are proved, however, the amplification principle is standard.

There are two different claims here. Dual supporting-line/value-subgradient statements require ordinary convex duality and do not require a unique primal optimizer. Differentiating an entire KKT solution map with respect to the model is stronger: it normally requires extra nondegeneracy/second-order or strong-regularity assumptions and controlled conditioning. The preceding class-uniform transfer theorem did not impose optimizer uniqueness or KKT nondegeneracy. It therefore cannot be dismissed as an immediate application of a pointwise differentiable-solution theorem without verifying those additional hypotheses and their uniform constants.

## 3. Critical facet: lambda is proportional to eta^{-1/2}

Use the same 2S2A family at theta=phi=0, ell=1/sqrt(2), h=.9, q=.25. Let

\[
 \tau=\sqrt{305}/21,\qquad
 a_h=(h-\sqrt{1-h^2})/\sqrt2.
\]

On the relevant nonnegativity facet mu_4=0, coordinates obey alpha=tau(1+e). The low-endpoint loss is

\[
 L(e)=-F_\ell(\tau(1+e),e)
 =\frac{\sqrt{\alpha^2/2+e^2}-\alpha/\sqrt2}{\sqrt2}.
\]

For sufficiently small eta>0 (the preceding eta<=1e-6 range suffices), the full eta-safe optimum is the facet point with L(e_*)=eta and its h-deficit dominates its low deficit. Its exact root is

\[
 e_*(\eta)=\tau\eta+
 \sqrt{2\tau\eta+(\tau^2+2)\eta^2},
\]
\[
 e_*'(\eta)=\tau+
 \frac{\tau+(\tau^2+2)\eta}
 {\sqrt{2\tau\eta+(\tau^2+2)\eta^2}}.
\]

Writing f_h(e)=F_h(tau(1+e),e),

\[
 \boxed{\lambda_M(\eta)=f_h'(e_*)e_*'(\eta)
       =\frac{f_h'(e_*)}{L'(e_*)},}
\]
\[
 \boxed{\lim_{\eta\downarrow0}\sqrt\eta\,\lambda_M(\eta)
 =a_h\tau\sqrt{\tau/2}>0.}
\]

This is also the actual KKT multiplier. In the reduced two-dimensional coordinates, the active facet constraint is `a alpha-e/2-.5<=0`, with a=1/(2tau). Taking a feasible facet derivative cancels its multiplier and gives `-f_h'+lambda L'=0`. The facet multiplier is nonnegative: `nu=2(lambda sqrt(1-ell^2)+sqrt(1-h^2))*e/sqrt(s^2 alpha^2+e^2)>0`. The other inequalities are locally inactive. Thus the expression is not just an unrelated numerical slope.

The same order holds in the narrow normal family phi=O(eta) with a sufficiently small coefficient. Its boundary equation H(e,phi,eta)=0 gives, **holding phi fixed when differentiating**,

\[
 \partial_\eta e_*=
 \frac{2\sqrt2 c_\phi\tau_\phi(1+e_*)+4\eta}{H_e}
 =\Theta(\eta^{-1/2}),
\]

since H_e=Theta(sqrt(eta)) and f_h'=Theta(1). This evaluates a fixed-model multiplier along a sequence of models; it is not the total derivative of W_{phi(eta)}(eta).

Consequently the previous normal perturbation term `e_n/sqrt(eta)` is a problem-specific instance of standard shadow-price amplification. Exact-critical geometric errors have constraint perturbation `sqrt(eta)*epsilon_g+epsilon_g^2`; multiplying by eta^{-1/2} gives `epsilon_g+epsilon_g^2/sqrt(eta)`. This explains the previously proved rates, but does not replace their model-transport or uniform-confidence assumptions.

The same explicit family supplies a concrete nonuniform limit: e_*'(eta) diverges like eta^{-1/2}, so a solution-sensitivity/strong-regularity constant cannot stay bounded independently of eta as eta tends to zero. This does not contradict pointwise strong regularity at every positive eta. A separate fixed-positive-eta degeneracy example is not claimed or needed for this audit.

## 4. Active axial cap: lambda is proportional to eta^{-1}

Fix a positive normal angle phi. In the regime where the axis cap A=eta/sin(phi) is below the maximum ray and the h-deficit is active, the full optimum is

\[
 W_\phi(\eta)=V_h(\phi)-a_h(\phi)\eta/\sin\phi.
\]

Therefore, again differentiating eta at a **fixed model**,

\[
 \boxed{\lambda_\phi(\eta)=a_h(\phi)/\sin\phi.}
\]

The KKT stationarity equation along the axis is `-a_h+lambda sin(phi)=0`. At the earlier hard sequence phi=asin(eta/A), with A=.4 or nearby fixed caps, lambda=a_h(phi)A/eta=Theta(eta^-1). Normal model error perturbs safety linearly, so tolerance epsilon demands normal precision of order eta epsilon. Root-sample-size estimation and standard testing therefore yield the familiar product dependence eta^-2 epsilon^-2 in that hard regime.

The distinction from the critical/narrow regime is the value-function modulus, not a new information inequality. The exponent eta^-1 in lambda is not a statement about varying eta with phi secretly changed inside the derivative.

## 5. Two unknown transition rows are not a one-dimensional reparameterization

Consider the proposed new family with successor-state-1 probabilities

\[
 p=(.2+t_0,\ .4,\ .6,\ .8+t_1),\qquad
 (t_0,t_1)\in[-.03,.03]^2.
\]

Keep gamma=.8, uniform initial/reference policy and the same fixed raw proxy

\[
 R=(8,-34,34,-8)/\sqrt{610}.
\]

Both unknown rows have strictly interior probabilities, and each parameter appears in a separate observable Bernoulli row. Their model-map Jacobian has rank two. With one observation from each unknown row, the Fisher matrix is diagonal with positive entries `1/[p_0(1-p_0)]` and `1/[p_3(1-p_3)]`. Identifiability does not depend on knowing q.

The reference state-1 occupancy is exactly

\[
 d_1=\frac{.34+.4t_0}{.68+.4t_0-.4t_1},\qquad
 q=((1-d_1)/2,(1-d_1)/2,d_1/2,d_1/2).
\]

The proxy's state-conditional second moment is one, so

\[
 \sigma^2=1-\frac{169}{610}(2d_1-1)^2.
\]

It varies away from the center, although its first derivative vanishes at t=0. The critical scalar can be evaluated either by the projected-reward definition or by the exact two-state identity

\[
 h_{sa}=s-.8p_{sa}-.1,\qquad
 s_{crit}=\frac{|\sum q R h|}{\sigma\sqrt{\sum q h^2}}.
\]

At the center its intrinsic Jacobian is

\[
 \boxed{D(d_1,s_{crit})(0)=
 \begin{pmatrix}
 5/17&5/17\\
 -42/(61\sqrt2)&42/(61\sqrt2)
 \end{pmatrix},\qquad
 \det=\frac{420}{1037\sqrt2}>0.}
\]

For an explicit derivative check, at the center `Cov_q(R,h)=6.1/sqrt610`, `E_q h^2=.122`, and the two covariance derivatives are `(-1.6,+1.6)/sqrt610`, while the second-moment derivatives are `(+.104,-.104)`. The proxy standard-deviation derivative is zero there. Substitution yields the displayed Jacobian.

Thus the family is locally two-dimensional even in the intrinsic statistics (reference occupancy,critical scalar), not just in redundant transition coordinates. The direction (1,1)/sqrt2 is tangent to a constant-critical-value level set and changes reference state occupancy at first order by 5sqrt2/17. The direction (-1,1)/sqrt2 changes the critical scalar at first order by 42/61 and leaves d1 unchanged at first order. These are local differential statements, not an assertion that every straight line in either direction preserves the other statistic exactly.

Since partial s_crit/partial t1 is nonzero, the implicit-function theorem gives a local exact constant-s curve t1=g(t0), with g(0)=0 and g'(0)=1. The numerical checker traces that curve by population root-finding and verifies that q and the projected unit axis change. A rank-two Jacobian at the center does not, by itself, prove global injectivity throughout the whole square; the grid diagnostics are reported as numerical checks only.

## 6. Publication verdict

The conic formulation, the dual-multiplier sensitivity principle, and conversion of root-sample-size errors into inverse-square costs are standard. Presenting `e_n/sqrt(eta)` as a new general learning or optimization principle would overstate the result. The existing proof package establishes a **problem-specific multiplier/modulus classification**, validates actual-policy geometry with unknown normalization, and realizes the associated statistical lower obstructions in one MDP family.

Those explicit realizations and scope-correct finite-sample statements may be useful components, but this reduction substantially narrows the claimed novelty. A theorem that merely re-expresses the same examples using KKT is not an additional publication contribution. The remaining distinction potentially worth evaluating is a uniform actual-deployment bound with unknown q/normalization and without uniqueness/nondegeneracy assumptions, not a new generic shadow-price law. Its novelty still needs a precise prior comparison. A broader structural characterization, a clearly new statistical/computational result, or convincing practical benefit against strong methods would need independent support. The two-row model is a meaningful generalization test because both q and the critical scalar vary independently; a positive result there would not by itself prove a new general principle or remove the stationary-policy scope.

The companion code/JSON records direct KKT and slope checks, high-precision fixed-model derivatives, two-row Jacobian and projection-identity checks, identifiable Fisher information, and exact population constant-critical curves. No transition samples, training, or prior-file edits are performed.
