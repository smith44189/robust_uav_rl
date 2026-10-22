# Geometry-aware safety transfer and the same full eta-safe regret optimum

2026-10-14. Deterministic finite-MDP theorem and conditional sampling corollary. This is a new proof artifact in the project, not a claim of literature novelty. Old artifacts remain unchanged. Numerical checks are population calculations; no new transition observations are generated.

## 1. Model class and objective

Fix a finite discounted MDP's valid state-action pairs, initial distribution rho, discount gamma in (0,1), a known stationary reference policy, and a known raw proxy R. Both the nominal model Q and true model P belong to a **known fixed-critical class**:

\[
 c(P)=c(Q)=c:=\sqrt{1-\ell^2},\qquad 0<\ell<h<1.
\]

The normalized discounted reference occupancy q(P) is unknown and may vary with P. For every model considered, assume public floors q_i>=q0>0 and raw-proxy standard deviation sigma>=sigma0>0. The correlation interval [ell,h] is fixed and public. Write s=ell, n for the number of valid state-action pairs, S for the number of states, and Amax for the maximum number of actions in a state. This theorem does not permit an arbitrary empirical model outside the fixed-critical class without an additional calibration-defect term.

For a feasible normalized occupancy mu in a model, put D=diag(sqrt(q)), z=D^{-1}(mu-q), v=sqrt(q)*(R-E_qR)/sigma, K=ker(E D), and u=Proj_K(v)/c. Then ||u||=1. Decompose every feasible z as

\[
 z=\alpha u+e,\qquad e\perp u,\quad e\in K.
\]

The robust value is

\[
 F_r(z)=r x-\sqrt{1-r^2}\,y,\quad
 x=c\alpha,\quad y^2=s^2\alpha^2+\|e\|^2.
\]

At the critical lower endpoint,

\[
 G(\alpha,e):=F_\ell(z)
 =c\{s\alpha-\sqrt{s^2\alpha^2+\|e\|^2}\}\le0.
\]

Exact safety holds precisely on the nonnegative axis. For alpha>=0, the minimum utility over the public correlation interval is F_ell, so a bound on G certifies full-interval safety. All policies used by the transfer and performance theorems below have a positive axial component, with this fact proved rather than presumed for optimal policies.

The comparator is always the **full stationary policy class in the same model**:

\[
 V_r(P)=\max_{\pi}F_r(P,\pi),\qquad
 \mathcal R_P(\pi)=\sup_{r\in[\ell,h]}[V_r(P)-F_r(P,\pi)].
\]

Let R_eta^*(P) minimize this full continuum regret subject to min_r F_r(P,pi)>=-eta. No finite candidate bank, fixed comparator grid, or zero-safe benchmark is silently substituted.

## 2. Uniform model-to-deployed-geometry bounds

Let epsilon_P=max_j ||P_j-Q_j||_1, B=gamma/(1-gamma), Rmax=max_i |R_i|, and Z=sqrt(1/q0-1). For the **same fixed stationary policy** pi in the two models,

\[
 \|\mu_P^\pi-\mu_Q^\pi\|_1\le B\varepsilon_P,\qquad
 \|q_P-q_Q\|_1\le B\varepsilon_P.
\]

Consequently

\[
 \|z_P^\pi-z_Q^\pi\|\le L_z\varepsilon_P,
 \qquad L_z=B\{2/\sqrt{q_0}+Z/(2q_0)\}.
\]

This includes both changing policy occupancy and changing reference whitening. It applies to a nominal occupancy converted to a stationary policy and deployed in P: no smoothness of the occupancy-to-policy coordinate map is needed. At a state with zero nominal marginal, choose any action distribution; the stationary flow equation still reproduces the nominal occupancy.

One explicit, conservative set of axis constants is

\[
 W=2R_{max}/\sigma_0,\quad C_w=R_{max}/\sigma_0+3R_{max}^3/\sigma_0^3,
\]
\[
 C_v=B\{W/(2\sqrt{q_0})+C_w\},\quad
 C_A=\gamma+(\sqrt{A_{max}}+\gamma\sqrt n)B/(2\sqrt{q_0}),
\]
\[
 \lambda_0=(1-\gamma)\sqrt{q_0/S},\qquad
 C_\Pi=2C_A/\lambda_0,\qquad C_u=(C_v+C_\Pi)/c.
\]

These give ||vP-vQ||<=Cv epsilon_P and ||uP-uQ||<=Cu epsilon_P. The row-rank lower bound follows by selecting a state with maximal absolute coordinate of a potential: ||E^T a|| has a coordinate at least (1-gamma)||a||_infinity. Both normalized projected vectors have the **same norm c**, so division by c suffices for the displayed axis bound. A larger conventional projector perturbation constant is harmless.

Set

\[
 L_\alpha=L_z+ZC_u,\qquad L_e=L_z+2ZC_u.
\]

Then |alphaP-alphaQ|<=Lalpha epsilon_P and ||eP-eQ||<=Le epsilon_P. All constants include q variation and proxy normalization variation. For arbitrary stationary pi and every r in [0,1], a convenient uniform value bound is

\[
 |F_r(P,\pi)-F_r(Q,\pi)|\le L_F\varepsilon_P,
 \qquad L_F=2L_z+3ZC_v.
\]

Indeed x changes by at most (Lz+ZCv)epsilon_P; y=||(I-vv^T)z|| changes by at most (Lz+2ZCv)epsilon_P. Maximizing over the common stationary policy class therefore also gives

\[
 |V_r(P)-V_r(Q)|\le L_F\varepsilon_P,\qquad
 |\mathcal R_P(\pi)-\mathcal R_Q(\pi)|\le2L_F\varepsilon_P.
\]

This explicitly transports the full comparator, rather than holding its value fixed across models.

## 3. Safety transfer for arbitrary near-safe nominal occupancies

**Transfer theorem.** Suppose a nominal feasible occupancy has alphaQ>=a0>0 and G(alphaQ,eQ)>=-t, where 0<=t<=1. If epsilon_P<=a0/(2 Lalpha), its actual deployed policy has alphaP>=a0/2. Define

\[
 K_e=\sqrt{2sZ/c+1/c^2},\quad
 K_d=\frac{2c}{a_0}(L_\alpha+L_e/s),
 \quad A=K_dK_e,\quad D=K_dL_e.
\]

Then

\[
 \boxed{|F_\ell(P,\pi)-F_\ell(Q,\pi)|
 \le A\sqrt t\,\varepsilon_P+D\varepsilon_P^2.}
\]

In particular the deployed policy is (t+A sqrt(t) epsilon_P+D epsilon_P^2)-safe over the **entire** public correlation interval. The occupancy can have any perpendicular component satisfying its nominal safety constraint; it need not lie on, or maximize, the safe axis.

**Proof.** The nominal safety inequality yields

\[
 \|e_Q\|^2\le 2s\alpha_Q t/c+(t/c)^2\le K_e^2t.
\]

Along the straight segment in the coordinates (alpha,e) between the two model-specific decompositions, alpha>=a0/2 and ||e||<=||eQ||+Le epsilon_P. Although the interpolated coordinates need not be a feasible occupancy of either model, the scalar function G is defined there and the fundamental theorem of calculus applies. Its derivatives obey

\[
 \|\nabla_eG\|\le\frac{2c\|e\|}{s a_0},\qquad
 |\partial_\alpha G|\le\frac{2c\|e\|}{a_0}.
\]

The second bound follows from sqrt(s^2 alpha^2+||e||^2)-s alpha<=||e||. Integrating these bounds against the two coordinate changes proves the theorem. The vanishing derivative on the positive axis is the source of the quadratic term and the sqrt(t) prefactor.

This is an actual-policy-deployment statement. Comparing only nominal occupancies, freezing q, or treating a mixture of policy probabilities as a linear occupancy mixture would not prove it.

## 4. Axial floors are automatic for full regret optimizers

Let tau be the largest feasible positive axis length and z0=tau u. Full support gives tau>=tmin:=sqrt(q0), tau<=Z. Let

\[
 a_h=hc-\sqrt{1-h^2}s>0.
\]

The maximum axis point is Pareto efficient in the coordinates (x maximized,y minimized): a point with alpha>tau has y>s tau and cannot dominate it. For a Pareto-efficient point, each comparator difference is either monotone in r or nonpositive throughout the interval, so its largest nonnegative deficit occurs at an endpoint. Since Vell=Fell(z0)=0,

\[
 \mathcal R_P(z_0)=V_h(P)-a_h\tau=:R_0^*(P).
\]

This also proves that z0 is the full exact-safe regret optimum; every exact-safe point is on the positive axis.

For **every exact full t-safe regret minimizer**, any t>=0, R_t^*<=R0^*. Its h-deficit is at most its full regret, hence Fh(z*)>=a_h tau. If alpha<0, Fh<=0; if alpha>=0, Fh<=a_h alpha. Therefore

\[
 \boxed{\alpha(z_t^*)\ge\tau\ge\sqrt{q_0}.}
\]

There is no added floor restriction on the full optimum. A globally xi-suboptimal solution instead has alpha>=tau-xi/a_h. Thus xi<=a_h tmin/2 supplies the floor a0=tmin/2. This implication requires a verified global regret guarantee, not merely convergence of a local optimizer.

We also need the following within-model price bound, not a replacement of the eta benchmark. At any active ray facet, -u_i=sqrt(q_i)/tau>=g0:=sqrt(q0)/Z. Every t-safe occupancy, t<=1, has ||e||<=Ke sqrt(t) and nonnegativity gives alpha<=tau+||e||/g0. Thus Fh<=a_h tau+Cgap sqrt(t), where

\[
 C_{gap}=a_hK_e/g_0.
\]

Every regret is at least its h-deficit, proving

\[
 \boxed{0\le R_0^*(P)-R_t^*(P)\le C_{gap}\sqrt t.}
\]

The numerical constants are uniform over the class. The proof does not assert endpoint reduction for arbitrary policies.

## 5. Tighten nominal safety and compare with the same true eta-safe optimum

Take a0=tmin/2 in Section 3, allowing both exact and sufficiently accurate global optimizers. Let 0<eta<=1/2, and let an available model-error bound be epsilon_P. Set

\[
 \Delta=A\sqrt\eta\,\varepsilon_P+D\varepsilon_P^2,
 \qquad \beta=\eta-\Delta.
\]

Assume epsilon_P<=a0/(2 Lalpha) and Delta<=eta. Solve the **nominal full continuum beta-safe regret problem** globally, obtaining nominal occupancy muhat and stationary policy pihat. For an approximate solve allow xi>=0 with xi<=a_h tmin/2 and nominal regret at most R_beta^*(Q)+xi. Then the actual policy is eta-safe, and

\[
 \boxed{\mathcal R_P(\widehat\pi)-R_\eta^*(P)
 \le4L_F\varepsilon_P+
 \frac{2C_{gap}\Delta}{\sqrt{\eta+\Delta}}+\xi.}
\]

**Proof of safety.** Section 4 gives the nominal axial floor. Apply Section 3 at t=beta<=eta. The safety loss is at most Delta, giving actual loss at most beta+Delta=eta. The true axial component remains positive, so the lower endpoint is indeed the minimum over all correlations.

**Proof of performance.** Let pi* be a true full eta-safe optimum. Its true axial floor follows from Section 4. Applying Section 3 in the reverse direction shows that its nominal occupancy muQ* is (eta+Delta)-safe. Its nominal regret is at most R_eta^*(P)+2LF epsilon_P, including the change in the full comparator.

In the **nominal occupancy polytope**, mix this occupancy with the nominal maximum exact-safe point muQ0:

\[
 \widetilde\mu=(1-\lambda)\mu_Q^*+\lambda\mu_{Q0},
 \quad\lambda=\frac{2\Delta}{\eta+\Delta}\in[0,1].
\]

Concavity of F_ell gives F_ell(tilde_mu)>=-(1-lambda)(eta+Delta)=-beta. Both terms have positive axial component, so this is full-interval safety. The full regret is convex in occupancy. The nominal candidate's regret is at least R_{eta+Delta}^*(Q), so Section 4 bounds the cost of this mixture:

\[
 \mathcal R_Q(\widetilde\mu)-\mathcal R_Q(\mu_Q^*)
 \le\lambda\{R_0^*(Q)-R_{\eta+\Delta}^*(Q)\}
 \le\frac{2C_{gap}\Delta}{\sqrt{\eta+\Delta}}.
\]

This uses eta+Delta<=1. Global beta-optimality, optional error xi, and one more same-policy regret transfer of at most 2LF epsilon_P prove the result. The mixture is subsequently converted to a stationary policy if needed; **no claim of linear occupancy in mixed policy coordinates** is used.

The true comparator remains R_eta^*(P) throughout. The exact-safe point is a feasible interpolation anchor, not the reported performance benchmark. The theorem does not require eta to be so small that the intrinsic exact-safe versus eta-safe gap is below epsilon_perf.

## 6. Conditional finite-sample consequence

Choose any public k>0 with A k+D k^2<=rho<1. If epsilon_P<=k sqrt(eta), then Delta<=rho eta and

\[
 \mathcal R_P(\widehat\pi)-R_\eta^*(P)
 \le C_{perf}\varepsilon_P+\xi,
 \quad C_{perf}=4L_F+2C_{gap}(A+Dk).
\]

With fixed row sampling, a model error radius epsilon_P=O(sqrt(log(J/delta)/m)) therefore suffices with m of order eta^{-1}+epsilon_perf^{-2}, plus the fixed local-entry requirement, and a solver error below the requested performance tolerance. Constants depend on the declared class floors, dimension, discount, and correlation endpoints; they can be large.

The class constraint on Q is essential. One theoretical construction projects the empirical transition model into the **known** critical class in maximum row L1 distance. If the true model is in the class and empirical row error is at most zeta, an exact minimum-distance projection has error at most 2zeta. Existence follows for a compact declared class. This does not supply an efficient general projection algorithm. A finite known model set or a tractable structured family provides a concrete implementation; a plain empirical model need not qualify. An approximate projection adds its optimization error to 2zeta.

Likewise the performance corollary presupposes a certified global full-regret beta optimizer. A finite policy bank only competes with that bank unless its approximation error to the full optimum is separately bounded. An endpoint-only or discretized-correlation solver needs its own justification/error certificate. These computational conditions are not established by this deterministic transfer theorem.

For bounded true rewards 1/2+bZ, multiply utility/regret quantities by b. Equivalently apply the theorem using normalized eta=eta_real/b and epsilon_perf=epsilon_real/b. To place the entire normalized moment ambiguity class inside [0,1] uniformly, b<=sqrt(q0)/2 is sufficient. The normal-family eta^{-2} epsilon^{-2} lower bound does not contradict this result: that family leaves the exactly fixed-critical class.

## 7. Status

The safety theorem applies to arbitrary nominal near-safe occupancies with a stated axial floor, and the full-optimum proof supplies this floor automatically for globally near-optimal regret policies. Both include actual deployment, varying q, proxy normalization, full comparator transport and the cost of safety tightening. The result is stronger than substituting a maximum-ray policy and paying an unavoidable sqrt(eta) benchmark approximation term. It remains conditional on exact class membership and certified optimization. Its publication novelty and practically useful constants require separate scrutiny; no new minimax exponent is claimed here.
