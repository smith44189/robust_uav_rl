# Structural information closes the explicit learner, and limits honest adaptation

2026-10-15. A finite, fully specified statistical learner for the declared two-state family, with an explicit global-approximation algorithm. Population checks only; no new environment observations. This note does not assert literature novelty, practical tightness of constants, or fast computational complexity of its fallback grid.

## 1. The objective and the information supplied to the learner

Use normalized discounted occupancies, gamma=4/5, uniform initial state and reference actions, and the fixed raw proxy

\[
 R=(8,-34,34,-8)/\sqrt{610}.
\]

There are two actions in each of two states. Define the orthonormal vectors

\[
 g=(1,1,-1,-1)/2,\quad b=(1,-1,1,-1)/2,\quad k=(1,-1,-1,1)/2,
\]
\[
 n=(-17g+4b)/\sqrt{305},\quad m=(4g+17b)/\sqrt{305},
 \quad v=(n+m)/\sqrt2,\quad e=(m-n)/\sqrt2.
\]

Let C be the state-indicator matrix, P0 the successor-by-pair matrix with first row (.8,.6,.4,.2), and E0=C-gamma P0. The known rotations are

\[
 R_\theta=I+(\cos\theta-1)(ee^T+kk^T)+\sin\theta(ke^T-ek^T),
\]
\[
 S_\phi=I+(\cos\phi-1)(nn^T+mm^T)+\sin\phi(nm^T-mn^T),
 \quad E_{\theta,\phi}=E_0S_\phi R_\theta.
\]

The transition model is P=(C-E)/gamma. Throughout |theta|<=a=.08 and 0<=phi<=.01. All transition probabilities are in [.1,.9]. Every model has reference occupancy q=(.25,.25,.25,.25), proxy mean zero and variance one. The geometry has

\[
 c_\phi=(\cos\phi-\sin\phi)/\sqrt2,\qquad
 s_\phi=(\cos\phi+\sin\phi)/\sqrt2.
\]

The public correlation interval is ell=1/sqrt2, h=.9. For a policy actually deployed in P, put z=2(mu_P-q), x=v^Tz, y=||(I-vv^T)z|| and F_r=rx-sqrt(1-r^2)y. The target is simultaneously

\[
 \min_{r\in[\ell,h]}F_r(P,\widehat\pi)\ge-\eta,
 \qquad \mathcal R_P(\widehat\pi)-R_\eta^*(P)\le\varepsilon,
\]
\[
 \mathcal R_P(\pi)=\sup_r[V_r(P)-F_r(P,\pi)],\quad
 V_r(P)=\max_{\pi'}F_r(P,\pi').
\]

Both optimizations use the full stationary stochastic policy class. Randomized selection of a stationary policy is allowed; a hidden deployment mixture or a history-dependent controller is a different class.

The **known-structure learner is told phi=0 exactly**. Only theta is unknown. This is substantive side information, not an inferred fact or an additional observation oracle. A generative query selects one state-action row and returns its next state. Giving the known q does not reveal theta or phi in this family. The honest learner in Section 6 is instead told the larger rectangle, including unknown phi.

## 2. An explicit class-valid estimator, with no projection oracle

Let p_j denote row j's next-state-1 probability. At phi=0,

\[
 k^Tp=-\sqrt{305}\sin\theta/(20\sqrt2),\qquad K=\sqrt{160/61}.
\]

Take exactly m independent Bernoulli observations from each of the four rows. With their means phat define

\[
 \widehat s= -Kk^T\widehat p,\quad
 \widehat\theta=\arcsin\{\operatorname{clip}(\widehat s,-\sin a,\sin a)\},
 \quad Q=P_{\widehat\theta,0}.
\]

Thus Q is a valid member of the known class on **every** data realization. There is no fitted-model projection or optimization step. Weighted Hoeffding, using sum_j k_j^2=1, gives

\[
 \Pr\{|\widehat s-\sin\theta|>K\sqrt{\log(2/\delta)/(2m)}\}\le\delta.
\]

Clipping is nonexpansive and arcsin has derivative at most 1/cos(a) on the clipped interval. Hence, with probability at least 1-delta,

\[
 |\widehat\theta-\theta|\le d_m:={K\over\cos a}\sqrt{\log(2/\delta)/(2m)}.
\]

The same data yield an explicit confidence interval by intersecting [shat-b_s,shat+b_s] with [-sin(a),sin(a)] and applying arcsin. On its confidence event it is nonempty. Off that event, an empty intersection is replaced by the singleton thetahat; this convention makes the algorithm total without altering the guarantee. The clipped center belongs to the interval whenever the original intersection is nonempty.

The covariance structure of the four rows is not estimated. No true P, population derivative, reward observation, or test-set tuning enters this estimator.

## 3. Explicit full-eta transfer constants for this family

We instantiate the previously proved `geometry_safe_transfer.md`, but replace its general model constants by elementary family-specific ones. Write d=|theta-thetahat|, Z=sqrt3, c=s=1/sqrt2, tmin=.5, a0=.25, and

\[
 a_h=(.9-\sqrt{.19})/\sqrt2>0.
\]

Each transition probability is 1-Lipschitz in theta. Therefore maximum row-L1 error is at most 2d and, for the **same deployed stationary policy**, occupancy L1 changes by at most 8d. Since q is fixed, ||zP-zQ||<=16d. The critical unit axis u_theta=R_theta^T m is 1-Lipschitz. The following constants are valid:

\[
 L_\alpha=16+Z,\quad L_e=16+2Z,\quad L_F=16,
\]
\[
 K_e=\sqrt{2Z+2},\quad K_d={2c\over a_0}(L_\alpha+L_e/s),
 \quad A=K_dK_e,\quad D=K_dL_e,
\]
\[
 g_0={.5\over Z},\qquad C_{gap}=a_hK_e/g_0.
\]

Here |F_r(P,pi)-F_r(Q,pi)|<=L_F d follows from the 1-Lipschitz property of F_r as a function of z: its linear and orthogonal-norm components are orthogonal and their coefficients have squared sum one. Thus |R_P(pi)-R_Q(pi)|<=2L_F d, including the changing full comparator.

For 0<eta<=.5, set Delta=A sqrt(eta)d+Dd^2 and beta=eta-Delta. Provided d<=a0/(2Lalpha), Delta<=eta, and a nominal **full beta-safe** solution has global continuum-regret error xi<=a_h/4, its actual deployed policy is eta-safe and

\[
 \mathcal R_P(\widehat\pi)-R_\eta^*(P)
 \le4L_Fd+{2C_{gap}\Delta\over\sqrt{\eta+\Delta}}+\xi. \tag{1}
\]

For clarity, this is not comparison with the zero-safe optimum. A true full eta-optimal policy is transferred to an (eta+Delta)-safe nominal occupancy, then mixed **in occupancy coordinates** with the nominal maximum exact-safe ray at weight 2Delta/(eta+Delta). The within-model bound R0*-Rt*<=Cgap sqrt(t) controls the tightening price. Both changes in full comparator contribute 4LFd. Every globally xi-near-optimal full solution has alpha>=.5-xi/a_h>=a0, so the positive-axis hypothesis is not imposed on, or used to shrink, the benchmark class.

Choose the public constant

\[
 k_0=\min\{1/(4A),1/(2\sqrt D)\},\quad
 C_{perf}=4L_F+2C_{gap}(A+Dk_0).
\]

Then A k0+D k0^2<=.5. Select xi=min{epsilon/2,a_h/4} and

\[
 d_* =\min\{a_0/(2L_\alpha),\ k_0\sqrt\eta,
                         \varepsilon/(2C_{perf})\}.
\]

Taking

\[
 \boxed{m=\left\lceil{K^2\log(2/\delta)\over
                    2\cos^2(a)d_*^2}\right\rceil,\qquad N=4m} \tag{2}
\]

and using the deterministic radius d_m in Delta gives beta>=eta/2>0. Equation (1) proves the stated full-eta target with confidence 1-delta. Thus the explicit sufficient sample count is

\[
 O\big((1+\eta^{-1}+\varepsilon^{-2})\log(1/\delta)\big).
\]

The constants displayed here are large and are not an experimental budget recommendation.

## 4. A finite global solver, not an unverified optimizer

This section removes the remaining optimization oracle. In a nominal model use the orthonormal kernel basis (u,k_theta), and write z=alpha u+e_coord k_theta. Nonnegative mu=q+z/2 is equivalent to four linear inequalities; ||z||<=Z for every feasible occupancy. All models under consideration have phi>=0, so V_ell=0 exactly.

Let b=beta in (0,.5]. To avoid confusion with the correlation endpoint h, call the **coordinate mesh** w>0. Enumerate all lattice pairs (i w,j w) with absolute coordinates at most ceil(Z/w)w, retaining exactly the nonnegative occupancies. Zero is included. Compute their h-utilities and let B_h be the maximum. Define

\[
 r_B=w(\sqrt2Z+1/\sqrt2),\qquad U_h=B_h+r_B.
\]

If w<=1/(2sqrt2), then

\[
 B_h\le V_h\le U_h. \tag{3}
\]

**Cover proof.** For any feasible z, shrink it toward the reference by delta_B=sqrt2 w, then round each basis coordinate to the nearest multiple of w. The rounding norm is at most w/sqrt2. Shrinking creates occupancy margin delta_B/4; rounding changes each occupancy coordinate by at most w/(2sqrt2), exactly the same amount. The rounded point is feasible. Its distance from the original is at most delta_B Z+w/sqrt2=r_B. The 1-Lipschitz property proves (3).

The full beta-optimum can be chosen with alpha>=0 even in the broad rectangle: if alpha<0, the reference strictly improves its utility at every public r and is safe. Thus this restriction does not change the benchmark. Now retain lattice points with alpha>=0 and F_ell>=-b, and choose the point minimizing

\[
 T_U(z)=\max\{-F_\ell(z),\ U_h-F_h(z)\}.
\]

This finite set is nonempty because it contains the reference. Put

\[
 C_G(b)={Z\over\sqrt2 b}+\sqrt2(Z+1),\qquad
 k_E=\min\{\ell,\sqrt{1-h^2}\},\quad K_E=1/k_E.
\]

For w<=b/(2sqrt2), its selected policy is b-safe and its **full continuum** regret obeys

\[
 \boxed{\mathcal R_Q(\pi_{grid})-R_b^*(Q)\le K_E w C_G(b).} \tag{4}
\]

To construct the witness for (4), shrink a full b-optimal occupancy by delta=w/(sqrt2 b)<=1/4, then round. Homogeneity gives safety margin delta b=w/sqrt2. As b<=.5, the same shrink also supplies the nonnegativity margin needed above. Nonnegative alpha remains nonnegative under nearest-lattice rounding. Its endpoint-objective error is at most delta Z+w/sqrt2; benchmark inflation contributes r_B. Their sum is w C_G(b).

The last step must not assume arbitrary-candidate endpoint equality. For any feasible candidate with alpha>=0, choose a Pareto point D dominating its (x,y), with coordinate gains a=x_D-x>=0 and b_gain=y-y_D>=0. Such a point exists by compactness and is safe. Let E(z) be the true endpoint regret. Pareto efficiency gives R(D)=E(D)>=R_b^*. Moreover,

\[
 E(z)-E(D)\ge k_E(a+b_{gain}),\quad
 R(z)\le E(D)+a+b_{gain}.
\]

Consequently R(z)-R_b^*<=[E(z)-R_b^*]/k_E. Combining this with the endpoint certificate proves (4), including non-Pareto grid winners. It requires no optimizer uniqueness or KKT nondegeneracy.

Choose an integer M with w=1/M<=min{b/(2sqrt2),xi/[K_E C_G(b)]}. In exact arithmetic this returns the xi required in (1). Its lattice size is O(w^-2), potentially enormous. The following explicit slack version also avoids assuming an oracle for exact real-number comparisons.

For finite-precision execution instead take w<=min{b/(4sqrt2),xi/[2K_E C_G(b)]}. Use benchmark shrink 2sqrt2 w and candidate shrink sqrt2 w/b in the cover proof. Both rounded witnesses have occupancy margin at least w/(2sqrt2), and the candidate has safety margin w/sqrt2. Evaluate every coordinate and utility with certified absolute error at most d_num=w/(16sqrt2). Retain a point only if its computed occupancy coordinates are at least w/(4sqrt2); for the safe set also require alpha>=0 and computed F_ell>=-b+w/(8sqrt2). Include the reference separately, with its exact known values. Every retained point is truly feasible/safe and the rounded witnesses are included. Set B_minus=max_grid(computed F_h-d_num) and U_h=B_minus+2sqrt2 Zw+w/sqrt2+2d_num. For each safe point minimize the rational upper score max{-computed F_ell+d_num,U_h-computed F_h+d_num}. Its true endpoint gap is at most 2w C_G(b): the cover errors sum to sqrt2 Zw/b+2sqrt2 Zw+sqrt2 w, and the additional 4d_num is below the spare sqrt2 w in 2w C_G(b). The same K_E conversion proves full-regret error at most xi. All comparisons now use finite-precision rational enclosures with predetermined tolerance, including when clipping reaches the computable transcendental boundary sin(.08); beta, mesh restrictions and coefficient bounds use rational outward enclosures as well. The nominal flow representation is symbolic; the resulting policy and its numerical implementation may likewise be represented by certified computable coefficients. A floating-point SLSQP status is not a substitute for these certificates. This closes the oracle assumption without claiming attractive run time.

The practical conic alternative is also explicit: two benchmark SOCPs and one safety-constrained endpoint-regret SOCP. Here the first benchmark is already zero. Add alpha>=0 explicitly: it does not change the global optimum, but ensures that an approximate feasible primal output is safe over the whole correlation interval. If the certified V_h interval width is zeta_B and the final endpoint SOCP has feasible primal/dual gap zeta_S, the full-regret error is at most K_E(zeta_B+zeta_S). Allocate this below xi, and certify feasibility separately. Equation (4) remains a complete fallback even when a numerical conic certificate is unavailable.

## 5. A structural-information separation at the SAME true critical model

At P0=P_{0,0}, the learner of Sections 2–4 has expected as well as deterministic sample budget (2). It is uniformly correct over all theta in the declared exact-critical family, for the same true full eta-safe optimum.

In contrast, `fixed_neighborhood_corollary.md` proves that any learner required to be honest over a fixed positive normal interval [0,phi_r] has at P0

\[
 \mathbb E_{P_0}N\ge
 {\operatorname{kl}(1-\delta,\delta)\over100\eta^2}, \tag{5}
\]

for 0<eta<=min{1/300,.4 sin(phi_r)} and 0<epsilon<=.02. This is the same policy class, raw proxy, reference, endpoints, and full eta-safe regret objective. For delta<=1/4 and fixed epsilon in that range, the known-class O(eta^-1) upper and honest-class Omega(eta^-2) pointwise lower express the value of knowing the missing normal direction is exactly zero. The lower does not apply to a learner promised phi=0, and it does not imply every critical MDP has this obstruction.

Reward units matter. For true rewards 1/2+.2R, use eta_norm=eta_real/.2 and epsilon_norm=epsilon_real/.2 everywhere. q=.25 makes the complete normalized ambiguity sphere compatible with [0,1] after this affine scaling. All displayed rates until this conversion are in normalized units.

## 6. Optional closure: an honest wide-class learner and its expected cost at P0

This supplements rather than changes the known-class result. Declare the rectangle |theta|<=.08, 0<=phi<=.01. A class-valid estimator also exists explicitly. The first flow row is

\[
 E_{0,\cdot}=.1\mathbf1^T-a_n n_{\theta,\phi}^T,
 \quad a_n=\sqrt{305}/25,
\]
\[
 n_{\theta,\phi}=s_\phi v-c_\phi\cos\theta\,e+c_\phi\sin\theta\,k.
\]

From the next-state-1 row means set nhat=(C_1-.1*ones-gamma phat)/a_n. Estimate phi by clipping v^T nhat to [ell,s_.01], applying arcsin and subtracting pi/4. Estimate theta by clipping atan2(k^T nhat,-e^T nhat) to [-.08,.08]; define atan2(0,0)=0. This always produces Q in the rectangle.

If every row mean error is at most b<=.01, then ||nhat-n||<=40b/sqrt305. Since c_phi>.69, clipped inverse-angle bounds give

\[
 |\widehat\phi-\phi|\le4b,\qquad
 |\widehat\theta-\theta|\le7b,\qquad d(P,Q)\le22b. \tag{6}
\]

For theta, the vector in its polar plane has true radius c_phi>.69, its perturbation is less than half that radius, and angular error is at most twice perturbation/radius. There is no branch-cut issue on this small rectangle. For phi, arcsin's derivative is at most 1/.69. Thus (6) is a finite deterministic implication, not an asymptotic normal approximation.

Take m_j=2^j observations per row, reusing each row's prefix, and delta_j=3delta/4^{j+1}, j=0,1,... . Let

\[
 b_j=\sqrt{\log(8/\delta_j)/(2m_j)}.
\]

A four-row Hoeffding union bound gives current confidence failure at most delta_j, and the sum over all j is delta. For b_j<=.01 use the parameter rectangle obtained by intersecting the public rectangle with the estimated center plus errors 7b_j and 4b_j. Set

\[
 e_g=22b_j,\quad e_n=4b_j,\quad
 \kappa_j=s_{\min\{.01,\widehat\phi+4b_j\}}-\ell.
\]

On the current event these cover true P and Q, their model distance and scalar difference. At P0 the same event implies kappaj<=8b_j. The scalar/model radii come from the same observations; no independence between them is needed.

**Observable smart stop.** Apply Sections 2–4 of `anisotropic_transfer.md` with this confidence rectangle and its public, uniformly bounded constants. Test b_cal=Z kappaj/c_minus<=rho eta (for example rho=1/4), the stated entry/axial-floor conditions, Delta<=eta-b_cal, and the displayed same-eta regret bound **excluding its +xi term** <=epsilon-xi. Solve its tightened nominal problem with the finite solver of Section 4, using continuum error xi<=epsilon/3 and the required axial-floor cap. All tests depend on observed means, public constants and confidence radii, not true P. If they pass, stop.

**Observable fallback.** If the smart test has not passed, use the general reference-anchor theorem. Here q and v are constant, so a maximum row-L1 error e_g gives ||zP-zQ||<=8e_g and uniform value error Delta_ref=8e_g. Choose beta=eta-Delta_ref, and stop when Delta_ref<=eta/2 and

\[
 4\Delta_{ref}+{2Z\Delta_{ref}\over\eta+\Delta_{ref}}+\xi\le\varepsilon.
\]

The same finite global solver then supplies an honest eta-safe/epsilon-optimal policy. This fallback fires for every data path once b_j is sufficiently small, since its condition has no random model-dependent factor. It provides deterministic finite stopping, even outside the global confidence event. On the union-confidence event every possible stopping output is correct.

At P0 the smart criterion passes on the **current** confidence event whenever

\[
 b_j\le c_*\min\{\eta,\varepsilon\sqrt\eta,1\}, \tag{7}
\]

for a fixed explicit-computable positive constant c_* depending only on the compact rectangle, endpoints and chosen rho. To obtain it, bound all anisotropic constants by their rectangle maxima; impose separately b_cal<=rho eta, the normal and geometric resolutions in its Section 4, local entry, and b_cal+xi<=a_-tmin/2. Set xi=min{epsilon/3,a_-tmin/8}, and take the minimum of these finitely many coefficients. Since eta<=.5, epsilon<=.02, the remaining requirements sqrt(eta), epsilon and fixed floors are weaker than (7), after reducing c_* if needed. No instance-dependent unknown constant enters the stop rule; (7) is a sufficient deterministic threshold used only to analyze P0.

Let J be the first stage after which (7) holds. Then

\[
 m_J=O\left[(\eta^{-2}+\eta^{-1}\varepsilon^{-2})
       \log\!\left({1\over\delta\eta\varepsilon}\right)\right].
\]

Crucially, this yields an **expected** budget, not just a high-probability one. For every j>=J, correctness of that stage's current event forces stopping by 4m_j, whether or not an earlier confidence event failed. Thus Pr_P0(N>4m_j)<=delta_j, and the dyadic tail sum gives

\[
 \boxed{\mathbb E_{P_0}N\le4m_J+\sum_{j\ge J}4m_{j+1}\delta_j
 \le4m_J+12\delta.} \tag{8}
\]

The computation expended to search the lattice is not counted as an environment query. Its potentially poor run time remains a limitation.

## 7. A second pointwise lower bound at P0

The narrow lower argument from `anisotropic_transfer.md` also holds with its lower model changed from phi2=eta/400 to **phi2=0**. Keep

\[
 0<\eta\le10^{-6},\quad0<\varepsilon\le(3/40000)\sqrt\eta,
 \quad\phi_1=100\varepsilon\sqrt\eta\le\eta/100.
\]

Nothing in that proof requires strictly positive phi2. On the whole closed interval [0,eta/100], Vell=0; the facet root H(e,phi)=0 has sqrt(eta)<e*<2sqrt(eta), Hphi>=1 and 0<He<=5sqrt(eta). The increasing-W proof bounds **every** eta-safe occupancy, including off-facet and negative-e points, and the e=.1 witness keeps the full-regret optimum's h-deficit strictly above eta. Hence -partial_phi e*>=1/(5sqrt(eta)) and e*(0)-e*(phi1)>=20epsilon.

For any fixed deployed stationary policy, |e_phi1(pi)-e_0(pi)|<=16phi1<=1.6epsilon. Successful output intervals [e*(phi)-5epsilon,e*(phi)] are therefore disjoint, exactly as before. Every row's ordered Bernoulli KL is below 120000 eta epsilon^2. Standard adaptive change of measure gives

\[
 \boxed{\mathbb E_{P_0}N\ge
 {\operatorname{kl}(1-\delta,\delta)\over120000\eta\varepsilon^2}.} \tag{9}
\]

This is an instance-wise lower for learners honest on the fixed rectangle, since it contains this accuracy-dependent pair. It is not an additional information-theoretic technique.

Combining (5) and (9), for eta<=1e-6, epsilon<=.02 and delta<=1/4 the P0 honest-class expected complexity has the dependence

\[
 \widetilde\Theta(\eta^{-2}+\eta^{-1}\varepsilon^{-2})
\]

with the usual log(1/delta) lower factor and the additional logarithms in (8). The tiny-epsilon restriction in (9) does not justify using its sharp constant outside that range: when epsilon>(3/40000)sqrt(eta), the second rate term is at most (40000/3)^2 eta^-2 and is instead absorbed by (5), with that much worse fixed constant. The statement concerns this single P0 and this specified honest family; it is not a minimax classification of arbitrary MDPs or a uniform computational-efficiency theorem.

## 8. Scope and provenance

The established known-class result now has an explicit identifiable estimator, class-valid construction, sample count, same-full-eta comparator, and finite global optimization certificate. The honest comparison makes the information assumption consequential at the very same true model. The optional upper/lower closes a pointwise statistical dependence up to logarithms, using standard confidence sequences, robust tightening, grid approximation and change of measure.

These tools and generic adaptation principles are established methods. Any publication claim must be about the precise problem-specific realization and its distinctions from prior work, not a newly invented information inequality, generic conic method, or variance-rate exponent. This note performs no new broad literature audit. The companion deterministic checker records the source hashes and tests algebra, lattice-cover feasibility, contrast inversion, declared constants, narrow-root inequalities at phi=0 and dyadic-tail accounting. Those checks support the analytic proofs; neither meshes nor numerical optimization replace them. Earlier sampled experiments and frozen artifacts are unchanged.
