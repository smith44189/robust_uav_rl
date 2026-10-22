# Calibration-sensitive transfer and the joint eta–epsilon regime

2026-10-15. This supplement refines the preceding near-critical theorem and proves a narrow-tube lower bound in the same 2S2A family. It changes no earlier artifact. All numerical checks are deterministic population calculations, with zero new transition observations. The information inequality and constrained-identification principle are standard; no novelty of their exponents is asserted.

## 1. Assumptions and two distinct errors

Use the finite discounted MDP, known raw proxy, known stationary reference policy, fixed public correlation interval [ell,h], and full stationary-policy/full-correlation regret from `nearcritical_same_optimum.md`. Both true P and nominal Q belong to a declared class with

\[
 |s(M)-\ell|\le\kappa,\quad 0<s_-:=\ell-\kappa<s_+:=\ell+\kappa<h<1,
 \quad q_i(M)\ge q_0>0,\quad \sigma(M)\ge\sigma_0>0.
\]

Let c_-=sqrt(1-s_+^2), c_+=sqrt(1-s_-^2), Z=sqrt(1/q0-1), b=Z kappa/c_-, and B_ell=sqrt(1-ell^2). For the same deployed stationary policy, use its model-specific actual occupancy and decomposition

\[
 z_M=(\mu_M-q_M)/\sqrt{q_M}=\alpha_M u_M+e_M.
\]

Retain the preceding explicit constants L_alpha,L_e,L_F, including changing reference occupancy, whitening, proxy normalization and tangent axis. Put

\[
 \varepsilon_g:=\max_j\|P_j-Q_j\|_1,\qquad e_n:=|s(P)-s(Q)|.
\]

Thus |alphaP-alphaQ|<=L_alpha \varepsilon_g, ||eP-eQ||<=L_e \varepsilon_g and |F_r(P,pi)-F_r(Q,pi)|<=L_F \varepsilon_g uniformly over policies and r. **The geometric-displacement control epsilon_g is an ambient model error, not an orthogonal tangent coordinate or a claim that only orientation is perturbed.** The separate e_n term identifies first-order sensitivity to the critical scalar. One may bound it by min{2kappa,L_s \varepsilon_g} or a sharper valid joint confidence bound. Its availability is an assumption on the inference procedure, not an oracle supplying true s or q.

The regret is always

\[
 \mathcal R_M(\pi)=\sup_{r\in[\ell,h]}\{V_r(M)-F_r(M,\pi)\},\qquad
 V_r(M)=\max_{\pi'}F_r(M,\pi'),
\]

and R_t^*(M) minimizes this quantity subject to full-interval t-safety in the same model.

## 2. A transfer bound without the coarse 2b floor

Write the public lower-endpoint utility as

\[
 f(s,\alpha,e)=\ell\sqrt{1-s^2}\,\alpha
 -B_\ell\sqrt{s^2\alpha^2+\|e\|^2}.
\]

Suppose the nominal policy has alphaQ>=a0>0 and is t-safe, t+b<=1. The earlier own-critical identity gives

\[
 \|e_Q\|\le K_e\sqrt{t+b},\qquad
 K_e=\sqrt{2s_+Z/c_-+1/c_-^2}.
\]

If \varepsilon_g<=a0/(2L_alpha), then alphaP>=a0/2. Along the straight segment in (s,alpha,e), alpha>=a0/2, alpha<=Z and ||e||<=||eQ||+L_e \varepsilon_g. This segment need not be a feasible model; the scalar function is defined on it. Set a(s)=ell sqrt(1-s^2)-B_ell s. Direct differentiation gives

\[
 |a(s)|\le\kappa/c_-,\qquad
 |\partial_\alpha f|\le\kappa/c_-+2B_\ell\|e\|/a_0,
\]
\[
 \|\partial_e f\|\le2B_\ell\|e\|/(s_-a_0),\qquad
 |\partial_s f|\le Z/c_-.
\]

For the last inequality, |partial_s f|<=alpha[ell s/c+B_ell]<=alpha/c, by Cauchy–Schwarz. In particular, it accounts for changing c=sqrt(1-s^2), rather than holding c fixed while changing s.

Define K_d=2B_ell(L_alpha+L_e/s_-)/a0, A0=K_d K_e, D=K_d L_e and C_n=Z/c_-. Gradient integration proves

\[
 \boxed{|F_\ell(P,\pi)-F_\ell(Q,\pi)|
 \le A_0\sqrt{t+b}\,\varepsilon_g+D \varepsilon_g^2
       +(\kappa L_\alpha/c_-)\varepsilon_g+C_n e_n.}
\]

Because b<=sqrt(t+b) when t+b<=1, a simpler bound is obtained with A=A0+L_alpha/Z:

\[
 \boxed{d(t)=\min\{L_F \varepsilon_g,\ A\sqrt{t+b}\,\varepsilon_g+D \varepsilon_g^2+C_n e_n\}.}
\]

This bound is symmetric when applied with the appropriate starting-model safety and axial floor. It is an actual-policy transfer theorem with varying q, not just a comparison of nominal occupancy vectors. The former 2b envelope is replaced by the mismatch e_n. For identical models both errors vanish, even for fixed nonzero kappa.

## 3. Tightening against the SAME true eta-safe optimum

Let tmin=sqrt(q0), a_-=h c_- -sqrt(1-h^2)s_+>0, a_+=h c_+ -sqrt(1-h^2)s_-, g0=sqrt(q0)/Z and C_gap=a_+ K_e/g0. The preceding proof supplies three within-model facts: the maximum positive own-critical ray is b-safe; every globally xi-suboptimal full t-safe solution for t>=b has alpha>=tmin-(b+xi)/a_-; and

\[
 \mathcal R_M(\mathrm{ray})-R_t^*(M)
 \le C_{gap}\sqrt{t+b}+b.
\]

The ray is only an interpolation anchor. These facts neither restrict the optimal policy to a ray nor replace the eta-safe comparator.

Set a0=tmin/2, 0<eta<=1/2, 0<=b<eta,

\[
 \Delta=d(\eta),\qquad\beta=\eta-\Delta.
\]

Require \varepsilon_g<=a0/(2L_alpha), Delta<=eta-b and b+xi<=a_- tmin/2. Obtain a certified globally xi-suboptimal full beta-safe solution in Q and deploy its stationary policy in P. Then

\[
 \min_{r\in[\ell,h]}F_r(P,\widehat\pi)\ge-\eta,
\]
\[
 \boxed{\mathcal R_P(\widehat\pi)-R_\eta^*(P)
 \le4L_F \varepsilon_g+\xi+
 \frac{2\Delta}{\eta+\Delta-b}
       [C_{gap}\sqrt{\eta+\Delta+b}+b].}
\]

Proof: transfer the nominal beta-safe optimizer forward using d(beta)<=Delta. Transfer a true full eta-optimal policy backward; it becomes eta+Delta-safe in Q. In Q's occupancy polytope mix it with the b-safe ray at weight 2Delta/(eta+Delta-b). Concavity of safety gives beta-safety and convexity of regret bounds its cost by the displayed anchor gap. The two changes in the full comparator contribute 4L_F \varepsilon_g. Positive axial floors hold for both global solutions, and actual deployment retains positivity. Mixing action probabilities instead of occupancies would not justify this step.

## 4. Conditional joint sample consequence and prior information

Suppose b<=rho eta for a fixed rho<1. Choose positive k_t,k_n and rho_D<1-rho such that

\[
 A\sqrt{1+\rho}\,k_t+D k_t^2+C_n k_n\le\rho_D.
\]

If \varepsilon_g<=k_t sqrt(eta) and e_n<=k_n eta then Delta<=rho_D eta. With

\[
 H=\frac{2}{1-\rho}[C_{gap}\sqrt{1+\rho_D+\rho}+\rho],\quad
 C_t=4L_F+H[A\sqrt{1+\rho}+D k_t],
\]

the same-eta performance bound becomes

\[
 \boxed{\mathcal R_P(\widehat\pi)-R_\eta^*(P)
 \le C_t \varepsilon_g+H C_n e_n/\sqrt\eta+\xi.}
\]

Consequently sufficient error resolutions, apart from fixed entry/floor conditions, are

\[
 \varepsilon_g\lesssim\min\{\sqrt\eta,\varepsilon\},\qquad
 e_n\lesssim\min\{\eta,\varepsilon\sqrt\eta\},\quad\xi\lesssim\varepsilon.
\]

If valid confidence radii are root-sample-size for both quantities, the conditional sufficient costs are an ambient component O(eta^-1+epsilon^-2) and, **when the prior width does not already resolve the normal scalar**, an additional O(eta^-2+eta^-1 epsilon^-2) component, with logarithms and declared geometry constants. The same observations may be used for both radii on a joint confidence event; independence or literally adding separate datasets is not required. A sufficient upper expression is the sum, and shared data can replace it by their maximum up to constants.

More precisely, if 2kappa is below the normal tolerance, e_n<=2kappa requires no separate normal estimation. Otherwise a sufficiently small statistical normal radius is needed. The prior therefore gives a resolution threshold, not a justified formula that smoothly subtracts kappa from sample complexity. For kappa=0, or kappa sufficiently smaller than epsilon sqrt(eta), the earlier additive sufficient dependence is recovered. When kappa is a fixed small fraction of eta and epsilon is much smaller than sqrt(eta), dropping normal estimation is generally invalid. The lower bound below proves an actual obstruction in that latter regime.

This is a conditional statistical theorem: constructing a class-valid Q with certified errors, globally optimizing the full nominal problem, and obtaining useful constants remain requirements. A general efficient class projection, a finite-bank approximation guarantee, or practical tightness of these large constants is not proved here.

## 5. A narrow-tube lower bound in the SAME 2S2A family

Keep the previous E=E_BASE S_phi R_theta family with theta known to be zero, gamma=.8, uniform initial state and reference actions, known constant q=(.25,.25,.25,.25), raw proxy 2V, ell=1/sqrt(2) and h=.9. The valid unknown phi lies in [0,eta/100]. This is an eta-indexed local family, not a claim about every fixed instance. Giving exact q strengthens the lower bound; it does not reveal phi.

Let

\[
 0<\eta\le10^{-6},\qquad
 0<\varepsilon\le\frac{3}{40000}\sqrt\eta,
 \quad0<\delta<1/2,
\]
\[
 \phi_2=\eta/400,\qquad
 \phi_1=\phi_2+100\varepsilon\sqrt\eta\le\eta/100.
\]

Every algorithm that is uniformly jointly eta-safe and epsilon-optimal for the SAME full eta-safe regret, with error at most delta and almost-sure finite stopping, satisfies at each hard model

\[
 \boxed{\mathbb E_{\phi_i}N\ge
 \frac{\operatorname{kl}(1-\delta,\delta)}{120000\eta\varepsilon^2}.}
\]

For delta<=1/4 this is Omega(eta^-1 epsilon^-2 log(1/delta)). It covers all stationary stochastic output policies, including randomized selection of such a policy. It does not cover a different deployment class of history-dependent policies or hidden deployment mixtures. Separate safety/performance error probabilities can be combined by their sum.

### 5.1 Geometry, and the full optimum rather than a ray benchmark

Use orthonormal vectors g=(1,1,-1,-1)/2, b_vec=(1,-1,1,-1)/2, k=(1,-1,-1,1)/2, n=(-17g+4b_vec)/sqrt305 and m=(4g+17b_vec)/sqrt305. The unit critical axis is

\[
 u_\phi=\cos\phi\,m-\sin\phi\,n=(a,-d,d,-a),
\]
\[
 a=(21\cos\phi+13\sin\phi)/(2\sqrt{305}),\quad
 d=(13\cos\phi-21\sin\phi)/(2\sqrt{305}),\quad
 \tau=1/(2a).
\]

For the stated tiny interval, .8<tau<.85, -1<tau'<0, .70<c_phi,s_phi<.72, d<.4 and a_h=h c_phi-sqrt(1-h^2)s_phi>.3. Write every actual occupancy as z=alpha u_phi+e k. Nonnegativity of its fourth coordinate gives

\[
 \alpha\le\tau(1+e).
\]

For positive alpha, eta-safety is equivalent to

\[
 e^2\le W_\phi(\alpha):=
 2\sqrt2 c_\phi\eta\alpha+2\eta^2-\sin(2\phi)\alpha^2.
\]

W_phi is strictly increasing on alpha in [0,3], since its derivative is at least 2sqrt2(.70)eta-12phi>0. At the fourth-coordinate facet alpha=tau(1+e), the safety boundary is the unique positive root e_*(phi) of

\[
 H(e,\phi)=e^2+\sin(2\phi)\tau^2(1+e)^2
 -2\sqrt2 c_\phi\eta\tau(1+e)-2\eta^2=0.
\]

H(0)<0, its leading quadratic coefficient is positive, and direct bounds show

\[
 H(\sqrt\eta)<0<H(2\sqrt\eta),\qquad
 \sqrt\eta<e_*<2\sqrt\eta\le.002.
\]

The corresponding facet occupancy is feasible: its fourth coordinate is zero and its second constraint is d tau(1+e)+e/2<.5. The same feasibility holds at e=.1, because d<.4 and tau<.85 give d tau(1.1)+.05<.424. The remaining coordinates are nonnegative as well.

On this facet write f_h(e)=F_h(tau(1+e),e). Its derivative obeys

\[
 f_h'(e)\ge a_h\tau-
 \sqrt{1-h^2}\frac{e}{s_\phi\tau(1+e)}.
\]

Thus f_h'>.2 on [0,e_*] and f_h'>.15 on [0,.1]. Every eta-safe policy with alpha>tau has e>0 and e<=e_*: use the increasing W_phi and alpha<=tau(1+e); the latter substitution stays below 3 since ||z||<=sqrt3. Its h-utility is at most f_h(e)<=f_h(e_*), because F_h increases with positive alpha. Policies with alpha<=tau have F_h<=a_h tau=f_h(0). Hence the cap at e_* maximizes h-utility over the **entire eta-safe occupancy polytope**.

That cap is Pareto efficient in (x maximized,y minimized). Any alpha'>alpha_* requires e'>=alpha'/tau-1>e_*, so both alpha and y increase. The established Pareto endpoint argument applies to its continuum regret. Since phi>0, V_ell=0, its low deficit equals eta. The feasible e=.1 witness gives

\[
 V_h-f_h(e_*)>.15(.1-.002)=.0147>\eta.
\]

It follows that the exact **full eta-safe regret optimum** is

\[
 \boxed{R_\eta^*(\phi)=V_h(\phi)-f_h(e_*(\phi)).}
\]

The h-utility maximization proof lower-bounds every candidate's regret by its h-deficit; it does not assume endpoint reduction for arbitrary candidate policies.

### 5.2 All successful stationary outputs are separated

Success implies F_h>=f_h(e_*)-epsilon. Since f_h(e_*)-f_h(0)>.2sqrt(eta)>epsilon, success requires alpha>tau. The bounds above and f_h'>.2 imply

\[
 \boxed{e_*(\phi)-5\varepsilon\le e_\phi(\widehat\pi)\le e_*(\phi).}
\]

At its positive root, differentiation of H gives

\[
 H_\phi=2\cos(2\phi)\tau^2(1+e)^2
 +2\sin(2\phi)\tau\tau'(1+e)^2
 -2\sqrt2\eta(c'_\phi\tau+c_\phi\tau')(1+e)\ge1,
\]
\[
 0<H_e\le5\sqrt\eta.
\]

Indeed c'_phi=-s_phi<0 and tau'<0 make the last term nonnegative; the first term is at least 2(.99)(.8)^2 and the second has magnitude below 4phi(.85)(1.002)^2. The H_e upper bound follows from e<=2sqrt(eta), sin(2phi)<=2phi and tau<=.85. Therefore

\[
 -e_*'(\phi)\ge1/(5\sqrt\eta),\qquad
 e_*(\phi_2)-e_*(\phi_1)\ge20\varepsilon.
\]

The same fixed stationary policy must still be transported between the actual models. Each transition successor probability is 1-Lipschitz in phi, so occupancy L1 changes by at most 8|Delta phi|. Since q is constant and k is fixed, the scalar e=k^T z changes by at most

\[
 |e_{\phi_1}(\pi)-e_{\phi_2}(\pi)|\le16|\Delta\phi|
 \le1.6\varepsilon.
\]

Use the output event A={e_phi2(pi_hat)>e_*(phi1)+10epsilon}. Success at model 1 implies its complement; success at model 2 implies A. The event uses a fixed alternative only in the proof, not an oracle in the learner. This separates the success sets of **all** stationary policies, not just the facet construction.

### 5.3 Information and tube scope

All row probabilities lie in [.1,.9], and |Delta phi|=100epsilon sqrt(eta). Thus each ordered Bernoulli row divergence is at most

\[
 \operatorname{kl}(P_{\phi_1}^{sa},P_{\phi_2}^{sa})
 \le(\Delta\phi)^2/.09<120000\eta\varepsilon^2.
\]

The standard adaptive change-of-measure inequality proves the lower bound. The principle is the same as [Kaufmann, Cappe and Garivier (2016), Lemma 1](https://www.jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf); it is not a new information inequality.

This family genuinely lies in a **narrow** positive-calibration tube:

\[
 0<s_\phi-\ell\le\phi/\sqrt2\le\eta/(100\sqrt2),\quad
 b=\sqrt3\kappa/c_-<\eta/50.
\]

The own-critical ray is already eta-safe. Unlike the preceding wide-tube hard pair, the difficult optimum is an off-axis facet point and its normal sensitivity is 1/sqrt(eta), rather than an unsafe-ray axial cap with sensitivity 1/eta. The normal hard models depend on eta and epsilon. The result does not say that every eta-safe near-critical problem, or every fixed performance tolerance, has this product cost.

For bounded rewards 1/2+.2R, eta_real=.2eta and epsilon_real=.2epsilon. The explicit ranges become eta_real<=2e-7 and epsilon_real<=3sqrt(.2)/40000 *sqrt(eta_real), and the denominator becomes 15000000 eta_real epsilon_real^2. q=.25 makes the whole normalized ambiguity class compatible with this bounded reward transformation.

## 6. What is resolved

The anisotropic transfer removes an artificial nonvanishing calibration envelope and preserves the SAME full eta-safe optimum with varying q. It exposes a required normal resolution epsilon sqrt(eta). The lower construction proves that the corresponding joint product obstruction actually occurs even with b<eta/50 in the same MDP/proxy/q/correlation family, for an explicit conservative small-eta/small-epsilon range. In that range epsilon<<sqrt(eta), eta^-1 epsilon^-2 dominates eta^-2, matching the conditional upper dependence in eta and epsilon up to constants/logarithms.

This is not a uniform minimax theorem over arbitrary MDPs with a computationally efficient algorithm, a sharp-constant claim, or proof that the specific experimental parameter box contains these hard models. The lower is fixed-q, which is a valid subclass of the varying-q upper class. It establishes statistical necessity in a subclass; it does not independently validate an empirical confidence construction or bank-selection method. Prior comparison, optimization certificates and practical constants remain separate questions.
