# Near-critical transfer relative to the SAME full eta-safe optimum

2026-10-14. Analytic extension of `geometry_safe_transfer.md`, with a calibration-dependent performance term. No previous artifacts are changed. This is not a replacement of the eta-safe comparator by an exact-safe ray comparator, and not a general joint minimax-rate claim.

## 1. Public class and geometry

Keep the finite discounted MDP, fixed raw proxy R, fixed reference policy, known initial distribution, public correlation interval [ell,h], and generative access assumptions. The true and nominal models P,Q lie in a known class with

\[
 |s(M)-\ell|\le\kappa,\qquad s_-:=\ell-\kappa>0,
 \quad s_+:=\ell+\kappa<h<1.
\]

Here c(M)=||Proj_{K(M)}v(M)|| and s(M)=sqrt(1-c(M)^2) are derived from each model, not supplied by an oracle. The class has public floors q_i(M)>=q0>0 and sigma(M)>=sigma0>0. Define

\[
 c_-:=\sqrt{1-s_+^2},\quad c_+:=\sqrt{1-s_-^2},\quad
 Z:=\sqrt{1/q_0-1},\quad b:=Z\kappa/c_-.
\]

Write z=D^{-1}(mu-q)=alpha u+e, with u the model's own projected unit axis and e perpendicular to u. Then x=c alpha, y^2=s^2 alpha^2+||e||^2. The model's own-critical utility is

\[
 G_M(z):=F_{s(M)}(z)=c\{s\alpha-\sqrt{s^2\alpha^2+\|e\|^2}\}\le0.
\]

The actual safety objective still uses the **fixed public** interval [ell,h]. For every feasible occupancy, not only a ray,

\[
 \boxed{|F_\ell(M,\pi)-G_M(\pi)|\le b.}
\]

Indeed |partial_r F_r|<=||z||/sqrt(1-r^2)<=Z/c_- between ell and s(M). For alpha>=0, x>=0 and min_{r in [ell,h]} F_r=F_ell. The positive axial condition will be stated for arbitrary candidates and proved for full regret optima.

All regret definitions retain the full stationary comparator and the full continuous correlation interval in the **same model**:

\[
 \mathcal R_M(\pi)=\sup_{r\in[\ell,h]}\{V_r(M)-F_r(M,\pi)\},
 \qquad V_r(M)=\max_{\pi'}F_r(M,\pi').
\]

R_t^*(M) is the minimum of this regret subject to public full-interval t-safety.

## 2. Actual-deployment transfer with varying critical value

Let epsilon_P=max_j ||P_j-Q_j||_1. The earlier q-varying occupancy bounds remain valid:

\[
 \|z_P^\pi-z_Q^\pi\|\le L_z\varepsilon_P,\qquad
 |F_r(P,\pi)-F_r(Q,\pi)|\le L_F\varepsilon_P,
\]

uniformly over all stationary policies and r. Thus full comparator and regret changes are bounded by LF epsilon_P and 2LF epsilon_P respectively. These are same-policy **actual occupancy** statements, including reference occupancy and raw-proxy normalization changes.

For explicit constants, use B=gamma/(1-gamma), the earlier Cv and C_A with q0,sigma0, lambda0=(1-gamma)sqrt(q0/S), and C_Pi=2 C_A/lambda0. Set

\[
 L_c=C_v+C_\Pi,\quad L_s=(c_+/s_-)L_c,\quad C_u=2L_c/c_-,
\]
\[
 L_\alpha=L_z+ZC_u,\qquad L_e=L_z+2ZC_u.
\]

The factor 2 in Cu now allows the projected norm c to change. Then |cP-cQ|<=Lc epsilon_P, |sP-sQ|<=Ls epsilon_P and the corresponding alpha/e differences are bounded by Lalpha/Le times epsilon_P.

Suppose a nominal occupancy has alphaQ>=a0>0, is public t-safe, and t+b<=1. Its own-critical loss is at most t+b, so

\[
 \|e_Q\|\le K_e\sqrt{t+b},\qquad
 K_e=\sqrt{2s_+Z/c_-+1/c_-^2}.
\]

If epsilon_P<=a0/(2Lalpha), actual alphaP>=a0/2. Interpolate the coordinates (c,s,alpha,e) between their two model-specific values. Although these interpolated coordinates need not themselves describe a model, the scalar formula G=c(s alpha-sqrt(s^2 alpha^2+||e||^2)) is defined there. Along that segment,

\[
 \|\partial_eG\|\le2c_+\|e\|/(s_-a_0),\quad
 |\partial_\alpha G|\le2c_+\|e\|/a_0,
\]
\[
 |\partial_cG|\le\|e\|,\qquad
 |\partial_sG|\le(c_+/s_-)\|e\|.
\]

Define

\[
 K_d=\frac{2c_+}{a_0}(L_\alpha+L_e/s_-)+L_c+c_+L_s/s_-,
 \quad A=K_dK_e,\quad D=K_dL_e.
\]

Gradient integration proves the own-critical transfer bound and then the public safety bound:

\[
 |G_P-G_Q|\le A\sqrt{t+b}\,\varepsilon_P+D\varepsilon_P^2,
\]
\[
 \boxed{|F_\ell(P,\pi)-F_\ell(Q,\pi)|
 \le d(t):=\min\{L_F\varepsilon_P,
 A\sqrt{t+b}\,\varepsilon_P+D\varepsilon_P^2+2b\}.}
\]

The second alternative explicitly accounts for the two calibration defects. The first is the ordinary uniform value-transfer bound. Keeping this minimum matters: it ensures the bound tends to zero as model error tends to zero even when kappa is fixed. The constant 2b is a coarse uniform envelope, not an irreducible statistical error.

This proves arbitrary near-safe nominal-policy transfer. It does not assume maximum-ray policies or identical nominal and true occupancies. The axis-specific derivative cancellation alone does not remove first-order public calibration sensitivity when s(P) changes.

## 3. A b-safe interpolation anchor and the full-optimum axial floor

In model M let tau be the maximum positive own-critical axis length and z_ray=tau u. As before, tmin:=sqrt(q0)<=tau<=Z. Write

\[
 a_h(M)=h c(M)-\sqrt{1-h^2}s(M),
\]
\[
 a_-:=h c_- -\sqrt{1-h^2}s_+>0,\qquad
 a_+:=h c_+ -\sqrt{1-h^2}s_->0.
\]

The ray is public b-safe, since G_M(z_ray)=0 and its public lower utility is at least -b. It remains Pareto efficient in (x maximized,y minimized). Therefore its full continuum regret is the maximum of the two endpoint deficits. Its low-endpoint deficit is at most b:

* If ell<=s(M), every feasible F_ell<=0, V_ell=0, and the ray has F_ell>=-b.
* If ell>=s(M), every F_ell<=b while the positive ray has F_ell>=0.

Consequently, with H_h=V_h(M)-a_h(M)tau>=0,

\[
 \boxed{H_h\le\mathcal R_M(z_{ray})\le H_h+b.}
\]

For any t>=b, a full t-safe optimum has regret no larger than this feasible anchor. Any globally xi-suboptimal full t-safe solution hence satisfies

\[
 F_h\ge a_h\tau-b-\xi,\qquad
 \alpha\ge\tau-(b+\xi)/a_h.
\]

If b+xi<=a_- tmin/2, its axial component is at least tmin/2. This is a consequence of the **public full-regret objective**, not an imposed ray or floor restriction on the comparator.

For any public t-safe occupancy with t+b<=1, own-critical (t+b)-safety gives ||e||<=Ke sqrt(t+b). The active-ray-facet argument yields alpha<=tau+||e||/g0, where g0=sqrt(q0)/Z. Using the h-deficit as a lower bound on every policy's regret gives

\[
 \boxed{\mathcal R_M(z_{ray})-R_t^*(M)
 \le C_{gap}\sqrt{t+b}+b,\qquad C_{gap}=a_+K_e/g_0.}
\]

For t>=b the left side is nonnegative. The ray is used as a feasible interpolation anchor; R_t^* is not replaced by ray performance.

## 4. Same-eta full-regret theorem

Take a0=tmin/2, 0<eta<=1/2, epsilon_P<=a0/(2Lalpha), and set

\[
 \Delta=d(\eta),\qquad \beta=\eta-\Delta.
\]

Require 0<=b<eta and Delta<=eta-b, so beta>=b, and b+xi<=a_- tmin/2. The strict b<eta also keeps the interpolation denominator positive when model error is zero. Obtain a nominal public beta-safe occupancy with full continuum regret at most R_beta^*(Q)+xi, and deploy its stationary policy in P. Then

\[
 \boxed{\min_{r\in[\ell,h]}F_r(P,\widehat\pi)\ge-\eta,}
\]
\[
 \boxed{\mathcal R_P(\widehat\pi)-R_\eta^*(P)
 \le4L_F\varepsilon_P+\xi+
 \frac{2\Delta}{\eta+\Delta-b}
 \left\{C_{gap}\sqrt{\eta+\Delta+b}+b\right\}.}
\]

**Proof.** The nominal full near-optimum has the axial floor from Section 3. Transfer its beta-safety using the monotonicity d(beta)<=d(eta)=Delta. This yields actual eta-safety and preserves positive alpha, so the lower public endpoint controls the entire interval.

For performance, take a true full eta-safe optimum pi*. It also has the axial floor and becomes (eta+Delta)-safe in the nominal model when its same stationary policy is actually evaluated there. Its nominal regret is at most R_eta^*(P)+2LF epsilon_P.

Mix its nominal occupancy with the nominal b-safe ray occupancy at weight

\[
 \lambda=\frac{2\Delta}{\eta+\Delta-b}\in[0,1].
\]

Concavity of F_ell gives loss at most (1-lambda)(eta+Delta)+lambda b=eta-Delta=beta. Both components have positive alpha. Convexity of full regret and Section 3 show that this mixture increases regret by at most lambda[Cgap sqrt(eta+Delta+b)+b]. The condition eta+Delta+b<=2eta<=1 makes that bound applicable. Nominal global optimality with error xi and a second same-policy full-regret transfer prove the claim.

The mixture is in one model's occupancy polytope, and is subsequently converted to a policy. Occupancy is not assumed linear in mixed action probabilities. Both comparator changes are included in the term 4LF epsilon_P. The target is exactly the same public eta and the same true full policy class on both sides.

## 5. What rate is and is not obtained

The theorem itself allows any b<eta for which Delta<=eta-b, using the minimum with LF epsilon_P. A simpler geometry-dominated corollary chooses a public rho<1/3 with b<=rho eta. Select k>0 and rho_D<1-rho such that

\[
 A\sqrt{1+\rho}\,k+Dk^2+2\rho\le\rho_D.
\]

If epsilon_P<=k sqrt(eta), then Delta<=rho_D eta and all tightening budgets are feasible. Define

\[
 H=\frac{2}{1-\rho}
 \{C_{gap}\sqrt{1+\rho_D+\rho}+\rho\},\qquad
 C_{perf}=4L_F+H\{A\sqrt{1+\rho}+Dk\}.
\]

The performance bound becomes

\[
 \boxed{\mathcal R_P(\widehat\pi)-R_\eta^*(P)
 \le C_{perf}\varepsilon_P+\xi+\frac{2Hb}{\sqrt\eta}.}
\]

Therefore the sufficient dependence `O(eta^-1 + epsilon_perf^-2)` follows under the additional public calibration-resolution condition

\[
 b\le\varepsilon_{perf}\sqrt\eta/(6H),
 \quad\xi\le\varepsilon_{perf}/3,\quad
 \varepsilon_P\le\varepsilon_{perf}/(3C_{perf}),
\]

together with the entry and safety conditions above. Constants include the declared class geometry and can be large. When kappa=0, this recovers the preceding exact-critical result. If b is a fixed fraction of eta, this argument covers sufficiently small eta relative to a fixed performance tolerance, but **does not prove the additive rate over every joint eta–epsilon regime**. In particular, the residual b/sqrt(eta) cannot simply be discarded.

The minimum with LF epsilon_P gives a fallback with no asymptotic calibration floor. For example, with b<=rho eta for any fixed rho<1, an error of order min{eta, epsilon_perf sqrt(eta)} is sufficient after constants and solver error are included. Ordinary root-n model estimation then gives the more conservative sufficient dependence `eta^-2 + eta^-1 epsilon_perf^-2`. This is an upper bound from this proof, not a new minimax lower bound or an optimality claim.

The extra b/sqrt(eta) in the geometry-dominated corollary is thus a limitation of its coarse calibration envelope at finite data, not a proof of unavoidable error at infinite data. Conversely, no argument here establishes an unrestricted additive joint rate merely from kappa=O(eta).

## 6. The b>eta boundary and negative controls

Because b is an upper bound, b>eta alone does not prove that a particular policy or model is unsafe. It means the stated ray-anchor guarantee may no longer be feasible. There are actual normal-calibration models where the ray's loss exceeds eta even with the model known exactly.

In the existing 2S2A family, use E=E_BASE S_phi R_theta, where R_theta fixes the proxy and S_phi rotates the normal/axis plane with

\[
 s=(\cos\phi+\sin\phi)/\sqrt2,\qquad
 c=(\cos\phi-\sin\phi)/\sqrt2,
 \quad\ell=1/\sqrt2.
\]

The own-critical ray has the exact public coefficient a_ell=-sin(phi), so its public loss is tau sin(phi) for phi>0. If tau sin(phi)>eta, the ray is unsafe even with zero model error. The full eta-safe optimum may need to shrink its axial gain. In addition, deploying an exact-critical nominal ray into a small positive normal perturbation generally has first-order public loss in phi, not only quadratic loss. Both facts prevent dropping the calibration term from the transfer theorem.

These are actual geometric counterexamples to an unqualified ray guarantee or an unqualified quadratic public-error claim. They are not, by themselves, a new statistical lower bound for every near-critical class. The previously proved normal-family lower bound has its own raw-proxy, access and range conditions and must be cited with those scopes rather than imported automatically into this 2S2A construction.

## 7. Computation and experimental scope

Statistical use needs a valid confidence event for model error and a nominal estimate inside the **declared near-critical class** with its floors. An empirical model may fail that condition. Minimum-distance class projection can give a theoretical error bound but is not asserted efficient for arbitrary MDPs. The full-optimum theorem also needs certified global optimization or an explicit xi bound. A finite candidate bank requires a separate full-optimum approximation/certification argument.

A continuous structured orientation-plus-calibration model can admit sharper interval certification than these general constants. Such a prototype would demonstrate that family only. Its q=.25 case is distinct from the analytic theorem allowing varying q. Population checks below generate no new transitions and cannot establish finite-sample coverage by themselves. Bounded reward units are obtained by scaling all utility/regret tolerances consistently; the whole normalized ambiguity set fits [0,1] if the affine scale is at most sqrt(q0)/2.

**Verdict:** the arbitrary-policy, same-public-eta-optimum extension is proved with an explicit calibration cost. Exact-critical assumptions can be relaxed, but the previous unconditional joint additive sufficient dependence cannot be claimed unchanged. The sharp sample dependence in the unresolved joint near-critical regime remains open in this package.
