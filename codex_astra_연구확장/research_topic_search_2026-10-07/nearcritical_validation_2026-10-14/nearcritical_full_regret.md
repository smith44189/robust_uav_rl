# Near-critical calibration: actual max-ray safety and full-regret bounds

2026-10-14 · New deterministic theorem and independent arithmetic checks.
Earlier orientation artifacts remain unchanged. No environment samples are generated here.

## 1. Result and the qualification on O(η)

Fix the public correlation interval I=[ℓ,h], with 0<ℓ<h≤1. In the known model class, the true critical correlation s(P)=√(1−c(P)²) obeys

\[
|s(P)-\ell|\le\kappa\le\kappa_0,
\qquad 0\le\kappa_0<\min\{\ell,h-\ell\}.
\]

The class has a fixed known raw proxy and reference policy, but **unknown, varying reference occupancy q(P)**. As before, assume public uniform floors q_i(P)≥q0>0 and proxy standard deviation σ(P)≥σ0>0, finite state/action sets, a known initial distribution, γ∈(0,1), and generative access to every transition row. Thus

\[
s_-=\ell-\kappa_0>0,\quad s_+=\ell+\kappa_0<h,\quad
c_-:=\sqrt{1-s_+^2}>0.
\]

The learner uses plain empirical Phat, computes qhat and proxy normalization from that model, takes its maximum feasible projected ray, converts the occupancy to a stationary policy, and deploys that policy in the true P. **Phat need not belong to the near-critical class.** The algorithm does not receive true q, s, or a true policy optimum.

Write εP=max_i||Phat_i−P_i||1. Let the constants Csafe,Cmodel,ξ0,Z,g0 below be fixed public class constants. Define

\[
b:=Z\kappa/c_-,\qquad
C_{crit}:=\frac{a_{max}}{g_0}
\sqrt{\frac{2s_+Z}{c_-}+\frac1{c_-^2}},
\quad a_{max}=h\sqrt{1-s_-^2}-\sqrt{1-h^2}\,s_->0.
\]

On the model-error event εP≤ξ0, the actual deployed max-ray policy satisfies

\[
\boxed{-F_\ell(\widehat\pi;P)
\le C_{safe}\varepsilon_P^2+b.}\tag{S}
\]

For every η≥0 with η+b≤1, its full public-interval regret obeys

\[
\boxed{\mathcal R_{I,P}(\widehat\pi)-\mathcal R^*_{I,\eta}(P)
\le C_{model}\varepsilon_P+C_{crit}\sqrt{\eta+b}+2b.}\tag{R}
\]

Here R*I,η is the minimum **full-continuum robust-value regret against the full policy comparator class**, among policies safe to tolerance η over the public interval I in the same true model. It is not a fixed-gain target or a finite policy menu optimum.

Consequently, if a fixed ρ∈[0,1) satisfies

\[
\boxed{b\le\rho\eta,\quad\text{equivalently }\quad
\kappa\le\rho\,c_-\eta/Z,}\tag{C}
\]

the η⁻¹ sufficient sample dependence at fixed performance tolerance persists in a small-η regime. **Merely saying κ=O(η) is insufficient:** its constant must leave room in the safety budget. Section 7 gives a valid MDP where κ=2η and even the perfect-model maximum ray violates η-safety. No general η⁻¹ claim is made for the whole class with an arbitrary fixed O(η) coefficient.

## 2. Public constants and actual deployment

Use the finite-MDP setup and proven deterministic estimates of the previous `critical_class_full_regret.md` and `perturbation_classification.md`; their actual-deployment estimates did not require constant true c. For completeness, the constants can be chosen as follows. There are S states, n valid state-action pairs, and at most Amax actions per state. Let Rmax bound the absolute raw proxy and put

\[
B=\gamma/(1-\gamma),\quad \bar q=q_0/2,\quad
\bar\sigma=\sigma_0/\sqrt2,\quad\bar c=c_-/2,
\]
\[
W=2R_{max}/\bar\sigma,\quad
C_w=R_{max}/\bar\sigma+3R_{max}^3/\bar\sigma^3,
\]
\[
C_v=B\{W/(2\sqrt{\bar q})+C_w\},\qquad
C_A=\gamma+(\sqrt{A_{max}}+\gamma\sqrt n)B/(2\sqrt{\bar q}),
\]
\[
\lambda_0=(1-\gamma)\sqrt{\bar q/S},\quad
C_\Pi=2C_A/\lambda_0,\quad T=C_v+C_\Pi,
\quad C_u=2T/\bar c.
\]

The model-error condition

\[
\xi_{floor}=\min\{q_0/(2B),\sigma_0^2/(6R_{max}^2B),c_-/(2T)\}
\]

first gives qhat≥qbar and σhat≥σbar and then chat≥cbar. There is no circular estimate-floor assumption. If an empirical floor fails, the learner returns the reference; the stated event prevents fallback. The estimation model's own critical correlation may differ from both s(P) and ℓ.

For the true model, let uP be the unit projected proxy axis and let

\[
\tau(P)=\min_{i:u_{P,i}<0}\frac{\sqrt{q_i(P)}}{-u_{P,i}},\qquad
z_0=\tau(P)u_P.
\]

With tmin=√qbar, Z=√(1/qbar−1), g0=√qbar/Z, both true and estimated rays have length in [tmin,Z]. Every active denominator is at least g0. A comparison at a true-active and an estimated-active facet gives the Lipschitz bound even when facets tie:

\[
C_\tau=B/(\sqrt{\bar q}g_0)+2ZC_u/g_0.
\]

Set

\[
C_*=B\{2/\sqrt{\bar q}+Z/(2\bar q)\}+ZC_u,
\quad C_{model}=C_*+C_\tau,
\quad C_{safe}=C_*^2/(s_-t_{min}),
\]
\[
\xi_0=\min\{\xi_{floor},g_0/(2C_u),t_{min}/(2C_*)\}.
\]

For εP≤ξ0, the true deployed whitening zhat=D(P)⁻¹(μ(P,πhat)−q(P)) satisfies

\[
\|\widehat z-z_0\|\le C_{model}\varepsilon_P,
\qquad F_{s(P)}(\widehat z)\ge-C_{safe}\varepsilon_P^2.
\]

Its axial component along uP is positive. These estimates include the change of q and normalization and the occupancy change from deploying the same stationary policy under P rather than Phat. They do not substitute nominal occupancy for actual occupancy. The true whitening is an analysis object, not an input to inference.

## 3. Utility and full comparator changes when the interval moves

All calculations in the remainder fix one true model P. Let c=c(P), s=s(P), and J=[s,h]. Write

\[
F_r(z)=r x-\sqrt{1-r^2}\,y,
\quad x=v_P^Tz,\quad y=\sqrt{\|z\|^2-x^2},
\]
\[
V_r(P)=\max_{z\in\mathcal Z(P)}F_r(z),\qquad
\mathcal R_{L,P}(z)=\sup_{r\in L}\{V_r(P)-F_r(z)\}.
\]

Every feasible z has ||z||≤Z. Between ℓ and s the norm of the derivative of (r,−√(1−r²)) is 1/√(1−r²)≤1/c_-. Therefore

\[
|F_r(z)-F_{r'}(z)|\le Z|r-r'|/c_-.
\]

The same bound applies to Vr because its supremum is taken over the **same full occupancy set of this true P**. Each deficit Vr−Fr thus has Lipschitz constant at most2Z/c_- on the small changed interval. In particular

\[
|F_\ell(z)-F_s(z)|\le b.
\]

The correlation intervals I and J are nested. Consequently the full-regret difference has a common one-sided range over all policies:

\[
\begin{cases}
0\le\mathcal R_I(z)-\mathcal R_J(z)\le2b,&s\ge\ell,\\
-2b\le\mathcal R_I(z)-\mathcal R_J(z)\le0,&s\le\ell.
\end{cases}\tag{I}
\]

This step explicitly changes both the comparator value and the policy value. It does not assume that the true critical exact-safe optimum solves the public-interval problem.

## 4. Relaxing the safety set and the true-critical comparison

If a policy is η-safe over I, then Fℓ≥−η, so Fs≥−(η+b). Thus the public feasible set is contained in the true-critical feasible set with slack η′=η+b. This containment is enough; the sets need not be equal.

At the true critical correlation s, write z=αuP+e, where e is in the true flow kernel and perpendicular to uP. Then

\[
F_s(z)=c\{s\alpha-\sqrt{s^2\alpha^2+\|e\|^2}\}.
\]

For η′≤1, true-critical η′-safety gives

\[
\|e\|^2\le2s\alpha\eta'/c+(\eta'/c)^2
\le\left(2s_+Z/c_-+1/c_-^2\right)\eta'.
\]

An active maximum-ray coordinate yields α≤τ(P)+||e||/g0. The high utility is at most ah(s)α for α≥0, where

\[
a_h(s)=h\sqrt{1-s^2}-\sqrt{1-h^2}s,
\qquad 0<a_h(s)\le a_{max}.
\]

For negative α, high utility is nonpositive and does not improve on the reference. It follows that the best high utility with critical slack η′ exceeds the exact-safe ray's high utility by at most Ccrit√η′.

The exact-safe maximum ray is Pareto efficient. Its regret over **J=[s,h]** equals Vh−Fh(z0), by the comparator endpoint argument. Every policy's J-regret is at least its h-deficit. Therefore

\[
\mathcal R^*_{J,\eta'}\ge\mathcal R_J(z_0)-C_{crit}\sqrt{\eta'}.
\]

Also F_r is 1-Lipschitz in the true whitening z, uniformly over r, so

\[
\mathcal R_J(\widehat z)\le\mathcal R_J(z_0)+C_{model}\varepsilon_P.
\]

For an optimal public η-safe policy z*, combine its containment in the critical η′-safe set with (I). The difference

\[
[\mathcal R_I(\widehat z)-\mathcal R_J(\widehat z)]
-[\mathcal R_I(z^*)-\mathcal R_J(z^*)]
\]

is at most2b because both terms lie in the same one-sided interval of length2b. This proves (R). Applying the utility comparison to the learner's critical safety proves (S).

The learned policy has positive axial component and hence positive x. Its F_r is nondecreasing for r≥0, so (S) controls safety over the whole public interval. If safety is defined only by the low endpoint, its optimum agrees with the whole-interval optimum here: negative-axial policies are dominated at every r by the safe reference, and nonnegative-axial policies have their worst utility at ℓ.

## 5. Explicit fixed-sample sufficient guarantee

Use m independent next-state samples per valid state-action row. The sign-vector Hoeffding union gives

\[
\Pr\left\{\varepsilon_P>
\sqrt{2\{S\log2+\log(n/\delta)\}/m}\right\}\le\delta.
\]

Choose a fixed ρ∈[0,1) and assume b≤ρη. It suffices that

\[
0<\eta\le\min\left\{\frac1{1+\rho},
\frac{\varepsilon^2}{16C_{crit}^2(1+\rho)},
\frac{\varepsilon}{8\rho}\right\},\tag{E}
\]

where the last term is omitted for ρ=0, and

\[
\boxed{m\ge\left\lceil
2\{S\log2+\log(n/\delta)\}
\max\left\{\xi_0^{-2},
\frac{C_{safe}}{(1-\rho)\eta},
\frac{4C_{model}^2}{\varepsilon^2}\right\}
\right\rceil.}
\]

Then, with probability at least1−δ, the actual output is η-safe and its full public-interval regret is at most ε above the true public η-safe optimum. The performance proof allocates at most ε/4 to the square-root term, ε/4 to2b, and ε/2 to deployment/model error.

For fixed public constants and fixed ρ<1, the sufficient dependence is O((η⁻¹+ε⁻²)log(1/δ)) plus the explicit local-entry and dimension factors. The shrinking calibration class in (C) is part of the theorem, not an estimated assumption silently verified from noisy data. There is no η–ε jointly matching lower bound here. Existing exact-critical orientation lower bounds still apply to any class that contains that family, but they do not prove optimality over arbitrary larger near-critical classes.

## 6. Bounded reward units

Let real true rewards be .5+tZreward, with a fixed t>0 and t≤√q0/2. This embeds the whole standardized ambiguity class in [0,1], preserves correlation, and scales all improvement/regret quantities by t. Put breal=tZκ/c_-.

\[
-F_{\ell,real}(\widehat\pi)\le tC_{safe}\varepsilon_P^2+b_{real},
\]
\[
\mathcal R_{I,real}(\widehat\pi)-\mathcal R^*_{I,\eta_{real}}
\le tC_{model}\varepsilon_P
+C_{crit}\sqrt{t(\eta_{real}+b_{real})}+2b_{real}.
\]

For breal≤ρηreal, replace (E) by

\[
\eta_{real}\le\min\{t/(1+\rho),
\varepsilon_{real}^2/[16tC_{crit}^2(1+\rho)],
\varepsilon_{real}/(8\rho)\},
\]

and replace the sampling maximum by
{ξ0⁻², tCsafe/((1−ρ)ηreal), 4t²Cmodel²/εreal²}. The earlier scale .2 is not valid for every small-q generic class without this check.

## 7. A real safety floor, and why O(η) alone does not suffice

Suppose s(P)>ℓ. At the perfect-model maximum ray, even with infinitely many observations,

\[
F_\ell(z_0)=\tau(P)\{\ell\sqrt{1-s(P)^2}-\sqrt{1-\ell^2}\,s(P)\}<0.
\]

The bracket is zero at s=ℓ and its s-derivative for s≥ℓ is at most−1/√(1−ℓ²). Hence

\[
\boxed{-F_\ell(z_0)\ge
\sqrt{q_0}\,(s(P)-\ell)/\sqrt{1-\ell^2}.}
\]

This is an actual nonvanishing safety floor of this unmodified learner, not merely a loose confidence bound. The regret bound also retains O(√b)+O(b) terms, but those upper-bound remnants alone do not prove an unavoidable performance floor for every learner.

A valid example uses the earlier 2S2A base with γ=.8, uniform initial state and reference policy, q=.25, P0(next1)=(.2,.4,.6,.8), and fixed proxy v=(n+m)/√2. Rotate the row normal toward the old tangent by

\[
S_\phi=I+(\cos\phi-1)(nn^T+mm^T)
+\sin\phi(nm^T-mn^T),\quad E_\phi=E_0S_\phi.
\]

For 0≤φ≤.02 these are valid full-support transitions with the same q and raw proxy. Their unit projected axis is uφ=cosφ m−sinφ n,

\[
c_\phi=(\cos\phi-\sin\phi)/\sqrt2,
\quad s_\phi=(\cos\phi+\sin\phi)/\sqrt2.
\]

At public ℓ=1/√2, the exact maximum-ray loss is τφ sinφ. For a fixed positive φ it persists as the sample size tends to infinity. To show the coefficient issue directly, take sφ−ℓ=2η, equivalently φ=arcsin(ℓ+2η)−π/4, for η small enough that φ≤.02. Since τφ≥.5, the displayed floor is at least√2η>η. Thus κ=2η is O(η), yet perfect-model max-ray learning is not η-safe.

This counterexample concerns the unmodified max-ray rule. It is not a statement that learning is impossible at every fixed noncritical model. Shrinking or differently optimizing the ray changes the problem; near active safety caps, the previously identified normal-uncertainty/Slater sensitivity can return. Such a different learner needs a separate proof rather than being covered by (S)–(R).

## 8. Verification boundary

The accompanying code independently builds finite MDPs with varying q, computes true deployed occupancies, checks the critical geometry and interval comparisons, and verifies the normal-rotation counterexample. Its finite-menu checks use analytically maximized comparator differences over r; they are labeled finite-menu arithmetic and do not masquerade as global full-occupancy optimization. The theorem itself is the analytic proof above. The script records its source/proof hashes and verifies previous source/proof artifacts are unchanged. No transition observations, trajectories, training or new environment samples are generated.
