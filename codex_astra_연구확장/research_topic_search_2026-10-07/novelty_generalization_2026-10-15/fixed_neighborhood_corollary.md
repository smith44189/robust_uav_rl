# A fixed positive-width neighborhood retains the active-cap worst case

2026-10-15. Direct inclusion corollary of the frozen `calibration_robustness_2026-10-14/normal_hard_pair_same_family.md`. No new lower-bound technique, transition observations or changes to prior artifacts.

## Statement

Keep the same two-state/two-action setup: gamma=.8, uniform initial distribution and reference policy, fixed raw proxy `2V`, public correlation interval `[1/sqrt(2),.9]`, and the same correlated standardized-reward ambiguity definition. Let P0 have successor-state-1 probabilities `(.2,.4,.6,.8)`.

Define the maximum row-L1 distance

\[
 d(P,Q)=\max_{s,a}\sum_{s'}|P(s'|s,a)-Q(s'|s,a)|.
\]

For any **fixed** r>0, consider a declared model class containing the relative open neighborhood

\[
 \mathcal B_r(P_0)=\{P:\ P\text{ is a stochastic transition model},\ d(P,P_0)<r\}.
\]

The neighborhood is relative to stochastic transition matrices. All parameters except P remain as above. It is enough, more generally, that the declared class contain the two normal-family models below; the full-ball condition is a simple sufficient assumption. A class restricted to only two chosen unknown rows need not contain this ambient ball or this normal curve.

Set

\[
 \phi_r=\min\{.01,r/4\},\qquad
 \eta_r=\min\{1/300,(2/5)\sin\phi_r\}>0.
\]

For every 0<eta<=eta_r, 0<epsilon<=.02 and 0<delta<1/2, any algorithm that stops almost surely and is uniformly jointly eta-safe and epsilon-optimal for the **same-model full-policy/full-correlation eta-safe regret**, with failure probability at most delta throughout that class, obeys

\[
 \boxed{\sup_{P\in\mathcal B_r(P_0)}\mathbb E_P N
 \ge\frac{\operatorname{kl}(1-\delta,\delta)}
 {50000\eta^2\varepsilon^2}.}
\]

In fact the stated lower bound holds at each member of the explicit pair, not just at one unspecified model. For delta<=1/4 it implies the familiar worst-case `Omega(eta^-2 epsilon^-2 log(1/delta))` dependence. Output policies are stationary stochastic policies, with randomized selection allowed; history-dependent deployment or hidden deployment mixtures are different policy classes.

## Inclusion proof and constants

The frozen normal family is

\[
 E_\phi=E_0 S_\phi,\qquad
 P_\phi^T=(C-E_\phi)/\gamma,\qquad0\le\phi\le.01,
\]

where S_phi is the orthogonal normal-plane rotation. The two E0 rows have squared norm `66/125`. Since ||S_phi'||_op=1,

\[
 |\partial_\phi P_\phi(s'|s,a)|
 \le\sqrt{66/125}/(.8)=\sqrt{33/40}<1.
\]

There are two successor states and their probabilities sum to one. Therefore

\[
 d(P_\phi,P_\psi)\le2\sqrt{33/40}|\phi-\psi|
 \le2|\phi-\psi|.
\]

The existing hard pair uses

\[
 A_1=.4,\quad A_2=.4+10\varepsilon\le.6,
 \qquad\phi_i=\arcsin(\eta/A_i).
\]

Our eta bound implies `0<phi2<=phi1<=phi_r<=.01`. Hence

\[
 d(P_{\phi_i},P_0)\le2\phi_i\le2\phi_r\le r/2<r.
\]

Both models are strictly inside the **open** neighborhood. The r/4 definition intentionally leaves a factor-two inclusion margin; using a non-strict boundary inequality at r without further care would not prove open-ball membership.

All assumptions of the frozen lower theorem hold: eta<=1/300, epsilon<=.02, stochastic probabilities remain in [.19,.81], the reference occupancy is exactly q=.25 in both models, and the same raw proxy and correlation interval are used. Thus the existing all-stationary-output separation and adaptive Bernoulli information bound apply unchanged. No new testing or policy-separation argument is needed.

The learner may even be told the exact common q on this hard pair without distinguishing the models. In the larger neighborhood q normally varies; the lower bound does not assume an oracle revealing P through q. Full-support initial and reference distributions also keep every reference state-action occupancy positive in the stochastic universe.

## Instance-wise honesty/adaptation barrier at the critical model P0

There is also a stronger conclusion at this **particular true critical model**, not only at a moving worst-case pair. Keep the same radius and 0<eta<=eta_r, and let 0<epsilon<=.02. An algorithm required to be eta-safe with probability at least 1-delta throughout the normal interval [0,phi_r], and jointly eta-safe/epsilon-near-optimal at P0 with that confidence, satisfies

\[
 \boxed{\mathbb E_{P_0}N\ge
 \frac{\operatorname{kl}(1-\delta,\delta)}{100\eta^2}.}
\]

Uniform correctness throughout the whole neighborhood is stronger than these requirements, so implies this bound. For delta<=1/4 and fixed epsilon in (0,.02], the pointwise cost at P0 is Omega(eta^-2 log(1/delta)). It is not an epsilon^-2 lower bound at P0.

To prove this, compare P0 with only the alternative

\[
 \phi_1=\arcsin(\eta/.4)\le\phi_r\le.01.
\]

The strict `.01` inequality also follows from eta<=1/300 even if phi_r=.01. At P0 the maximum exact-safe ray has length tau0=sqrt305/21>.8 and h-slope a_h0=(.9-sqrt(.19))/sqrt2>.3. It is feasible for the eta-safe problem and has full regret V_h(P0)-a_h0 tau0. Therefore any epsilon-successful output at P0 must satisfy

\[
 F_h(P_0,\widehat\pi)\ge a_{h0}\tau_0-\varepsilon,
 \qquad\alpha_0(\widehat\pi)
 \ge\tau_0-\varepsilon/a_{h0}\ge11/15.
\]

This uses only the h-deficit lower bound on the candidate's full regret and the exact-safe ray as a feasible comparison; it does not substitute the exact-safe optimum for the requested eta-safe benchmark.

At the alternative, eta-safety alone implies alpha_phi1<=.4. The already proved **same deployed stationary policy** transport bound gives

\[
 \alpha_0(\pi)\le\alpha_{\phi_1}(\pi)+18\phi_1
 <.4+.18=.58
\]

for every policy safe in the alternative. Thus the output event `{alpha0(pihat)>2/3}` has probability at least 1-delta under P0 and at most delta under P_phi1. This is a separation of all stationary output policies, not just axis learners. Performance correctness at the alternative is not needed.

The inverse-sine derivative on [0,.01] implies phi1<3eta. Using transition probabilities in [.1,.9], every ordered row divergence needed from P0 satisfies

\[
 \operatorname{kl}(P_0^{sa},P_{\phi_1}^{sa})
 \le\phi_1^2/.09\le100\eta^2.
\]

The standard adaptive change-of-measure inequality proves the displayed expected-sample lower bound at P0. Exact common q still cannot distinguish these models. Under bounded reward scale .2, the denominator is `2500 eta_real^2`, with epsilon_real<=.004 and eta_real<=.2eta_r.

The learner is not told that the true model is exactly critical. It must be honest over the declared normal uncertainty class. A learner explicitly promised the exact-critical class has a different information assumption, so its faster guarantee is not contradicted. The result shows that an honest wider-class learner cannot uniformly retain that faster eta dependence even at this P0 merely because the true model happens to lie on the critical set. It is a standard nearby-alternative adaptation obstruction instantiated in this problem, not a new general adaptation principle or a claim about every critical instance.

## Consequence for structural promises

The radius r does not shrink with eta or epsilon. For any fixed positive r, eta_r is positive, and the hard models approach P0 as eta tends to zero. Therefore an `O(eta^-1+epsilon^-2)` uniform sample guarantee for the exact-critical class cannot remain valid on **every model in a fixed positive-width ambient misspecification neighborhood** of that class. At a fixed epsilon in (0,.02], the lower bound grows as eta^-2, whereas that faster expression grows only as eta^-1.

The narrow normal regime also uses an accuracy-dependent promise: its calibration width is controlled relative to eta, and its favorable additive subregime needs additional normal-resolution conditions relative to epsilon sqrt(eta). A fixed positive-width ambient neighborhood does not supply those promises. The active-cap pair has maximum-ray safety loss greater than eta and is outside the b<eta safe-ray-anchor regime, even though it converges to the exact-critical model in ordinary transition distance.

This does not say that every fixed nonzero phi, every model in the neighborhood, or every finite experiment requires the worst-case number of samples. The hard models depend on eta and epsilon. It does not imply that any observed algorithm must fail at the existing experimental budgets or tolerances. Nor does it show that the proposed two-unknown-row experiment automatically contains this normal-family pair; inclusion in that lower-dimensional parameterization would need its own proof.

The research implication is narrower and concrete: a fast guarantee must state which critical/normal directions are known, excluded, estimated sufficiently accurately, or restricted by an accuracy-dependent prior. Treating a fixed open misspecification neighborhood as harmless would lose the theorem's main structural condition. This is a limitation on uniform claims, not evidence that useful instance-dependent methods or finite-budget experiments are impossible.

For bounded rewards `1/2+.2R`, replace eta_real=.2eta and epsilon_real=.2epsilon. The sufficient neighborhood range becomes eta_real<=.2eta_r and epsilon_real<=.004, while the denominator is `31,250,000 eta_real^2 epsilon_real^2`. The neighborhood radius remains a transition-probability quantity and is not reward-scaled.

## Verification scope

The companion checker reconstructs the normal family independently, verifies the exact Lipschitz coefficient, checks strict inclusion for several radii and accuracy pairs at high precision, and records the frozen input hashes. It generates no transitions and does not repeat or replace the original lower-bound proof. This is an elementary inclusion corollary of the already proved active-cap construction, not an additional novel exponent or information-theoretic principle.
