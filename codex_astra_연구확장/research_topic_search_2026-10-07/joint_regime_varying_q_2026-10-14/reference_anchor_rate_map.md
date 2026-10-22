# Reference-anchor upper bound and the conditional rate map

2026-10-15. Short proof supplement. Existing theory, code, numerical results and protocols remain immutable. This is a standard reference/Slater-margin mixing argument, not a new estimation or optimization technique.

## 1. What already existed

`research_reset_2026-10-13/eta_safe_learning_upper_bound.md`, Section 3, already proves the scalar 3-state special case: tighten safety by a uniform utility error e, shrink a true optimizer toward the reference, and obtain `4e + 2Me/(eta+e)` regret excess. Its Section 2 gives a confidence-interval variant. The general occupancy result below uses the same argument, replacing the scalar positive-utility bound M with a uniform whitened-occupancy bound Z. The later exact-critical and near-critical proofs use a more useful nonreference ray anchor and geometric transfer; those are different refinements of this baseline.

## 2. General reference-anchor theorem

Fix the valid state-action pairs, initial distribution, discount, known stationary reference policy, known raw proxy, and public correlation interval I. Let P and Q be true and nominal stochastic transition models. They share the full stationary policy class. Their reference occupancies q(P),q(Q) and proxy normalizations are recomputed within their respective models; q is not supplied by an oracle.

Assume the reward geometry is well defined, both models have q_i>=q0>0, and a valid uniform actual-deployment bound is available:

\[
 \sup_{\pi,r\in I}|F_r(P,\pi)-F_r(Q,\pi)|\le L_F e=:\Delta.
\]

The existing raw-proxy variance floors and discounted-occupancy bounds give one conservative L_F. No fixed-critical or near-critical promise, positive axial floor, or reduction of the correlation interval to its endpoints is required here. The bound must include changing q and proxy normalization; holding either fixed would be a different assumption.

Define the full comparator and regret in each model:

\[
 V_r(M)=\max_{\pi'}F_r(M,\pi'),\qquad
 \mathcal R_M(\pi)=\sup_{r\in I}\{V_r(M)-F_r(M,\pi)\}.
\]

Let R_eta^*(P) be the true full-regret optimum subject to F_r(P,pi)>=-eta for every r in I. The uniform bound implies |V_r(P)-V_r(Q)|<=Delta and |R_P(pi)-R_Q(pi)|<=2Delta. These statements transport the full comparator, not just the candidate's value.

Suppose eta>0 and 0<=Delta<=eta, and put beta=eta-Delta. Obtain a **feasible**, globally xi-suboptimal solution of the nominal full beta-safe problem. Deploy its stationary policy pihat in P. Then

\[
 \boxed{\min_{r\in I}F_r(P,\widehat\pi)\ge-\eta,}
\]
\[
 \boxed{\mathcal R_P(\widehat\pi)-R_\eta^*(P)
 \le4\Delta+\frac{2Z\Delta}{\eta+\Delta}+\xi,
 \qquad Z=\sqrt{1/q_0-1}.}
\]

**Proof.** Actual safety follows immediately from nominal beta-safety and the uniform Delta bound. Let pi* be a true eta-safe full optimizer, and evaluate that same stationary policy in Q. Its nominal occupancy mu_Q* is eta+Delta-safe for every r, and its nominal regret is at most R_eta^*(P)+2Delta.

Mix in Q's occupancy polytope with its own reference occupancy:

\[
 \widetilde\mu=(1-\lambda)\mu_Q^*+\lambda q(Q),
 \qquad\lambda=\frac{2\Delta}{\eta+\Delta}\in[0,1].
\]

Since z=(mu-q)/sqrt(q), this mixing scales z by 1-lambda. The robust value `F_r=r x-sqrt(1-r^2)y` is positively homogeneous in z, so F_r(tilde_mu)=(1-lambda)F_r(mu_Q*)>=-beta simultaneously for all r. Concavity would also suffice. A convex combination of **occupancies** is feasible and can be converted to a stationary policy. No linearity of occupancy in mixed action probabilities is assumed.

Every full regret is nonnegative. The reference has F_r(q)=0, so its regret is sup_r V_r(Q). For every feasible occupancy,

\[
 F_r\le\sqrt{x^2+y^2}=\|z\|\le Z,
 \qquad \mathcal R_Q(q)\le Z.
\]

Indeed ||z||^2=sum_i mu_i^2/q_i-1<=1/q0-1. Convexity of full regret therefore bounds the mixing cost by lambda Z. Nominal global xi-optimality and one more actual-deployment regret transfer of 2Delta prove the displayed bound. The case Delta=eta is valid: beta=0 and lambda=1. The case Delta=0 has lambda=0. The reference guarantees feasibility in both models.

An approximate objective solve adds xi only if its safety constraints are separately satisfied. Local convergence or an uncertified finite candidate bank is not a guarantee of global xi-optimality relative to the full class.

## 3. Statistical implication and what it does not prove

With xi<=epsilon/2, one sufficient error resolution is

\[
 e\le\min\left\{\frac\eta{L_F},
 \frac{\varepsilon}{2L_F(4+2Z/\eta)}\right\}.
\]

For fixed finite dimension, discount and public floors, a valid root-sample-size uniform transition estimate therefore gives the conservative sufficient dependence

\[
 \widetilde O(\eta^{-2}\varepsilon^{-2})
\]

for eta,epsilon<=1. The tilde suppresses confidence and fixed-dimensional logarithms; total row count and all geometric constants still matter. An empirical model must satisfy the conditions needed for the uniform bound, or an appropriate confidence-set/class projection must establish them. Global nominal optimization is another assumption. This is not a newly efficient general algorithm or a practically tight sample estimate.

The reference is exactly zero-safe and has margin eta in the relaxed constraint F_r+eta>=0. The inverse-margin loss in the mixing proof is the standard Slater phenomenon. The earlier [Vaswani–Yang–Szepesvari constrained-MDP result](https://arxiv.org/html/2206.06270) is close prior for inverse-square accuracy and Slater-margin dependence; the present nonlinear correlated-reward setup is checked directly rather than assumed to inherit every theorem of that paper.

## 4. Three distinct regimes, not one unconditional rate claim

All rows below retain true actual deployment and the same full eta-safe regret comparator. Statements about rates are conditional on the listed model assumptions and on valid inference/global optimization. Upper and lower constants and explicit parameter ranges must be kept with their source theorem.

| Model uncertainty regime | Proved sufficient upper dependence | Proven obstruction and scope |
|---|---|---|
| Known exact critical class: s(P)=ell, with class-valid nominal model | `eta^-1 + epsilon^-2`, from arbitrary-policy quadratic geometric transfer and the nonreference ray anchor | The orientation subclass has an `eta^-1` lower bound for fixed performance tolerance in its explicit range. This does not prove a sharp joint epsilon dependence or a complete general minimax theorem. |
| Narrow normal uncertainty: b=Z kappa/c_-<=rho eta, with feasible positive ray anchor | Anisotropic transfer requires geometric error `epsilon_g≲min(sqrt(eta),epsilon)` and critical-scalar error `e_n≲min(eta,epsilon sqrt(eta))`. If the public prior already resolves e_n, the additive upper survives; otherwise a root-n normal estimate gives a sufficient `eta^-2 + eta^-1 epsilon^-2` term. | The new **off-axis** hard pair has b<eta/50 and lower bound `eta^-1 epsilon^-2`, for normalized `eta<=1e-6` and `epsilon<=7.5e-5 sqrt(eta)`. In that small-epsilon range the product term dominates eta^-2. It rules out a universal additive joint upper over this narrow tube, without implying that every fixed instance is equally hard. |
| Wide normal uncertainty with an active axial safety cap | General reference-anchor upper `eta^-2 epsilon^-2` above | The same-family cap hard pair gives `eta^-2 epsilon^-2` for normalized `eta<=1/300`, `epsilon<=.02`. Its maximum positive own-critical ray is unsafe, so it is outside the b<eta positive-anchor regime. This realizes a familiar active-constraint/Slater mechanism. |

The exact-critical model class, the narrow tube and the wide active-cap subclass impose different information promises. The rates cannot be compared while silently changing these promises. The narrow lower is a fixed-q subclass and therefore also obstructs a broader varying-q theorem containing it; it is not a separate empirical validation of varying-q inference.

The tiny lower-bound range **does not overlap** the current experiment `eta=.003, epsilon=.02` in normalized units. It also does not overlap if those numbers are bounded-reward units subsequently converted by the stated .2 scale. The earlier wide hard pair has its own normal-prior inclusion requirement: the frozen `|phi|<=.006, eta=.003` box does not contain that particular pair. No old experimental parameter range has been changed to fit either lower construction.

These are compatible structural upper/lower results, not an exhaustive classification of all reward ambiguity sets, MDPs, correlations, computational models or joint accuracy regimes. No novelty claim attaches to reference mixing, union bounds or the information inequality.

## 5. Verification scope

The companion JSON records exact rational checks of the mixing weight and safety budget, finite-dimensional deterministic checks of positive homogeneity/regret convexity/reference regret bounds, hashes of this note and the prior files read, and preservation of the frozen anisotropic proof package. The finite calculation uses a declared finite correlation/comparator set only to test the algebra; the analytic proof above is what covers the full continuum and full stationary class. It generates no environment observations, policy training or coverage data.
