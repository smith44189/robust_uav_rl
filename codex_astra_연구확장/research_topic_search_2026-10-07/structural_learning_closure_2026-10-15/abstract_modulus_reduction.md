# An optimizer-free reduction of the geometry-aware upper bound

2026-10-15. This note creates no new transition observations and changes no frozen artifact. It determines the mathematical structure of the existing upper proofs; it does not settle publication priority or literature novelty.

**Verdict.** The existing safety-transfer and SAME-eta performance upper bounds are direct specializations of differentiable-function bounds, a quadratic near-safe error bound, and convex interpolation with an anchor. They require no unique optimizer, KKT strong regularity, differentiable solution map, or new generic optimization/learning principle. The nontrivial assumptions must still be proved in this proxy/occupancy problem. The relevant problem-specific lemmas and all actual-deployment normalization changes are identified below. “Elementary specialization” does not imply that those assumptions hold for every constrained MDP or that a useful computational learner has already been supplied.

## 1. Abstract SAME-budget anchor theorem

For each model M let X_M be a compact convex occupancy set. A common stationary decision class Pi has an actual-deployment map pi -> T_M(pi) in X_M, and every occupancy in X_M is realizable by at least one decision. No differentiability or uniqueness of this realization is assumed.

For r in a compact public interval I, let F_{M,r}(x) be continuous and concave in x. Define

`S_M(x)=inf_r F_{M,r}(x)`,

`V_{M,r}=max_(x in X_M) F_{M,r}(x)`,

`R_M(x)=sup_r [V_{M,r}-F_{M,r}(x)]`,

`R_t^*(M)=min {R_M(x): x in X_M, S_M(x)>=-t}`.

S_M is concave and R_M is convex. The regret is nonnegative because its comparator is the full feasible set in the same model. These properties do not refer to an optimizer's derivative.

Take true P and nominal Q. Assume the following quantitative facts, with the two decision mappings evaluated on the **same** pi.

1. **Uniform value transport:** `sup_(pi,r)|F_{P,r}(T_P pi)-F_{Q,r}(T_Q pi)|<=v`. Consequently the full V values move by at most v and `|R_P(T_P pi)-R_Q(T_Q pi)|<=2v`.
2. **Restricted safety transport:** for the globally near-optimal nominal output and a true eta optimizer used below, t-safety and a stated coordinate-entry condition imply safety loss at most d(t). The nonnegative modulus d is nondecreasing on the required interval, and the same implication works in either direction. A sufficient stronger version is an absolute difference bound for S on all policies meeting that coordinate condition. The theorem does not presume this restriction for arbitrary policies without proof.
3. **Anchor:** Q has an occupancy a_Q with `S_Q(a_Q)>=-b`, and
   `R_Q(a_Q)-R_t^*(Q)<=M(t)` at `t=eta+Delta`, where M is nonnegative. This is an anchor-gap modulus, not a replacement of R_eta^*(P) by an anchor benchmark.
4. **Optimization and entry:** a feasible nominal beta-safe occupancy xhat has `R_Q(xhat)<=R_beta^*(Q)+xi`. Its actual stationary deployment and at least one true eta optimizer satisfy the entry conditions in item 2. Exact optima may be nonunique. Only one true optimum is needed, while the proxy geometry below actually supplies the entry condition for every such optimum.

Let `0<=b<eta`, `Delta=d(eta)`, `Delta<=eta-b`, and `beta=eta-Delta`. Suppose eta+Delta lies in the range of M and d. Then the policy realizing xhat in Q obeys

`S_P(T_P pihat)>=-eta`,

`R_P(T_P pihat)-R_eta^*(P) <= 4v + [2Delta/(eta+Delta-b)] M(eta+Delta) + xi`. **(A)**

**Proof.** Forward transfer uses d(beta)<=Delta. A true eta optimizer, evaluated as the same policy in Q, has safety at least `-(eta+Delta)` and regret at most `R_eta^*(P)+2v`. Denote its nominal occupancy by xstar_Q. In Q's occupancy polytope set

`lambda=2Delta/(eta+Delta-b)`, `xtilde=(1-lambda)xstar_Q+lambda a_Q`.

The assumptions ensure 0<=lambda<=1. Concavity gives

`S_Q(xtilde) >= -(1-lambda)(eta+Delta)-lambda b = -beta`.

Convexity of regret gives

`R_Q(xtilde)-R_Q(xstar_Q) <= lambda[R_Q(a_Q)-R_Q(xstar_Q)] <= lambda M(eta+Delta)`.

The last step uses feasibility of xstar_Q for the full `(eta+Delta)`-safe problem. Apply nominal xi-optimality and transfer the learned policy's full regret back to P, costing a second 2v. This proves (A). No solution path is differentiated, and no active constraint is required to be stable. If Delta=0, lambda=0. The strict b<eta avoids a zero denominator at b=eta,Delta=0.

A mixture of action probabilities is not used: the mixture is of occupancies within the **same** nominal model. Its stationary realization may be selected arbitrarily at states of zero nominal mass; the flow equation still realizes that occupancy. Actual deployment is handled by item 1/2, not by presuming its occupancy remains unchanged.

## 2. Why the safety modulus is a C1,1 calculation

Here C1,1 means a differentiable function with a Lipschitz gradient on the stated coordinate domain. Let x=(alpha,e), with alpha>=a0/2>0. Let C be the positive axis e=0. Suppose a safety function G_s has Hessian operator norm at most L_H on all required line segments, and

`grad_x G_s(alpha,0)=(a(s),0)`, `|a(s)|<=kappa/c_-`.

Assume a nominal t-safe point satisfies the quadratic near-safe error bound

`dist(x_Q,C)=||e_Q||<=K_e sqrt(t+b)`, **(EB)**

and actual same-policy coordinates satisfy

`|alpha_P-alpha_Q|<=L_alpha epsilon_g`, `||e_P-e_Q||<=L_e epsilon_g`.

Put `K_x=sqrt(L_alpha^2+L_e^2)`. If the derivative with respect to the calibration coordinate s is bounded by C_n and `e_n=|s_P-s_Q|`, Taylor's formula with a Lipschitz gradient gives

`|G_(s_P)(x_P)-G_(s_Q)(x_Q)|`

`<= L_H K_e K_x sqrt(t+b) epsilon_g + (L_H K_x^2/2) epsilon_g^2 + (kappa L_alpha/c_-) epsilon_g + C_n e_n`. **(B)**

Indeed, first hold s=s_Q fixed. Its gradient at x_Q differs from the gradient at `(alpha_Q,0)` by at most `L_H||e_Q||`. Taylor's remainder is at most `L_H||x_P-x_Q||^2/2`; the axis-gradient contribution involves only delta-alpha. Then change s at fixed x_P. This is a direct finite-segment bound; feasibility of interpolated coordinates is unnecessary.

If kappa=0, the safety gradient vanishes exactly on C. The `sqrt(t)*epsilon_g + epsilon_g^2` structure follows from (EB) and this cancellation. C1,1 **alone does not imply (EB)**: for example G=-e^4 has a different distance-to-loss exponent. The quadratic error bound is an explicit structural assumption, not a consequence of optimizer regularity.

For the proxy problem the public lower-endpoint utility is

`G_s(alpha,e)=ell sqrt(1-s^2) alpha - B_ell sqrt(s^2 alpha^2+||e||^2)`, `B_ell=sqrt(1-ell^2)`.

On `s in [s_-,s_+]`, `alpha in [a0/2,Z]`, the norm term's Hessian satisfies

`L_H=2 B_ell/(s_- a0)`.

This follows from `||D^2 ||A x||||<=||A||^2/||A x||`, with `A=diag(s,I)`, `||A||<=1`, and `||A x||>=s_- a0/2`. The remaining term is affine in x. Also

`a(s)=ell sqrt(1-s^2)-B_ell s`, `|a(s)|<=kappa/c_-`,

`|partial_s G_s| <= alpha[ell s/sqrt(1-s^2)+B_ell] <= Z/c_- = C_n`.

The last inequality includes the variation in `c=sqrt(1-s^2)`; c is not held fixed while changing s.

The existing coordinate-derivative proof has sharper/convenient constants

`K_d=2B_ell(L_alpha+L_e/s_-)/a0`,

`A_0=K_d K_e`, `D=K_d L_e`,

and the same bias `(kappa L_alpha/c_-)epsilon_g`. Since `b=Z kappa/c_-` and `b<=t+b<=1`, that bias is at most `(L_alpha/Z)sqrt(t+b)epsilon_g`. Thus the existing modulus

`d(t)=min{L_F epsilon_g, A sqrt(t+b)epsilon_g+D epsilon_g^2+C_n e_n}`,

`A=A_0+L_alpha/Z`, **(C)**

is precisely a coordinate version of (B), capped by ordinary uniform value transport. A generic Taylor implementation could instead use the larger `A=L_H K_e K_x+L_alpha/Z`, `D=L_H K_x^2/2`. The reduction does not claim the old constants are optimal.

## 3. Problem-specific assumptions and their quantitative realization

The following table covers the path from unknown transitions to actual-deployment and SAME-eta upper bounds. Constants are conservative uniform choices from the frozen proofs. Here n is the number of valid state-action pairs, S the number of states, Amax the largest action count, `Rmax=max|raw|`, `q_i>=q0`, `sigma>=sigma0`, `B=gamma/(1-gamma)`, and `Z=sqrt(1/q0-1)`. Model error is maximum transition-row L1 error, not error in nominal occupancies.

| Abstract requirement | Proxy/MDP realization and constants | Status and limitation |
|---|---|---|
| Common actual decision class and convex X_M | All stationary stochastic policies; discounted occupancy polytope `E_M mu=(1-gamma)rho`, mu>=0. Occupancy-to-policy realization at zero state mass is arbitrary. | Flow identity; no smooth inverse or optimizer uniqueness. |
| Actual occupancy and changing q | For the same fixed policy, both `||mu_P-mu_Q||1` and `||q_P-q_Q||1` are at most `B epsilon_g` by the discounted resolvent. | Must include both terms. Nominal occupancy comparison alone is insufficient. |
| Changing whitening | `L_z=B[2/sqrt(q0)+Z/(2q0)]` bounds `||z_P-z_Q||`. | Requires a uniform reference-support floor; deteriorates near zero q. |
| Changing proxy normalization | `W=2Rmax/sigma0`, `C_w=Rmax/sigma0+3Rmax^3/sigma0^3`, `C_v=B[W/(2sqrt(q0))+C_w]` bound `||v_P-v_Q||<=C_v epsilon_g`. | Raw mean and variance both move. A fixed v or sigma would change the problem. |
| Changing tangent projection and axis | `C_A=gamma+(sqrt(Amax)+gamma sqrt(n))B/(2sqrt(q0))`, `lambda0=(1-gamma)sqrt(q0/S)`, `C_Pi=2C_A/lambda0`, `L_c=C_v+C_Pi`. In a tube, `C_u=2L_c/c_-`, `L_s=(c_+/s_-)L_c`; for exactly equal projected norm c, `C_u=L_c/c`. | Finite flow row-rank bound and projector perturbation. Public q/c/s/discount floors are essential. |
| Coordinate entry/transport | `L_alpha=L_z+Z C_u`, `L_e=L_z+2Z C_u`; `epsilon_g<=a0/(2L_alpha)` preserves alpha>=a0/2. | e vectors are compared in a common ambient space even if tangent spaces differ. |
| Uniform value transport v | `v=L_F epsilon_g`, `L_F=2L_z+3Z C_v`; full V moves by v and full regret by 2v. | Maximization over the common policy class, not smoothness of maximizers. All q/normalization changes are already included. |
| Quadratic near-safe error bound (EB) | Own-critical `G=c[s alpha-sqrt(s^2 alpha^2+||e||^2)]`. Public t-safety implies own-critical `(t+b)`-safety. Squaring yields `||e||^2<=2s alpha(t+b)/c+((t+b)/c)^2<=K_e^2(t+b)`, `K_e=sqrt(2s_+Z/c_-+1/c_-^2)`, t+b<=1. | Problem-specific exact norm-cone identity. No KKT theorem is needed; the identity is not universal for arbitrary safety losses. |
| Near-flat safety manifold | Positive own-critical axis e=0; public gradient there is `(a(s),0)`. Exact critical has a(s)=0; tube has `|a(s)|<=kappa/c_-`. Hessian/gradient calculations in §2 give (C). | The alpha floor excludes the nonsmooth origin. Normal calibration retains first-order sensitivity `C_n e_n`. |
| Anchor feasibility | Maximum positive own-critical ray `z_ray=tau u`; `sqrt(q0)<=tau<=Z`; public safety loss at most `b=Z kappa/c_-`. | Feasible polytope geometry and correlation derivative. Exact critical has b=0. |
| Automatic floor for the full optimizer | Let `a_-=h c_- -sqrt(1-h^2)s_+>0`. Pareto endpoint evaluation of the **ray** gives `R(ray)<=V_h-a_h tau+b`. Every globally xi-suboptimal full t-safe solution, t>=b, therefore has `alpha>=tau-(b+xi)/a_-`. If `b+xi<=a_-sqrt(q0)/2`, take `a0=sqrt(q0)/2`. | A problem-specific objective comparison, not strong regularity. No endpoint reduction is asserted for arbitrary candidate policies. Local optimizer convergence does not imply global xi. |
| Anchor-gap modulus M(t) | At an active ray facet `-u_i>=g0=sqrt(q0)/Z`, nonnegativity gives `alpha<=tau+||e||/g0`. Set `a_+=h c_+ -sqrt(1-h^2)s_-`, `C_gap=a_+K_e/g0`. Then `M(t)=C_gap sqrt(t+b)+b`. Exact critical reduces to `C_gap sqrt(t)`. | Problem-specific ray Pareto/endpoint and polytope-facet lemmas, combined with (EB). Neither is implied by generic C1,1. |
| Convex repair, SAME eta comparator | Apply theorem (A) with the b-safe ray, v above, d from (C), and this M. | Elementary feasible occupancy interpolation. The zero-safe/ray point is an anchor, never the replacement performance comparator. |
| Statistical algorithm | Need class-valid Q with certified epsilon_g/e_n, and a feasible certified global xi-solution of the full beta-safe problem (or a separate finite approximation certificate). | A transfer proof alone supplies no efficient class projection, global numerical solver, neural RL algorithm, or finite-bank/full-class equivalence. |

The full-regret optimizer floor is sufficient for **every** global near-optimum and tolerates ties. Strong concavity, strict complementarity, fixed active facets, and differentiable optimizer coordinates are unnecessary. The active-facet bound on alpha only uses one active coordinate of the ray; a facet tie causes no difficulty.

## 4. Rates are algebraic corollaries of these moduli

For exact critical models b=e_n=0, take `Delta=A sqrt(eta)epsilon_g+D epsilon_g^2`, `epsilon_g<=k sqrt(eta)`, and `A k+D k^2<=rho<1`. Formula (A) becomes

`excess <= [4L_F+2C_gap(A+Dk)]epsilon_g+xi`.

Thus root-sample-size model errors yield the conditional sufficient dependence `eta^-1+epsilon_perf^-2`, with local-entry, model-class and certified-optimization assumptions retained. The proof uses no inverse Hessian of an optimizer.

In the narrow tube b<=rho eta, choose Delta<=rho_D eta with rho_D<1-rho. Then the anchor term is at most `H Delta/sqrt(eta)` for

`H=2[C_gap sqrt(1+rho+rho_D)+rho]/(1-rho)`.

Using (C) and `epsilon_g<=k_t sqrt(eta)` gives

`excess <= {4L_F+H[A sqrt(1+rho)+Dk_t]}epsilon_g + H C_n e_n/sqrt(eta)+xi`.

This yields the normal resolution `e_n<=constant*min(eta,epsilon_perf sqrt(eta))`. The first-order calibration term is then amplified by the anchor-repair conditioning. The extra `eta^-2+eta^-1 epsilon_perf^-2` sufficient component is absent only if a valid prior or confidence set already resolves e_n. Both radii may use the same observations; adding symbolic costs does not require disjoint datasets.

The exponents here are consequences of assumed moduli and root-n inference. They are not, by themselves, a new generic statistical principle, an unconditional efficient algorithm, or matching joint lower bounds over all regimes.

## 5. What remains specific, and what is not established

The upper proof's specific mathematical content is the verified application package: the correlated-reward support formula; its own-critical cone and error bound; changing-q actual-policy transport; the ray's Pareto endpoint identity; the global full-regret axial floor; and the facet-derived anchor gap. These are finite geometric/linear-algebra inequalities. Their composition is the abstract theorem (A) and elementary Taylor estimate (B). No unexplained optimizer sensitivity remains.

Accordingly the appropriate mathematical verdict is **“no new generic principle; problem-specific specialization.”** A claim that these bounds evade a necessary KKT regularity assumption would be misleading: no such assumption is needed for this optimizer-free argument. A blanket claim that C1,1 alone proves the entire result would also be misleading: (EB), the axial floor, and the anchor gap require the explicit geometry above.

This assessment does not establish that the full problem-specific characterization, a correctly quantified lower construction, or an implemented finite learner is already present in the literature. It also does not certify novelty of those items. Priority comparison and the remaining learner theorem must be assessed separately. Old experiments are neither rerun nor reinterpreted here.

The companion deterministic checks test Taylor bounds, actual varying-q deployment constants, anchor-repair algebra and a deliberately nonunique optimizer example. They are not substitute proofs or environmental sampling. Arithmetic uses float64 guards, not formal directed rounding.
