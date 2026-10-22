# Prior theorem scope for learning common reward regret with a changing reference distribution

16 October 2026

The generic route from a transition confidence set to a conservative safe policy is established. Its extension here needs a model-specific continuity bound because both the reference occupancy and the normalized raw proxy change with the transition model. Once that bound is available, confidence-set coverage, safety tightening, comparator interpolation and statistical error accounting are standard ingredients. The inspected Liu–Sun–Zheng learning theorem has a different objective and guarantee; it does not already prove the proposed full-policy common-reward regret PAC statement.

## Primary source findings

### Simulation and policy transfer

[Lobel and Parr, An Optimal Tightness Bound for the Simulation Lemma, RLC 2024](https://rlj.cs.umass.edu/2024/papers/RLJ_RLC_2024_106.pdf), Section 3.1, Equation (4), PDF page 3, assumes common state/action spaces and bounds transition-row L1 error by epsilon_T and reward error by epsilon_R. For rewards in [0,1], its restatement of the standard bound is

\[
\sup_{s,\pi}|V_P^\pi(s)-V_Q^\pi(s)|
\le \frac{\epsilon_R}{1-\gamma}
+\frac{\gamma\epsilon_T}{2(1-\gamma)^2}.
\]

Section 3.3, Theorem 1, PDF page 6, improves this to a tight nonlinear bound. Section 3.5, PDF pages 7–8, explicitly transfers a uniform evaluation bound to twice that bound for the policy optimized in the approximate model. Neither theorem holds a Pearson moment ambiguity set through a changing reference distribution. The standard occupancy consequence used below is a separate resolvent calculation, not a newly discovered simulation principle.

### Safety through common model uncertainty

[Petrik, Chow and Ghavamzadeh, Safe Policy Improvement by Minimizing Robust Baseline Regret, NIPS 2016](https://www.cs.unh.edu/~mpetrik/pub/Petrik2016b.pdf), Assumption 1 and Equation (1), PDF page 2, uses row-wise L1 uncertainty around estimated transitions and a known bounded reward. Definition 2 and Equation (2), PDF page 3, maximize the minimum improvement over a baseline, evaluated using the same transition realization. The baseline always supplies value zero. Theorem 5, PDF page 5, bounds loss to the true optimal policy; Theorem 6 proves evaluation and optimization hardness. Proposition 7 obtains polynomial tractability if baseline-induced transitions are known exactly. This paper establishes confidence-model baseline improvement; its objective is not worst regret to the full reward-specific oracle, and its stated theory does not analyze transition-dependent Pearson normalization.

### Tightening and the same feasible comparator

[Vaswani, Yang and Szepesvari, Near-Optimal Sample Complexity Bounds for Constrained MDPs, NeurIPS 2022](https://arxiv.org/html/2206.06270v2), Section 5 and Theorem 5.1, studies generative discounted CMDPs with fixed linear reward and cost. Appendix C, Lemma C.1, decomposes loss after tightening the nominal constraint into concentration, optimization and sensitivity terms. Lemma C.2 bounds sensitivity by twice the tightening radius times an optimal dual multiplier. The strict-feasibility theorem retains the original true feasible optimum and pays an inverse Slater-margin dependence. Thus retaining a same-tolerance comparator is not itself a new idea. Its linear fixed-cost result is not an immediate substitution for a varying-q nonlinear norm functional, but the tightening/interpolation amplification mechanism already exists.

### What Liu Sun Zheng actually prove

[Liu, Sun and Zheng, Robust Optimization for Mitigating Reward Hacking with Correlated Proxies, arXiv:2604.12086v1](https://arxiv.org/html/2604.12086v1), Section 3.3, Theorem 2; Appendix G.1, Assumption 1 and Theorem 3, estimates one policy/reference occupancy ratio from independent i.i.d. occupancy samples. It assumes realizability, bounded ratios 0<alpha<=L<=beta and a finite optimistic cover. The error has a cover term plus an n^(-1/4) statistical term. Appendix G.2, Assumptions 2–3 and Theorem 4, Equation (63), gives expected squared policy-gradient norm control under smooth full-support parametrization and utility assumptions. This is first-order stationarity, not globally optimal common-reward minimax regret over all stationary policies. Appendix I defines regret between separately optimized robust values and proposes its interval minimax version. Its correlation-label confidence interval is also distinct from uncertainty in transitions. The inspected theorem does not supply a changing-model same-eta-safe common-reward comparator guarantee.

The last paragraph is deliberately restricted to what the displayed theorems state. It is not a claim that their practical learner is supplied the transition model or an exact reference occupancy oracle.

## Generic transfer argument for the current problem

The following is our direct abstract derivation, using the established proof architecture above. It is not attributed as an exact formula stated in those papers.

Let the common domain Pi consist of stationary randomized policies. Model P determines the normalized occupancy mu_P(pi), reference q_P=mu_P(pi_ref), normalized raw proxy w_P, safety functional F_P(pi), and full common-reward regret G_P(pi). Let Q be the estimated model. Assume uniform transfer bounds

\[
\sup_{\pi\in\Pi}|F_P(\pi)-F_Q(\pi)|\le d_F,
\qquad
\sup_{\pi\in\Pi}|G_P(\pi)-G_Q(\pi)|\le d_G.
\]

For eta>d_F, optimize G_Q to additive error xi over F_Q>=-(eta-d_F). The output is eta-safe in P by the first inequality. To retain the true eta-safe optimum pi_star, first deploy that same policy in Q. It satisfies F_Q(pi_star)>=-(eta+d_F). In Q occupancy space, set

\[
\lambda=\frac{\eta-d_F}{\eta+d_F},\qquad
\widetilde\mu=\lambda\mu_Q(\pi_\star)+(1-\lambda)q_Q.
\]

The valid occupancy polytope is convex. Reconstructing a stationary policy from this occupancy is valid; mixing action probabilities state by state would not justify the calculation. Positive homogeneity of the baseline-relative robust utility makes this policy nominally feasible. Convexity and nonnegativity of G_Q give

\[
G_P(\widehat\pi)-\inf_{F_P(\pi)\ge-\eta}G_P(\pi)
\le 2d_G+\xi+
\frac{2d_F}{\eta+d_F}G_Q(\pi_{\rm ref}).
\]

If a directional or policy-bank solver contributes a certified additive optimization error, include it in xi. A heuristic score or an unbounded separation failure is not such an error certificate. This argument already explains an O(e/eta) term when d_F,d_G=O(e), hence a generic inverse-square dependence on both eta and target accuracy under ordinary row estimation, with class constants fixed. It does not prove optimal exponents or improve a prior rate.

## What must be checked when q and the normalized raw proxy move

For e=max_sa ||P(.|s,a)-Q(.|s,a)||_1 and a fixed initial distribution, the occupancy fixed-point equations give

\[
\sup_\pi\|\mu_P(\pi)-\mu_Q(\pi)\|_1
\le\frac{\gamma}{1-\gamma}e.
\]

The same applies to q. This proof uses a common policy, not the same occupancy vector, in the two models.

Let the operational raw proxy u be fixed. Each model has

\[
w_M=\frac{u-\mathbb E_{q_M}u}{\sigma_{q_M}(u)},\quad
D_M=\operatorname{diag}(\sqrt{q_M}),\quad
m_M=\sqrt{q_M},\quad v_M=D_Mw_M,
\]

\[
T_M=I-m_Mm_M^T-v_Mv_M^T.
\]

Public lower bounds on q_M coordinates and raw proxy standard deviation, plus a bounded raw proxy, control these maps locally. A claimed rate must expose the dependence on these constants and verify that the estimated model lies in the admissible class or has appropriate guards.

For the norm term, use the vector representation T_M D_M^(-1)(mu_M(pi)-q_M) and the reverse triangle inequality. Bounding only a perturbation of the scalar radicand chi-square minus squared proxy return and applying the square-root inequality can yield merely O(sqrt(e)); it is too weak to justify an O(e) transfer claim. At the reference policy the true safety functional is exactly zero in every model, a cancellation that a crude absolute-return bound may lose.

For full regret compare each fixed pair (pi,pi_prime) across models, transport the reward ambiguity through its model-dependent normalized representation, and then take suprema over the same policy domain and correlation interval. Matching a vertex of U(P) to the identical vector in U(Q) is invalid. Holding the reward set fixed would ignore part of the problem. A uniform pairwise bound transfers the unrestricted comparator without requiring a continuous choice of an optimal comparator policy.

## Claim decision

The defensible immediate result is a verified continuity-and-certification extension for the specified raw Pearson model, with an explicit same-eta comparator. Confidence sets, safety reserve, occupancy interpolation, inverse-margin amplification and oracle optimization are established tools. An O(e) moving-normalization bound is useful technical work, but does not by itself establish a new learning principle.

A stronger central contribution would require a demonstrably sharper useful regime, a matching lower bound, or a computational result beyond the corresponding standard confidence-set robust optimization. At eta=0 the interpolation reserve vanishes, so positive-tolerance learning must not be relabeled as exact-safe learnability. The current read scope does not establish an exhaustive novelty verdict.

## Rechecked source locations

- Lobel–Parr: Sections 3.1, 3.3 and 3.5; Equation (4), Theorem 1, Equation (10).
- Petrik–Chow–Ghavamzadeh: Assumption 1; Definition 2; Equations (1)–(2); Theorems 5–6; Proposition 7.
- Vaswani–Yang–Szepesvari: Section 5, Theorem 5.1; Appendix C, Lemmas C.1–C.2.
- Liu–Sun–Zheng v1: Section 3.3, Theorem 2; G.1, Assumption 1 and Theorem 3, Equation (61); G.2, Assumptions 2–3 and Theorem 4, Equation (63); Appendix I.
