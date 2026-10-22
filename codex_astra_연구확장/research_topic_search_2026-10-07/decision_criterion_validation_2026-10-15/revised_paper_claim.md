# Correlation ambiguity and regret criteria in safe policy improvement

Companion to the 15 October 2026 manuscript; the original PDF remains unchanged.

## Revised abstract for contribution assessment

A correlated proxy reward supports different notions of robust policy quality. We distinguish regret between separately worst-case policy values from regret against an unrestricted oracle evaluated using one common realized reward. In finite discounted MDPs with a full-support reference occupancy and raw reference-weighted correlation and moment constraints, we identify the exact ellipsoid of policy-relevant reward uncertainty. It recovers the robust-improvement threshold and makes its dependence on the raw score representation explicit. For the robust-value criterion, the known-model interval problem admits endpoint optimization, while its exact safety-price formula is a corollary of an elementary loss-cap identity. For common-reward regret, we derive an exact vertex-indexed conic formulation and give a realizable full-policy example where endpoint optimization fails even at a global minimizer. In that same example, zero robust-value regret coexists with strictly positive common-reward regret. Finally, a PARTITION reduction shows that exact common-reward regret evaluation at the safe reference is already weakly NP-hard in a known, uniform-reference, action-independent contextual bandit. This adapts an established ellipsoidal-regret hardness strategy to the correlated-proxy moment class. The results specify which conclusions survive a change of regret criterion; they do not introduce minimax regret or establish a new general learning algorithm.

## Claim boundaries

1. **The uncertainty model.** Raw moments push forward to a policy-relevant ellipsoid. Fixed-norm canonical angular ambiguity is a different assumption. Weighted canonicalization itself is established by STARC and related work.
2. **The tractable robust-value side.** Retain the attainability and endpoint results. Present the safety-price identity as an elementary corollary, not as a new generic optimization principle. The interval regret proposal is already in Liu–Sun–Zheng.
3. **The common-reward side.** The same ambiguity and unrestricted policy class give a norm of a residual difference, instead of a difference of residual norms. This invalidates endpoint and high-end-price transfers. The common-reward criterion and constraint-generation framework are established in reward-uncertain MDPs.
4. **The computational limit.** The direct reduction concerns exact fixed-policy evaluation with instance-dependent singleton correlation and rational raw-moment input. It does not prove optimizing-policy hardness, fixed-correlation hardness, or fixed-accuracy approximation hardness. The full vertex SOCP is finite but can be exponentially large.

The old transition-learning boundary remains a separate consequence for the original robust-value target. Its performance statement has not been proved for common-reward regret by this continuation and must not be relabeled as such.

## One bounded next step

Develop a common-reward optimization certificate that bounds both feasibility error and objective error while retaining the full comparator. A finite comparator subset provides a lower bound; a claim of near optimality additionally needs a complete separation oracle or a proved bound on missing comparator/reward directions. The present analytic full-vertex oracle provides a correct small-model reference implementation. Evaluate the resulting theorem against existing reward-uncertain MDP and ellipsoidal-regret results before changing the main manuscript's contribution claim. This work remains within the existing contribution-assessment budget rather than restarting its deadline.

## Supporting material

- [Exact reward projection and generic identity](criterion_scope_and_representation.md).
- [Common-reward formula, endpoint counterexample, and conic formulation](common_reward_analysis_agent.md).
- [Restricted exact-evaluation hardness](oracle_complexity.md).
- [Primary-source comparison](literature_scope.json).
- [Reproducible symbolic and numerical validation](validation_results.json).
