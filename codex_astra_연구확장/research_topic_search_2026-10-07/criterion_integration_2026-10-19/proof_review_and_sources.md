# Proof review and source ledger

19 October 2026

This ledger distinguishes derivation, numeric cross-checks, prior evidence, and publication judgment. It records same-agent review; it does not claim a new independent mathematical reviewer.

## Adversarial checks of the new frontier

| Potential failure | Resolution |
|---|---|
| Only one exact R minimizer is bad | Theorem 2 minimizes G over the entire safe R sublevel set, so its lower bound applies to every eligible policy. |
| Randomized policies or oracle policies were excluded | The decision variable is the full interval of randomized occupancies. Ordinary occupancy LPs compute the unrestricted oracle. A proved dominance argument removes negative candidates only. |
| The positive safety budget makes the comparison invalid | η=.01 is fixed and all nonnegative policies are strictly safe. Some negative policies are unsafe, but none improves either optimum. Both criteria use exactly the same safe class. |
| No positive robust improvement exists anywhere | V_h=a/sqrt(2)>0 at every instance. Uniform zero-tolerance improvement is still absent because ℓ is below the threshold. This is not a separation under strict zero-safety improvement. |
| The ratio implies unbounded reward loss | G* tends to zero; the absolute gap tends to a finite positive value. Correlation width also tends to zero. |
| Every fixed-error numerical solver must be bad | False. The exact additive threshold δ_c tends to zero. Fixed δ eventually permits G-optimal policies. |
| The factor two conflicts with a standard G approximation | It constrains R/R*, not G/G*. The compared midpoint linear objective is a different optimization rule. |
| LP agreement proves the continuous theorem | It does not. Monotonicity of s_- and s_+ gives the continuous extrema analytically. LPs and bounded scalar searches cross-check the algebra and occupancy realization. |
| Small a makes the LP verifier unreliable | The first run exposed default feasibility tolerances as too loose. The final script explicitly uses 1e-10 primal/dual tolerances. Maximum objective difference is recorded, and high-precision/symbolic identities provide a separate arithmetic check. These are not directed-rounding certificates. |

## New computation

`verify_frontier.py` uses no imports from earlier research implementations. It checks raw reward means, variances, and correlations; exact symbolic identities; continuous scalar formulas; and the frontier at six a values and eight approximation budgets each. The final run passed 3,088 checks with 84 full occupancy LP solves. The maximum LP objective discrepancy from the analytic frontier was 8.25e-11. No environment observations, neural training, or GPU jobs were generated.

## Source locations for the integrated manuscript

| Manuscript claim | Source |
|---|---|
| Theorem 1 and original quantitative family | [Earlier exact extensions](../criterion_review_2026-10-16/same_bandit_extensions.md), independently rederived in [new full proof](approximation_frontier.md) |
| Theorem 2, additive threshold, safe proxy comparison | [New frontier proof](approximation_frontier.md), [checks](frontier_results.json) |
| Fixed-r raw reward projection and representation dependence | [Geometry source](../decision_criterion_validation_2026-10-15/criterion_scope_and_representation.md) |
| Exact common oracle, endpoint failure, strip dual | [Criterion source](../decision_criterion_validation_2026-10-15/common_reward_analysis_agent.md) |
| Positive η price failure | [Earlier extensions section 2](../criterion_review_2026-10-16/same_bandit_extensions.md) |
| Restricted exact evaluation hardness | [Input encoding and reduction](../decision_criterion_validation_2026-10-15/oracle_complexity.md) |
| Theorem 3 and cover convergence | [Complete proof and numerical corrections](../common_regret_certificate_2026-10-15/reward_cover_certificate_theory.md) |
| Proposition 4 and explicit transfer constants | [General model-transfer proof](../common_regret_learning_2026-10-16/general_transfer_agent.md) |
| Five known-model certificate intervals | [Known-model report](../common_regret_certificate_2026-10-15/전체정책_공통보상regret의_안전근사인증_검증결과_2026-10-15.md) |
| 67 of 80, 13 censored, 13,998,592 historical observations | [Learning report](../common_regret_learning_2026-10-16/미지전이_공통보상regret의_안전학습인증_검증결과_2026-10-16.md) |
| 9 of 12 supplied relative-error classes | [Occupancy transfer report](../occupancy_aware_transfer_2026-10-16/드문방문_오차폭증을_줄인_전체정책_안전인증_검증결과_2026-10-16.md) |
| Calibration interpretation exclusions | [Correction](../calibration_interpretation_correction_2026-10-16/구조오차실험_해석정정_2026-10-16.md), [paired report](../paired_prior_certification_2026-10-16/동일자료_prior대응인증_검증결과_2026-10-16.md) |

The older 𝓡-centered PDF remains a historical version. This stage's PDF is a distinct G-centered review draft. Both exact theorem limits and the narrower empirical scopes are stated next to their claims. It is not an actual conference submission or an acceptance prediction.

## Primary literature read in this session

The linked passages in [closest prior and decision](closest_prior_and_decision.md) were reopened on 19 October 2026: Liu Appendix I; Regan–Boutilier UAI §§2.2–3, AAAI Theorem 2, and IJCAI Theorem 1; Chassein–Goerigk Theorems 3, 11, 12; STARC and Goodhart projection sources. Additional searches for maximin/minimax-regret approximation and correlated-proxy regret did not settle an exhaustive priority claim. No secondary search snippet is used as a theorem source.

## Artifact reproduction

From this directory, run `python -B verify_frontier.py`, then `python -B render_manuscript.py`. The renderer uses the existing workspace PDF dependencies and a local copy of the earlier vector-math helper; it does not import or write earlier source stages. The finalizer checks hashes, sizes, mtimes and directory mtimes of 571 pre-existing files in ten source stages. Access times are excluded. Local verification does not supply independent peer review.
