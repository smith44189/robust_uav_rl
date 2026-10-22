# Independent audit of the unknown transition experiment

16 October 2026

The recorded experiment passes the independent numerical and source audit. The audit does not import the learner or runner. It reconstructs normalized raw Pearson geometry with 70-digit arithmetic, solves the full feasible policy interval, unpacks every saved transition, replays every seed, and recomputes every cumulative observation count and reported policy outcome. No frozen protocol, learner, runner, results or observation file was modified.

## Verified observations and outcomes

| Quantity | Independently verified value |
|---|---:|
| Runs | 80 |
| First-certificate stops | 67 |
| Last-budget runs without a certificate | 13 |
| New environment observations represented by the saved data | 13,998,592 |
| Evaluated observation times | 394 |
| Observed confidence noncoverage events | 0 |
| Final certified-learner safety violations | 0 |
| Final empirical plug-in safety violations | 7 |
| Largest true excess among certified outputs | 0.017745166683576112 |
| Target excess | 0.02 |

The executable audit passed 24,229 assertions. These assertions are verification operations, not additional environment observations. All 80 packed files match their recorded hashes, contain the declared number of bits and ones, reproduce their declared simulator seeds, and match every recorded intermediate count. Source hashes match the experiment record.

The maximum reported final gap, 0.06690435475546035, and maximum actual final excess, 0.06510042300963532, include the 13 uncertified runs. The JSON name `max_certified_gap` refers to the certificate-gap quantity across all final runs; it must not be described as the largest gap among certified outputs.

## Learner input separation and stopping

AST inspection and direct source review confirm that the learner accepts only count, sample size, safety tolerance and confidence allocation. The public family constants are fixed. The runner passes precisely these four inputs. True p generates observations and supports downstream truth/control evaluation. True p, exact q and truth-audit fields do not feed the certificate or stopping test.

The failure allocation is 0.05 divided by 80 runs times 7 prespecified looks, or 0.00008928571428571429 per run and look. Two-sided Hoeffding plus a union bound covers all 560 potential looks. The observed 394 looks form prefixes of these fixed schedules. Stopping at the first passing certificate therefore does not add a separate optional-stopping error: the simultaneous event already covers any selected scheduled look. Every nonfinal recorded look exceeds the target gap; every uncertified run reaches 524,288 observations.

The current hashes verify internal consistency. The audit does not independently timestamp-attest that the protocol existed before observations were generated. Seed replay verifies the declared simulated data stream; it does not turn simulated observations into physical deployment evidence.

## Full policy comparator and full correlation interval

For the declared three-state family, the root and one absorbing state have one action, while the other absorbing state has two self-looping actions. Its stationary randomized action probability is the only policy degree of freedom. The parameter u=2*pi(plus|decision)-1 therefore spans all stationary randomized policies on [-1,1]. An independent three-state discounted occupancy resolvent reproduces the four-coordinate occupancy formula.

For each realized reward the policy return is affine in u, so its unrestricted stationary-policy oracle is attained at u=-1 or u=1. Enumerating these two endpoints is exact enumeration of the comparator vertices for this family. It does not replace the correlation interval by its endpoints.

The audit computes the common-reward pairwise support directly from centered, normalized raw proxy coordinates. It evaluates both correlation endpoints and every admissible interior stationary point. The positive-return coefficient has a strictly interior maximizing correlation for all five evaluation models. Endpoint-only evaluation would underestimate that coefficient by as much as 0.01434518736867594 across those models. Thus the checked regret values are full-interval values.

## Interval certificate and same tolerance optimum

Let B be the maximal positive realized return slope and A the nonnegative maximal negative slope. The complete regret is max{B(1-u), A(1+u)}. Safety loss is max{0, A*u, -B*u}. The audit independently minimizes these two affine pieces over the whole safety-feasible interval, including negative policies. It verifies that the recorded comparator uses the same eta as the returned policy.

The p-interval certificate correctly uses B increasing and A nonincreasing. A vanishes for p>=1/2. On [2/5,1/2], an independent exact rational derivative-sign calculation proves A'<0. The squared derivative comparison has the certified rational lower bound 2147229/48828125. The positive coefficient's interior-correlation condition follows from c(p)^2 increasing from 50/89 to 75/109, strictly within [ell^2,h^2].

The upper problem uses upper coefficients and a slightly reduced safety tolerance, hence gives a policy safe over the confidence interval and an upper bound on its regret. The lower problem combines lower coefficients with the original eta. Its optimistic coefficients need not occur together at any physical p: they define a valid relaxation whose feasible policy interval contains every model's eta-safe interval. Therefore its optimum lower-bounds each model's full eta-safe optimum. This is the required same-eta logic, rather than comparison with a zero-safe optimum or a candidate menu.

Every certificate and truth field was recomputed. Nine model points per observed interval also passed independent policy upper, optimum lower and safety checks. Those numerical probes supplement the analytic monotonicity argument. The largest discrepancy in any recorded numeric field was below 1.9e-14, smaller than the audit tolerance of 5e-12 and the declared scalar guard of 2e-11.

## Interpretation

No statistical or implementation defect was found in the audited experiment. This is a successful certificate demonstration for a declared one-unknown-row family with a moving reference distribution and proxy normalization. The 13 censored runs establish failure to certify by the chosen maximum budget, not a lower bound on necessary observations. The plug-in policy uses identical observed counts but has no repaired uncertainty margin; its seven final violations demonstrate a finite-sample distinction on this protocol, not universal algorithm superiority.

Float64 guards remain numerical safeguards, not a formal directed-rounding proof. The experiment validates neither general-MDP computational scalability nor an optimal sample-complexity exponent, and it does not address safe exploration.

[Independent audit program](independent_audit.py) and [machine-readable audit](independent_audit.json) contain the reproducible checks and all group-level outcomes.
