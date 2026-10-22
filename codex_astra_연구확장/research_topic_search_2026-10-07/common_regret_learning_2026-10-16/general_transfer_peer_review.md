# Independent proof review: general transfer and paper insert

16 October 2026. Reviewer: certificate_geometry. Read-only review of
`general_transfer_agent.md`, `general_transfer.py`, and the unknown-transition
theorem and family formulas in `paper_insert.md`. No new numerical experiment
was needed, and none was run for this review. This file records a mathematical
audit rather than a literature-novelty assessment or a directed-rounding proof.

## Finding

No material error found in the transfer constants, the full-comparator
argument, same-tolerance interpolation, or the two-solve certificate. The
paper insert states the proved composition and distinguishes it from a
general learned-MDP experiment that has not been run. Its assumptions and
scope are consistent with the detailed note.

## Checked constants

1. For a fixed stationary policy, normalized occupancy perturbation is at most
   d=min(2,gamma*e/(1-gamma)) in L1. The normalized resolvent calculation and
   multiplication by identical conditional action probabilities justify this
   bound. For two fixed policies, the difference of their model perturbations
   has L1 norm at most 2d and coordinate sum zero. Thus its L2 norm is at most
   sqrt(2)*d. The other policy displacement has L2 norm at most sqrt(2). The
   displayed factors are correct; this is not an assumption that the two
   models have identical occupancies.

2. The variance perturbation bound W^2*delta/2 is valid. Evaluate each weighted
   variance minimum at the other model's mean. This mean remains inside the
   raw-score range, so the squared centered scores have range at most W^2.
   The total-variation bound supplies delta/2. Exchanging the models supplies
   the absolute-value inequality. Dividing by the sum of the two standard
   deviations gives the stated standard-deviation and inverse-standard-
   deviation constants.

3. The constants L_m and L_f follow from the square-root Lipschitz bound under
   q_i>=beta. The normalization term in L_v is W^2/(4*sigma0^2), not
   sigma0^-3: the norm of the unnormalized feature at one endpoint equals
   its own standard deviation and cancels one denominator. The proof and
   implementation agree.

4. For unit vectors, the operator norm difference between their rank-one
   projectors is at most their Euclidean distance. Consequently the note's
   L_m+L_v bound for T is valid without an additional factor two. The
   inverse-square-root derivative and product decomposition then give L_Bq
   as stated. Neither step assumes a fixed effective residual rank.

5. The A-coordinate transfer uses the signed displacement's zero sum to
   eliminate proxy mean subtraction. The changed displacement contributes
   W*d/sigma0; the changed scale contributes W^3*delta_q/(4*sigma0^3), because
   the raw-score difference between two probability distributions is at most
   W. The L_A constant is therefore valid. The L_B constant follows from the
   preceding two L2 bounds and the residual-operator perturbation.

6. The explicit-pair improvement is valid. One may choose the decomposition
   with the larger standard deviation to obtain the first denominator
   max(sigma_P,sigma_Q), and choose the smaller residual-operator norm in
   the analogous symmetric decomposition. These bounds are for that
   explicitly supplied pair. The note and code correctly do not call them
   confidence-set-uniform bounds.

## Full comparator and actual deployment

The comparison is indexed by the same stationary policy pair in both models.
Both policies' occupancies change and are covered by the perturbation. Taking
suprema over this common policy index set retains all stationary comparator
policies even if their maximizing member changes. Taking the reward supremum
through its exact support formula also avoids inventing a correspondence
between individual model-dependent normalized reward vectors.

This result concerns the specified model-dependent raw-Pearson ambiguity.
The explicit caveat that it does not keep one unnormalized physical reward
ambiguity set fixed across models is necessary and present.

For same-eta interpolation, an actual P-eta-safe optimizer has Q safety at
most eta+dC. Mixing its Q occupancy toward q_Q by
lambda=(eta-dC)/(eta+dC) makes it (eta-dC)-safe in Q. Convexity of common
regret in Q occupancy gives the displayed interpolation. Applying uniform
same-policy transfer afterward is legitimate. There is no claim that the
resulting stationary policy realizes the same occupancy mixture in P.

The exact excess-regret expression has (1+lambda)*dG and
(1-lambda)*(G_Q(pi0)-g_eta^*(P)); both signs and coefficients check out.
Dropping the nonpositive comparator contribution and enlarging 1+lambda
to two gives the simpler computable upper bound used in the insert.

## Two-tolerance bracket and confidence event

The lower solve must use the looser Q budget eta+dC: the image in Q of every
P-eta-safe policy is feasible there. Therefore
g_eta^*(P)>=L_loose-dG. The returned-policy upper solve must use eta-dC,
giving actual P safety at most eta and actual regret at most U_tight+dG.
Clipping the lower end at zero is legitimate because common regret is
nonnegative. The bracket signs in both text and code are correct.

The per-row L1 confidence radius follows from L1 distance being twice the
largest positive subset discrepancy. One-sided Hoeffding over the
2^S-2 nonempty proper subsets gives the exponent -m*e^2/2; the row union
accounts for J. Counts must be fixed in advance or protected by a separate
confidence allocation. The fixed-look and IID-within-row qualifications are
explicit. A displaced fitted center incurs the stated triangle-inequality
radius, and this calculation does not by itself prove class membership.

The following conditions are essential and are explicitly retained: common
initial distribution, discount, coordinates, raw proxy, reference policy and
correlation interval; true and fitted models both satisfying the public
occupancy and variance floors; a nonempty interior reward ambiguity; and
valid nominal optimization/safety certificates at the two budgets.

## Scope of approval

The audit supports an exact-arithmetic perturbation and same-eta composition
theorem, together with its conservative float64 evaluation helpers. It does
not certify floating-point operations by outward rounding, establish useful
generic numerical constants on arbitrary instances, establish optimal joint
eta-epsilon sample dependence, or settle contribution novelty. The insert
appropriately keeps these distinctions.
