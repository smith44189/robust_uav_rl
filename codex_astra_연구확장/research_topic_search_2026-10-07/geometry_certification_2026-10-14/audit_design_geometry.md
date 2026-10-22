# Geometry-confidence validation: independent enclosure design

2026-10-14. This design applies to the declared two-state trig transition family, not arbitrary MDPs. It introduces no new statistical confidence construction or optimizer novelty.

## Actual deployment of any stationary policy

Write `P(theta)=C0+Cc cos(theta)+Cs sin(theta)`, with public coefficients of shape `(3,2,2,2)`. For a fixed stationary policy pi, let T01 and T11 be its transition probabilities to state1. With normalized discounted occupancy and initial state distribution rho,

`d1(theta)=[(1-gamma)rho1+gamma T01(theta)]/[1-gamma(T11(theta)-T01(theta))]`.

The denominator is at least `1-gamma` in real arithmetic. Numerator N and denominator D each have constant/cos/sin coefficients. Their quotient derivative numerator is

`A sin(theta)+B cos(theta)+K`,

where `A=N0 Dc-Nc D0`, `B=Ns D0-N0 Ds`, and `K=Ns Dc-Nc Ds`. Thus all extrema on a closed interval are its endpoints and roots of this explicit sinusoid. A nearly degenerate derivative can instead be enclosed using `(hi-lo)(sqrt(A²+B²)+|K|)/D_min²`.

Actual state-action occupancy is `mu(d1)=((1-d1)pi00,(1-d1)pi01,d1 pi10,d1 pi11)`. This is a line in occupancy space. It does not assume that mixing stationary policy probabilities mixes true occupancies. The helper computes the occupancy of the same fixed policy under every model in the confidence interval.

For fixed known q and proxy axis v, `F_r(mu)=r v·z-sqrt(1-r²)||Hz||`, with `z=(mu-q)/sqrt(q)` and `H=I-vv^T`, is concave in mu. Its minimum over r is also concave in mu. Therefore evaluating the full-correlation minimum at the two enclosed occupancy endpoints gives a lower bound for the actual policy under every theta in the interval. For a particular r, the same two endpoints give a utility lower bound. This preserves any critical quadratic cancellation present in actual deployment instead of replacing it with a global first-order model-error bound.

`geometry_validation_helpers.py` returns JSON-safe dictionaries. `occupancy_interval` has `d1_lower`, `d1_upper`, `occupancy_endpoints`, `critical_points`, and numerical guards. Expanded endpoints need not themselves be attained by a model; their concave minimum is still a valid outward enclosure. `transition_intervals` returns componentwise `lower` and `upper`, including trig extrema. The real-arithmetic extrema formulas are analytic. Float64 outward guards and dense self-tests are numerical verification, not a formal directed-rounding machine proof.

## A uniform full eta-safe comparator certificate

In the orientation family, q and the raw-proxy normalization are fixed. F_r depends on occupancy but not directly on theta. Theta changes the flow constraint E(theta)mu=b. Componentwise transition intervals induce E_low and E_high. Every true occupancy in the confidence interval lies in the common outer polytope

`mu>=0, sum(mu)=1, E_low mu<=b, E_high mu>=b`.

For each r, a fixed policy from a nominal primal witness can be deployed over the interval using the actual-occupancy helper. Its endpoint utility lower gives a uniform lower bound on V_r(theta). A global norm-ball supporting plane upper-bounds F_r over the outer polytope; its LP maximum and a feasible repaired dual give a uniform V_r upper bound. These bounds include the changing comparator, not just the deployed policy.

To lower-bound the full eta-safe regret optimum uniformly in theta, minimize an epigraph variable t over the outer polytope using the uniform V_r lower values, supporting upper planes for F_r, and a necessary eta-safety supporting cut. This relaxes both the flow set and the nonlinear safe epigraph, so the repaired LP dual is a lower bound for every true full eta-safe optimum. More supporting cuts may tighten the relaxation. A lower bound based only on the best bank member would use the wrong comparator.

The selected policy's regret upper is `max_grid(V_upper-candidate_F_lower)+2Z*half_angle_gap`. Subtract the uniform full eta-safe optimum lower to obtain an excess-regret certificate. The angle is arcsin(r); the continuum allowance comes from the 2Z Lipschitz bound on deficits. Subdividing the theta confidence interval and combining branch bounds can improve sharpness without adding observations or statistical events.

## Statistical event and scope

One finite model confidence interval covers every stationary policy simultaneously. Policy selection after observing it is allowed; a candidate-count Bonferroni penalty or separate candidate validation samples are unnecessary. Planned checkpoints still require error allocation or a valid confidence sequence.

A signed weighted sine contrast is not binomial. Apply its justified Hoeffding bound, or invert a valid single-row monotone binomial interval; do not apply Clopper-Pearson directly to the weighted aggregate. The guarantee is conditional on the known family and its public structural constants. Empty or uninformative intervals lead to a reference fallback or an explicitly missing performance certificate. Ordinary float64 convex and trig certificate evaluation remains distinct from a directed-rounding proof.
