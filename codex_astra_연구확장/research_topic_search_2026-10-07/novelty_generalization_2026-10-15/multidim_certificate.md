# Continuous certification with two unknown transition rows

2026-10-15

## Public model and statistical event

Keep two states, two actions, discount .8, uniform initial distribution and reference policy, known raw proxy 2V, and the public correlation interval [1/sqrt(2),.9]. The two independent parameters are

`P(next1|s0,a0)=.2+t0`, `P(next1|s1,a1)=.8+t1`, with each t in [-.03,.03].

The other two transition rows are known. Inference takes only two observed row-count pairs and the public configuration. It recomputes the reference occupancy, proxy centering/variance and critical scalar within the confidence models. True parameters and true population optima are reserved for observation generation and posthoc evaluation.

At each of four prespecified per-row sample sizes, each row receives a two-sided Clopper-Pearson interval with failure probability .05/(4*2). Intersect with the declared parameter prior. If an intersection is empty, return the whole prior rather than an empty confidence set. The union event has probability at least .95 for one case-seed run across both rows and all planned checkpoints. It simultaneously covers all data-dependent output policies. It is not simultaneous .95 over the entire experiment. Beta quantiles have an explicit numerical outward guard, distinct from a formal directed-rounding implementation.

## Continuous boxes and the full comparator

Partition each coordinate interval and take their Cartesian cells. For a fixed policy, the discounted state mass is a linear-fractional function with positive affine denominator. Over a rectangular parameter set it attains extrema at vertices: fix one coordinate at a time and use monotonicity of a linear-fractional function. The separately documented helper encloses actual policy occupancy and reference occupancy, the proxy mean/variance, utilities, and an all-simplex normalization remainder over the complete cell. Dense evaluation points are tests of this helper, not the basis for its guarantee.

For each row, corner minima and maxima of its affine successor probability define pmin,pmax. The two inequalities

`(state1 - gamma*pmax)^T mu <= (1-gamma)*rho1`,

`-(state1 - gamma*pmin)^T mu <= -(1-gamma)*rho1`

together with nonnegativity and mass one contain every model's full feasible occupancy polytope. No fixed-q flow constraint is imported. At the cell midpoint, a global supporting plane for the concave robust utility becomes a true-model upper plane after adding the all-simplex normalization remainder. A repaired LP dual verifies its maximum over the outer flow polytope. A separately enclosed critical projection supplies another valid value upper bound; use the smaller upper bound.

Actually deployed witness policies give lower bounds on V_r in every model of the cell. Epigraph cuts for full robust-value regret, the necessary lower-endpoint safety cut, and a safe-witness-derived necessary high-utility cut all receive the same normalization remainder. These relaxed cuts preserve every true full eta-safe optimum. The lower epigraph LP dual therefore bounds that full optimum, rather than the optimum in a finite policy bank.

A candidate's robust-regret upper bound uses its actual-deployment utility lower bounds and the V_r upper bounds. Add a full-correlation angle interpolation allowance, then subtract the full eta-safe optimum lower bound. Maximize this excess bound over all cells. Safety is certified by the better of sound whole-box and partitioned lower bounds. Successful certification is consequently relative to the SAME true full eta-safe stationary-policy optimum and correlation continuum. Feasibility/optimality of the candidate generator is not assumed.

## Candidate generators and distinct stopping times

The bank contains the reference, maximum projected ray, eight nominal budget policies and a finite-scenario robust policy. The latter uses a 3-by-3 confidence-model grid, 33 correlation nodes, two initializations and a frozen .95*eta safety target. It is a local numerical candidate generator, not an exact global robust oracle or a continuum guarantee. All policies receive the common continuous-box certificate against eta and epsilon. The candidate bank supplies witnesses and policies; it does not replace the full comparator.

The physical experiment shares two independently generated row streams between methods. Record the first joint certificate separately for scenario robust and certified selection, freezing each method's output at its own stopping time. Continue physical sampling only until both stop or the maximum budget is reached. A method stopping at m observations per row is charged 2m informative observations; the two known rows cost zero. Save every actually generated raw prefix. Censored methods are reported as censored and are not silently treated as if they had certified at the cap.

Selection includes the scenario candidate and chooses the smallest excess upper bound among certified-safe candidates. Therefore its first certificate cannot be later than that candidate's under the same confidence/certification machinery. Any earlier certificate is a structural effect of searching a larger candidate bank, not by itself a new information-theoretic or policy-learning principle. Distinct stopping costs are recorded to remove the previous matched-final-prefix ambiguity, not to claim a generic robust-method disadvantage.

The two methods have the same model event, objective, full eta benchmark, public class and row-sampling rule. Numerical runtime of the larger bank and scenario solve is separate from transition query cost. Only one fixed two-parameter class is implemented. No neural policy, GPU training, high-dimensional scaling or complete minimax classification is established by this experiment.
