# Unknown normal calibration in the same orientation MDP

2026-10-14

## Known model class and observations

The public two-state/two-action family is E(theta,phi)=E_BASE S(phi) R(theta), P=(STATE-E)/gamma. S rotates n,m as in the earlier normal-calibration example; R rotates e=(m-n)/sqrt2,k and preserves v=(n+m)/sqrt2. Both rotations preserve the all-ones vector. Thus q=.25 stays fixed, the same raw proxy 2v is known, and s(phi)=(cos(phi)+sin(phi))/sqrt2 is independent of theta. This is not general varying-q implementation. Theta lies in [-.1,.1]; the prior halfwidth w of phi is public, not estimated from the true model.

Let a=E_BASE[1] dot n. The observed row probabilities give an estimate n_hat=(C1-gamma*p_hat-.1*ones)/a. Its unit-v contrast estimates s(phi); its unit-k contrast estimates c(phi)*sin(theta), where c(phi)=(cos(phi)-sin(phi))/sqrt2>0. Weighted Hoeffding over 4m independent row observations gives a radius

    r = gamma/abs(a) * sqrt(log(4/alpha)/(2m))

for each of the two contrasts, with individual error alpha/2. The phi arcsin map has Lipschitz constant at most1/c(w). Clip the point to the known prior and intersect its expanded interval with that prior. On the same two events, phi's interval gives a positive c interval. The four corners of (observed_k +-r)/c enclose sin(theta); intersect with the public sine range and apply arcsin. Therefore the model rectangle contains truth with probability at least1-alpha. Extra selection-dependent error allocation is unnecessary because this single event is uniform in every stationary policy subsequently chosen from the same observations.

Four fixed sample checkpoints use alpha=.05/4. Adaptive stopping only at these checkpoints preserves at least95% coverage for one declared arm-model-seed run. It is not simultaneous95% coverage across48runs. The private sampling parameters are absent from the learner's input.

## Deterministic bounds on continuous rectangles

Each transition component is bivariate trigonometric in theta,phi. Product interval arithmetic and conditional univariate analytic extrema with bounded interpolation curvature enclose all rectangle values. For a fixed stationary policy, discounted d1=(.1+gamma*T01)/(1-gamma*T11+gamma*T01) is increasing in both T01 and T11 on stochastic rows. This gives a ratio enclosure, tightened by conditional analytic extrema and explicit second-derivative interpolation bounds. The helper's two occupancy endpoints enclose the actual policy occupancy throughout the rectangle.

With fixed q,v, each F_r is concave in occupancy, as is min_r F_r. Endpoint minima therefore give lower safety/utility bounds for the actual deployed policy, not a nominal occupancy. The model interval is not replaced by a finite evaluation grid. Outward float64 guards accompany the real-arithmetic inequalities; these guards are not a formal interval-arithmetic machine proof.

## The same full eta-safe optimum without exact-critical cuts

For each of12 cells, component transition enclosures give an outer flow polytope containing every model's full normalized occupancy set. Witness policies actually deployed over that cell give uniform lower bounds on V_r. Norm-ball support planes and feasible LP duals give uniform upper bounds. Since c(phi) decreases and s(phi) increases over the declared range, the geometry bound V_r<=max(0,r*c_max-sqrt(1-r*r)*s_min)*Z_outer is also valid. The low-node V_ell is NOT forced to zero when negative calibration can make it positive.

An epigraph LP relaxes regret and eta-safety by support-plane necessary inequalities. No alpha>=tau or F_h>=a_h*tau exact-critical condition is used. Instead, any candidate proved eta-safe throughout the cell supplies a uniform full-regret upper U_w. Every full eta-safe optimum has regret at most U_w and consequently F_h(opt)>=V_h_lower-U_w. Thus t<=U_w and support-plane necessary high-utility cuts remain valid off criticality. If this high-utility threshold is positive, F_h<=h*x implies the additional necessary x>=threshold/h. These restrictions contain every true full optimum; they are not a finite-bank comparator. The reference always supplies a safe witness.

The LP dual supplies a lower bound L on each cell's full eta-safe optimum. For each returned candidate, nodewise regret uppers receive .5*angle_grid_step*(Z_outer+Z_candidate) to cover the entire correlation interval. The maximum over cells of U_candidate-L, together with whole-rectangle safety, certifies the candidate against the SAME full true eta-safe regret optimum. Local nominal optimization need not itself be globally certified because returned policy quality is checked directly.

## Frozen experiment and negative control

The same gamma=.8, ell=1/sqrt2, h=.9, eta=.003 and epsilon=.02 are kept. Reward scale .2 changes the last two values to .0006 and .004. Tight prior w=.0003 uses true phi in [-.0003,0,.0003]; wide prior w=.006 uses phi in [-.004,0,.004]. Theta is -.08 or+.08. Each class has4freshseeds, making24runs per class and48runs total. They use independent actual streams. Candidate bank, cell count and checkpoints are frozen before any fresh draw; population preflight uses rounded EXPECTED counts only.

The old orientation-only learner is deliberately applied with phi=0 to the same observations. For phi!=0 its known-class promise is false. Its claimed joint flags are recorded as misspecified claims, not valid confidence guarantees; their false safety/performance instances illustrate misuse under a wrong structure assumption, not a contradiction of the old theorem. For phi=0 it is a correctly specified lower-dimensional baseline. Compare policy outcomes and certificates at the same acquired prefix; do not claim a sample advantage against a baseline whose own first stopping time was not separately measured.

Noncertification at the last budget is a budget-limited outcome, not an information-theoretic impossibility or an actual failure unless population enclosures establish it. No neural/GPU/UAV training or inference of true reward correlation is performed.
