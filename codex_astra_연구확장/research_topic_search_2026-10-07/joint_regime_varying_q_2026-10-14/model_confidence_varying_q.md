# Continuous-model certification when q and proxy normalization vary

2026-10-15. The directory name records the start date of this stage.

## Public family and observations

In the same2S2A base, replace only P(next1|state0,action0)=.2 by .2+t, with t in [-.03,.03]. The three other Bernoulli rows, discount .8, uniform initial state and reference policy and fixed RAW=2V are known. The learner sees actual observations from that one informative row. It does not receive the true q, normalization or critical value. It computes them in each possible model in a data-derived confidence interval. This is a tractable one-parameter family, not arbitrary unknown transition matrices.

A Clopper-Pearson interval for .2+t intersects the public prior. If its intersection is empty, return the full prior rather than an empty model set. Four prespecified counts each have alpha=.05/4. The union event covers truth with at least95% probability across checkpoints of one run, including certificate-driven stopping. It is uniform over every policy subsequently selected from the same data; no candidate Bonferroni penalty or validation split is required. It is not simultaneous95% over24freshruns.

## Actual occupancy, unknown q and changing utility

For any fixed policy, discounted state mass is linear-fractional in t and has exact endpoint extrema. The reference q(t) is obtained by deploying the public reference in each model. Its density floors and raw-proxy mean/variance bounds are computed over the model interval. The helper encloses actual policy utility using the varying q and sigma, not a fixed standardized proxy axis. Reference-policy utility is exactly zero throughout the family.

For a normalized occupancy mu in an individual model, write

    w(q)=(RAW-E_q RAW)/sigma(q),
    v(q)=sqrt(q)*w(q),
    B(q)=diag(1/sqrt(q))-v(q)w(q)^T-sqrt(q)1^T.

Then F_r(q,mu)=r*w(q)^Tmu-sqrt(1-r^2)*||B(q)mu||. A box enclosure of w and each column of B around the midpoint model gives the uniform all-simplex remainder

    |F_r(q,mu)-F_r(q_mid,mu)|
      <=r*max_i|w_i-w_mid_i|
        +sqrt(1-r^2)*max_j||B_j-B_mid_j||.

It applies to every occupancy in an outer flow polytope, not only to witnesses. Nominal supporting planes become upper bounds on true utility after ADDING this remainder. A nonvanishing all-occupancy ambiguity term is not silently ignored.

The2S critical value can also be enclosed without an oracle. E1_i=state1_i-gamma P(next1|i); set h_i=E1_i-(1-gamma)rho1. The reference flow identity gives sum_i q_i h_i=0. After removing the row-space sqrt(q) direction, the remaining normal is sqrt(q)*h. Therefore

    s(q)=|sum_i q_i RAW_i h_i|/(sigma*sqrt(sum_i q_i h_i^2)),
    c(q)=sqrt(1-s(q)^2).

Rational endpoint/critical-root enclosures yield s_lower and c_upper over a cell. The valid geometric bound V_r<=max(0,r*c_upper-sqrt(1-r^2)*s_lower)*Z supplies a sharper alternative when a supporting plane at the zero witness is loose. It does not force V_ell=0 unless the entire cell warrants it. No exact-critical optimizer condition is imported.

## Same full eta-safe optimum

Partition the continuous model confidence interval into32cells. Component transition bounds define an outer flow polytope with mass1, mu>=0 and the two relaxed discounted flow inequalities. It contains each true cell model's FULL occupancy polytope. Actual witness policies evaluated throughout that cell lower-bound each V_r. Nominal supporting-plane LP upper bounds receive the normalization remainder, and a feasible LP dual verifies each such bound. The smaller of it and the geometry bound is valid.

The full optimum lower LP uses relaxed epigraph cuts

    t+g_r^Tmu >= V_r_lower-offset-rem_r.

Eta-safety implies the necessary relaxed cut

    g_ell^Tmu+offset >= -eta-rem_ell.

Uniformly eta-safe witnesses give an optimum upper U and consequently F_h(opt)>=V_h_lower-U. Its support-plane necessary cut must ALSO receive rem_h. These cuts preserve every true full eta-safe optimum. A finite bank supplies witnesses, not the benchmark. The LP lower dual thus bounds the same true full optimum even when a local candidate optimizer is imperfect.

Candidate utilities use actual policy deployment bounds. For full-continuum regret, add half-angle-step times (Z_all+Z_candidate) to the largest node deficit, with Z_all=sqrt(1/min(q_lower)-1) and Z_candidate bounded by the candidate's chi interval. The maximum over cells of candidate-regret-upper minus optimum-lower is the same-eta excess certificate. Safety uses the better of a whole-interval lower and the minimum of sound cellwise lowers. Model cells cover a continuum, not a finite evaluation grid.

## Standard robust baseline and limitations

The finite-scenario robust baseline locally optimizes a stationary policy on5confidence models and33correlation nodes with .95eta safety target; two initializations are used. Its scenario constraints and objective are approximations, NOT a continuum guarantee or global-optimum proof. The returned policy receives exactly the same analytic continuous-model certificate as every bank candidate. All methods get the same acquired data at the selected method's stopping time; no separately measured first-stopping-time comparison is asserted.

The fixed .95eta target leaves room for outward safety bounds. Performance remains measured against the SAME eta-optimum, not a .95eta-optimum. This margin and a .95eta nominal candidate were selected in the no-draw population preflight before the fresh protocol was frozen. Candidate selection does not by itself establish superiority over a direct robust method, and the general q-varying theorem's computational assumptions are not fully solved by this structured implementation.

Real-arithmetic inequalities, Clopper-Pearson coverage, ordinary float64 guards and numerical repaired duals are distinct layers. This is not a directed-rounding machine proof, a general neural-RL implementation, or a novelty verdict.
