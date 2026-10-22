# A useful finite-model-confidence safety and full-optimum certificate

2026-10-14

This implementation is restricted to the previously declared two-state, two-action orientation family, theta in [-.1,.1], gamma=.8, initial state uniform, reference actions uniform, fixed q=(.25,.25,.25,.25), fixed standardized raw proxy 2V, ell=1/sqrt(2), h=.9. Knowing q does not reveal theta. The generative learner sees four rows of Bernoulli successor observations; it does not see true theta or any true-optimum value. The construction below is a finite-sample statistical certificate. The solver and trigonometric envelopes use ordinary float64 with explicit guards, not formal directed rounding.

## Model event and actual deployed policy

The known sine contrast estimates sin(theta). The prior proved Hoeffding bound gives a clipped point theta_hat and radius K/cos(.1)*sqrt(log(2/alpha)/(2m)), K^2=160/61, after m independent observations per row. Its intersection with [-.1,.1] covers true theta with probability at least1-alpha. One model event covers every stationary candidate simultaneously, including candidates chosen from the same observations. Only planned observation checkpoints need error allocation. No Gaussian approximation, validation split, or candidate-wise statistical error is used.

For a fixed stationary candidate pi, its actual discounted state-1 mass has the form d1(theta)=N(theta)/D(theta), where N and D are affine in cos(theta),sin(theta) and D>=1-gamma. All extrema on a closed theta interval occur at endpoints or roots of A sin(theta)+B cos(theta)+C=0. The helper enumerates these roots and expands the range by a numerical guard. Actual occupancy is affine in d1: mu(d1)=((1-d1)pi0,d1*pi1). It is not the nominal occupancy and is not assumed linear in policy probabilities.

For fixed q and proxy, F_r(mu)=r V^Tz-sqrt(1-r^2)||Proj_{Vperp}z||, z=2(mu-q), is concave in mu. Its minimum over the enclosed occupancy segment is bounded below by its values at the two segment endpoints. This holds for every r and also for G(mu)=min_r F_r(mu). Thus the smaller full-interval safety value at the two occupancy endpoints is a safety lower for the candidate over the whole continuous theta interval. It has no large generic Hessian remainder.

## Uniform comparator bounds in a model cell

Partition the same confidence interval into a fixed number of cells. This adds no statistical error: all cells together cover the original event. On a cell, compute componentwise transition bounds p_min<=P(next1)<=p_max. Any true feasible normalized occupancy satisfies

    (C1-gamma*p_max)^T mu <= (1-gamma)rho1
    -(C1-gamma*p_min)^T mu <= -(1-gamma)rho1
    mu>=0, sum(mu)=1.

These form a convex outer flow polytope. Every true model's full occupancy set is included; the polytope can contain extra occupancies. The convex whitening norm has its maximum at a vertex. All possible active sets of this four-variable polytope are enumerated, with an outward guard. The universal simplex bound sqrt(3) is also available.

For each correlation grid node, fixed witness policies provide a uniform V_r lower: actually deploy each witness at every model in the cell using the analytic occupancy enclosure and take its utility lower. The reference ensures V_r>=0. A global norm-ball support plane F_r(mu)<=g_r^Tmu+offset gives a uniform V_r upper by maximizing that plane over the outer polytope. A feasible LP dual certifies this bound even if a numerical concave optimization was imperfect. Fixed-critical geometry additionally gives V_ell=0 and V_r<=(r*c-sqrt(1-r^2)*ell)*Z_outer for r>ell; the smaller of the two valid uppers is used.

## Lower bound on the SAME full eta-safe optimum

Minimize an epigraph t on the outer flow polytope, with t>=0. For every correlation grid node and support anchor, add

    t + g_r^Tmu >= V_r_lower - offset.

Also add the necessary eta-safety cuts g_ell^Tmu+offset>=-eta. These are relaxations: a truly eta-safe policy has F_ell>=-eta and F_ell<=its support plane. The lower bound uses the full policy comparator, not the candidate bank optimum. Restricting to a grid only relaxes full-continuum regret.

There is one further proved optimality condition. In this family the maximum exact-safe axis has tau>=5/7. Its full regret equals V_h-a_h*tau, a_h=h*c-sqrt(1-h^2)*ell. Every global full eta-safe optimum has regret no larger than this feasible point, hence F_h>=a_h*tau and alpha>=tau. Therefore x>=c*5/7 and F_h>=a_h*5/7 hold at every full eta-safe optimum. These are necessary optimality conditions, not an arbitrary restriction on the benchmark. The LP may add the x inequality and upper-support necessary cuts for F_h. It still contains each true full optimum. A repaired feasible lower LP dual is consequently a lower bound on R_eta^*(theta) for every theta in the cell.

## Full correlation interval and selection

Use a uniform grid in t=arcsin(r). At every true model, V_r-F_r(candidate) is Lipschitz in this angle with constant at most Z_outer+Z_candidate, since each utility's angle derivative is bounded by its whitening norm. A nearest grid node is at most half a grid gap away. Add .5*angle_gap*(Z_outer+Z_candidate) to the largest nodewise regret upper. Subtract the same cell's optimum lower. Taking the maximum excess upper over all cells certifies the candidate against the SAME true eta-safe full-policy optimum throughout the confidence interval.

Select the smallest excess upper among candidates with safety lower>=-eta. The reference is always available. Report a joint certificate only if this excess upper<=epsilon. An unconfirmed certificate is not a true-performance failure. An interval grid is not treated as the original continuous model set: the entire theta interval is enclosed analytically and the remaining correlation grid error is explicitly added.

The nominal candidate optimizer uses a numerical correlation grid. No global nominal optimizer or theoretical solver-error xi is asserted from its local status. Instead the direct certificates prove the quality of each returned candidate relative to the full optimum; this is how the prototype avoids substituting a finite-bank benchmark for the theorem's benchmark.

## Limits

The finite-sample statement relies on the known orientation-family promise, fixed q/proxy, valid generative row samples, the fixed sample sizes and accounted checkpoint errors. It does not certify arbitrary empirical MDPs, changing-q model families, a learned reward correlation, or neural controllers. The separate geometry transfer theorem covers varying q under its broader class and optimization assumptions; this concrete prototype does not implement general class projection or general global optimization. Statistical exactness of the model event and deterministic inequalities are different from formal floating-point proof or publication novelty.
