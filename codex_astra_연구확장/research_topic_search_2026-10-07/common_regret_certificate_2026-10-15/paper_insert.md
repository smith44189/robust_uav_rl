# Certified approximation of common reward regret

Proposed companion section for the current manuscript. Known dynamics and reference occupancy are assumed throughout.

## An attainable reward cover with an unrestricted comparator

For the raw moment/correlation ambiguity, write feasible relevant rewards as

\[
Z_{\theta,u}=D^{-1}(\cos\theta v+\sin\theta u),
\quad u\in S(T\ker(ED)),\quad
\theta\in[\arccos h,\arccos\ell].
\]

Let uj form an angular alpha-cover, let theta_i include both endpoints with maximum gap Delta, and put kappa=sec(Delta/2), delta=1-cos(alpha). Each resulting reward Zij is attainable under the original ambiguity. Compute Hij=max_nu∈U nu^TZij using an ordinary full-MDP LP. Then GN(mu)=max_ij(Hij-mu^TZij) satisfies

\[
G_N(\mu)\le G(\mu)
\le\kappa G_N(\mu)+\sqrt{1-\ell^2}\delta H_\mu,
\]

where Hmu bounds sup_nu∈U||TD^{-1}(nu-mu)||. A flow-sensitive choice is a further full-MDP LP:

\[
H_\mu=\max_{\nu\in\mathcal U}\sum_i\nu_i
\|TD^{-1}(e_i-\mu)\|.
\]

The bound follows by approximating the maximizing residual direction, interpolating adjacent correlation weights, and applying Jensen's inequality to the occupancy radius. Because mu is an admissible unrestricted comparator, sampled regret is nonnegative, which justifies the interpolation factor.

For eta>0, solve the sampled master with sampled safety constraints at the same eta. This relaxes the true eta-safe problem and supplies a lower bound L. The exact safety loss is phi(-x,y), with phi the continuous arc support; negative proxy gain can produce an interior maximizing correlation. If needed, mix the proposed occupancy with q by the factor min(1,eta/max(0,phi(-x,y))), then recover its stationary policy. Positive homogeneity makes the returned occupancy eta-safe. The displayed regret upper bound U and the master lower bound give

\[
G(\widehat\mu)-g_\eta^*\le U-L.
\]

For every fixed positive eta and epsilon, sufficiently fine finite covers and exact LP solves yield gap at most epsilon. Cover size grows exponentially in the effective residual dimension. Thus this is an explicit approximation certificate for the specified ambiguity, not a general polynomial-time resolution of exact-regret hardness. An exact safety SOC formulation is available for eta=0, but the implemented occupancy-repair procedure has no eta-zero convergence claim.

## Known model verification

We evaluated the certificate on the manuscript's bandit and four previously used finite MDPs, preserving their dynamics and raw proxies. With eta=0.05, all five returned policies passed the full-interval safety oracle and had numerical upper-minus-lower gaps below 0.05. Final gaps were 0.021545, 0.011271, 0.042369, 0.010023 and 0.045104. These are excess-regret upper bounds in normalized reward units, rounded upward.

The rare-visits instance initially had gap 0.163830 under an unconstrained-simplex radius. A flow-sensitive radius tightened the same policy's certificate to 0.010023 without changing its reward cover. Comparator vertices were enumerated only after optimization for an independent oracle check. The optimizer itself used full occupancy LPs for each reward, not a restricted comparator menu.

The numerical calculations use float64, Bellman/primal/dual residual corrections, omitted-subspace allowances, and explicit guards; they are not fully outward-rounded machine certificates. No environment observations, transition learning, or neural training were performed. We make no runtime or sample-efficiency superiority claim.

Finite approximation with a proved missing-value error is established in [Regan and Boutilier, AAAI 2010, Theorem 2](https://www.cs.toronto.edu/~cebly/Papers/Regan_Boutilier_aaai10.pdf) and [IJCAI 2011, Theorem 1](https://www.cs.toronto.edu/~cebly/Papers/ReganBoutilier_onlineMDP_ijcai11.pdf). The present statement supplies the raw-Pearson angular envelope, continuous-correlation safety calculation and same-eta repair in that established framework. Its role is a positive computational complement to the preceding criterion separation and exact-evaluation obstruction.
