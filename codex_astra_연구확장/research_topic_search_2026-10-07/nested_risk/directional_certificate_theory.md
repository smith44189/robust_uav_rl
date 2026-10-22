# Finite-task directional sign certificate: exact box radius

Date: 2026-10-07. This is a derivation and numerical audit of a specific finite-task functional. The confidence-sequence argument and distance-to-an-alternative interpretation are standard pure-exploration ideas; this note does not establish novelty or instance-optimal allocation.

## Target and observation model

Fix a policy parameter and a direction before collecting these observations. There are N fixed, equally weighted tasks and 1 <= k < N. Task i has return mean mu_i and directional derivative g_i. Let S_0 be its k smallest-mean tasks, initially assuming a positive gap between the kth and (k+1)st means. The target is F = (1/k) sum_{i in S_0} g_i. This is the directional derivative of the finite-pool lower-tail mean. It is not the population-task CVaR gradient, a finite-step improvement guarantee, or a guarantee for a direction selected adaptively from the same observations.

Each sampled task produces a paired observation (R,G), with E R = mu_i and E G = g_i. Per-task draws are independent over time. Their centered coordinates have known sub-Gaussian proxies sigma_mu_i > 0 and sigma_g_i > 0. R and G in the same draw may be correlated. The per-task iid streams may be sampled adaptively. For a genuine likelihood-ratio G, its baseline and score must preserve unbiasedness. A known bounded range supplies a valid Hoeffding proxy; a fitted sample variance is not automatically a known proxy, and a Gaussian-product policy gradient need not be sub-Gaussian.

## Exact product-box interval

For mean intervals [l_i,u_i], a k-subset S can be a weak bottom-k set if and only if

    max_{i in S} l_i <= min_{j not in S} u_j.

Necessity follows from any feasible ranked means. Sufficiency follows by assigning selected means their lower endpoints and excluded means their upper endpoints. For a threshold t, all u_i < t must be selected, all l_i > t must be excluded, and the other tasks are ambiguous. For every feasible S, t = max_{i in S} l_i is an enumerated endpoint and S is one of the permitted completions at t. Therefore exact extrema are obtained by enumerating the at most 2N endpoints and filling the remaining slots with the smallest gradient lower bounds or largest gradient upper bounds. Runtime is O(N^2 log N).

Boundary ties are deliberately treated as all weak bottom-k faces. At a true tie, the positive-direction derivative of the lower-tail mean is the minimum of the active-face directional gradients. Requiring the entire interval to be positive is sufficient, and can be conservative for other one-sided questions. This is not an exact optimizer for an arbitrary stable-index tie-breaking convention.

## Exact standardized distance to a nonpositive alternative

For r >= 0, form the box around the TRUE parameters with coordinate radii r sigma_mu_i and r sigma_g_i. Suppose F > 0. Define rho_star as the smallest r for which this box permits a weak bottom-k set whose average gradient is nonpositive. For each k-subset S, write

    a(S) = max_{i in S, j not in S} (mu_i - mu_j)_+ / (sigma_mu_i + sigma_mu_j),
    b(S) = (sum_{i in S} g_i)_+ / sum_{i in S} sigma_g_i.

Then, exactly,

    rho_star = min_{|S|=k} max{a(S), b(S)}.

Proof: ranking S is feasible precisely when every selected lower endpoint is no larger than every excluded upper endpoint; these pairwise inequalities are equivalent to r >= a(S). The smallest sum of selected gradients in the box is sum_S g_i - r sum_S sigma_g_i, which is nonpositive exactly when r >= b(S), except that a negative original sum already needs zero gradient perturbation. Mean and gradient coordinates vary independently in this PRODUCT BOX, even when the observations are paired. Union over S gives the formula. This is not the correlated-Gaussian KL distance.

The threshold interval algorithm combined with scalar bisection computes rho_star to numerical precision in polynomial time, without enumerating all subsets. This is a computational fact about the product-box certificate, not a proof that this certificate is statistically optimal. Negative F is handled by replacing g by -g. A zero target has rho_star = 0 and cannot be uniformly classified by this positive-margin argument.

## Simultaneous confidence and the factor of two

At task count n, put

    beta_n = sqrt(2 log(2 N pi^2 n^2 / (3 delta)) / n),
    radius_mu(i,n) = sigma_mu_i beta_n,
    radius_g(i,n) = sigma_g_i beta_n.

The sub-Gaussian two-sided bound is 3 delta / (N pi^2 n^2) for each coordinate at each n. Summing over both coordinates, N tasks, and all n gives total failure probability at most delta. No independence between the two coordinates is needed. This event holds for adaptively sampled task counts and a data-dependent stopping time.

On this event, if all tasks have n observations, the empirical-centered confidence box is contained in the TRUE-centered box with radius 2 beta_n. One beta_n accounts for estimation error of its center; the other accounts for the displayed confidence interval. Thus

    2 beta_n < rho_star

is sufficient for a positive sign certificate. Omitting this factor of two would confuse a true-centered stability calculation with a random empirical-centered certificate. A sufficient uniform-round count satisfies

    n > (8 / rho_star^2) log(2 N pi^2 n^2 / (3 delta)).

Consequently the total sufficient sample count is

    O(N rho_star^-2 [log(N/delta) + log(1/rho_star)])

in the small-positive-margin regime, up to integer rounding. This is a sufficient bound, not a matching lower bound. With unequal counts, the same conclusion holds whenever every beta_{n_i} < rho_star/2. A fixed finite budget may end without a certificate. The current greedy lookahead allocation has no proved termination, optimality, or complexity guarantee.

## Four-task separation and necessary negative control

Take N=4, k=2, all proxies equal to 1, and 0 < epsilon < 1:

    mu = (0, 1, 1+epsilon, 3),
    g  = (-1, 2, 2, -10).

The true tail is {0,1}, F=1/2, and rho_star=1/2 for every such epsilon. The two close tasks have the same gradient; confusing them does not change the target. The very negative task remains separated by a substantial mean gap. Mean-tail identification nevertheless has standardized stability radius epsilon/2. Thus the sign certificate's sufficient cost remains bounded as epsilon -> 0 while exact-tail identification encounters the shrinking rank gap. This is a concrete separation of inference targets, not a new generic pure-exploration phenomenon.

Keep the means and change only the third gradient to -2:

    g = (-1, 2, -2, -10).

The true F remains 1/2, but selecting {0,2} makes it negative. Its ranking becomes feasible at radius epsilon/2, so rho_star=epsilon/2. The resulting sufficient sign-certification cost now scales as epsilon^-2, apart from logarithms. This prevents interpreting 'no exact tail identification required' as 'mean ranking is irrelevant'.

A standard change-of-measure argument shows that this negative-control dependence is intrinsic in the independent unit-variance Gaussian coordinate model. Change only the means of tasks 1 and 2 to 1+epsilon/2+eta and 1+epsilon/2-eta, respectively, with eta>0 tending to zero. The tail becomes {0,2}, with negative average gradient, while the per-observation KL divergence on either changed task tends to epsilon^2/8; all other tasks have zero KL. For any algorithm which is delta-correct on both sign classes, with delta<1/2, the expected stopped counts satisfy

    E[T] >= 8 kl(1-delta, delta) / epsilon^2,

by the standard adaptive-sampling change-of-measure inequality and eta -> 0. This uses total paired observations T. It is not a new lower-bound technique. In the benign-gradient example, the uniform certificate has an epsilon-independent high-probability stopping bound, so the contrast genuinely changes the rank-gap dependence. This statement does not assert an instance-optimal algorithm or an expected stopping-time bound for the current heuristic.

## Beyond the box: exact KL alternative caveat

For independent Gaussian mean/gradient coordinates with known variances and a fixed strictly positive allocation w, the alternative distance for a specified selected set separates into a one-dimensional weighted rank projection and a selected-gradient halfspace projection. For correlated paired observations the Gaussian Mahalanobis objective couples the two projections and this separability is lost. Minimization over all k-subsets remains a combinatorial issue; a Lagrange min/max swap does not automatically solve it. Generic lower bounds, Track-and-Stop principles, and functional confidence propagation are existing methods. A research contribution would need a genuinely useful specialized complexity characterization or allocation algorithm and comparisons against strong functional pure-exploration baselines, beyond a tail-ID-only comparator.

The source `directional_stability_audit.py` verifies the radius formula against independent numerical bisection of the root pilot's threshold routine, checks the exact four-task examples, and independently recomputes the Gaussian pilot's reported summaries. It does not rerun or alter any experiment.

## Conditional finite-step consequence from a known smoothness tube

The local sign certificate alone does not justify an arbitrary finite policy step. There is, however, a direct sufficient finite-step extension that does not necessarily reintroduce harmless rank-gap dependence. Assume known constants L_i satisfying |mu_i''(t)| <= L_i throughout a predeclared segment 0 <= t <= eta_max along the fixed policy direction. Given valid initial intervals [lmu_i,umu_i] and [lg_i,ug_i], every t in [0,eta] for eta <= eta_max satisfies

    mu_i(t) >= lmu_i + eta min(lg_i,0) - (L_i eta^2)/2,
    mu_i(t) <= umu_i + eta max(ug_i,0) + (L_i eta^2)/2,
    g_i(t)  >= lg_i - L_i eta,
    g_i(t)  <= ug_i + L_i eta.

These inequalities follow from Taylor's theorem and the uniform derivative Lipschitz bound. Apply the same box oracle to these expanded intervals, and call its lower bound c. If c>0, then the finite-pool lower-tail value improves by at least c eta. Indeed, this value is a minimum over finitely many smooth subset-mean functions, so it is absolutely continuous on the segment and its derivative almost everywhere equals the derivative of an active subset mean. Every possible active subset derivative is at least c. Integrating gives the claim, including mean-order switches and boundary ties.

The initial simultaneous confidence event implies this statement for every eta considered by the deterministic tube construction; selecting a certified eta from those data does not need an additional union bound. The constants must hold uniformly on the predeclared segment. Estimating an unknown L_i without a separate guarantee does not meet this assumption, and generic RL smoothness bounds may be too loose to be useful.

For the benign four-task linear example above, L_i=0 and eta=1/10 give c=1/2 and actual improvement 1/20 for every 0<epsilon<1. Even initial intervals of radius 1/20 on every mean and gradient yield c=9/20 and certified improvement 9/200, although they do not identify the tail for epsilon<=1/10. In the conflicting example the first adverse tail switch occurs at eta=epsilon/4, after which the derivative is -3/2 while the first and third tasks form the tail. Actual improvement becomes negative beyond eta=epsilon/3, provided the fourth task has not already made it worse. Thus the fixed-step separation is real in these examples. This remains elementary interval analysis under a known-smoothness assumption, not a new generic policy-improvement theorem.

`directional_finite_step_audit.py` verifies these statements in Fraction arithmetic, plus entire-path interval containment and the endpoint improvement inequality for 300 quadratic task families.
