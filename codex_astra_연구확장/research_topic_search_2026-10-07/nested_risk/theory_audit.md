# Finite-replication task-tail policy gradients: independent audit

Date: 2026-10-07. This is a mechanism audit, not a novelty claim or a general unbiased-CVaR theorem. The original numerical protocol and runner remain unchanged. `verify_gradient_audit.py` independently reconstructs all 128 arrays of 5,000 batch estimates and performs exact rational checks; `verification_results.json` records 672 passing checks and a maximum reconstruction error of 2.22e-16.

At a fixed policy parameter, let tasks be independent of the policy, let `mu_i` be task i's expected return, and let `g_i = gradient mu_i`. Independent trajectories within a task supply scores `S_ij` and unbiased policy-gradient observations `H_ij=(R_ij-b_ij)S_ij`. A baseline is valid here only when its score contribution has conditional expectation zero. A sufficient condition is that it depends on the task and selection/training data but is independent of the held-out action/trajectory, conditional on those data. A fitted baseline that uses the held-out return needs a separate justification. Policy-dependent baselines are treated as stop-gradient quantities in this estimator.

For N tasks, choose exactly k=alpha*N tasks, with a deterministic or independent tie rule. The denominator is the fixed k, not a random count obtained by thresholding with uncontrolled ties. Write I_i for selection from the same M trajectories and Hbar_i for their mean gradient. Conditional on the task batch Z,

\[
E[\widehat G_{same}\mid Z]
=\frac1k\sum_i P(I_i=1\mid Z)g_i
+\frac1k\sum_i \operatorname{Cov}(I_i,\overline H_i\mid Z).
\]

The first term already uses noisy task membership. The second is selection-gradient dependence. Changing a task baseline by a constant c_i changes this expectation by

\[
-\frac1k\sum_i c_i E[I_i\overline S_i\mid Z],
\]

which need not vanish. Thus finite-sample selection can destroy the usual baseline invariance even when the underlying policy-gradient observation is unbiased before selection.

For replica j, select k tasks using only the other M-1 replicas; denote the mask by I_i^(-j). Conditional on all tasks and that fold's selection data, the held-out trajectories are independent of the mask. Therefore

\[
E\left[\frac1k\sum_i I_i^{(-j)}H_{ij}\mid Z,\mathcal D_{-j}\right]
=\frac1k\sum_i I_i^{(-j)}g_i.
\]

Averaging over j preserves this identity in expectation. Folds overlap and are dependent; Monte Carlo standard errors must use independent whole batches, as the primary runner does. Equal-cost twofold splitting has the same identity with fewer selection replicas.

Two useful consequences are exact at finite M. If every task has the same gradient g_0, the expected cross-fitted estimate is g_0. More generally, if a direction d satisfies d^T g_i >= gamma for every task in the batch, then d^T E[G_crossfit|Z] >= gamma. This follows from nonnegative weights summing to one. It is a common-direction preservation statement, not a guarantee that a finite update improves the CVaR objective.

The limitation is equally important. Let I_i^* select the k smallest true task means, and let pi_i be the selection probability for one cross-fitting fold. Then

\[
E[\widehat G_{crossfit}\mid Z]-\frac1k\sum_i I_i^*g_i
=\frac1k\sum_i(\pi_i-I_i^*)(g_i-c)
\]

for any fixed vector c, because both sets of weights sum to k. Membership error multiplied by gradient heterogeneity remains. The empirical true-task-tail gradient on the right is itself distinct from the population task-CVaR gradient at finite N. Under the usual differentiability/no-boundary-atom conditions, the latter is alpha^{-1} E[1{mu(Z)<=q_alpha} g(Z)]. Cross-fitting alone removes neither membership error nor finite-N quantile error.

The exact bounded examples use two equally weighted tasks z=(-1/2,1/2), two trajectories each, alpha=1/2, and Bernoulli action probability 1/2. Action 0 returns z; action 1 returns z+delta_i+2*epsilon with epsilon uniform on {-1,+1}. Each trajectory has three possible outcomes, so 81 combinations suffice. At delta_0=delta_1=1/5, the target gradient is 1/20. The same-batch expected gradient is -411/2560 with zero baseline, -27/160 with the exact task-mean baseline, and +289/2560 with constant baseline 5. Cross-fitting is 1/20 for all three baselines. These numbers do not rely on unbounded Gaussian noise.

With delta=(1/5,4/5), cross-fitting gives 31/320 while the target remains 1/20. With conflicting task gradients delta=(1/5,-4/5), cross-fitting gives -9/320 while the target is +1/20: residual task misclassification can itself reverse the CVaR gradient. This is why an unconditional unbiasedness or descent claim would be false.

The population result in [RoML, NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/file/d74e6bfe9ce029526e69db14d2c281ec-Paper-Conference.pdf) concerns tail membership determined by true task values. Its practical repeated-rollout filtering motivates this audit; the audit is not a refutation of the population differentiation identity. [Cakmak, Wu and Zhou](https://arxiv.org/abs/2007.05860), Section 3.2.3, already analyze nested CVaR gradients: Proposition 3.12 gives vanishing bias and O(N^{-1/2}) under their assumptions and N=Theta(M); Theorem 3.13 gives strong consistency. Generic splitting/debiasing is also established, including [He and Kasiviswanathan, NeurIPS 2023](https://arxiv.org/abs/2304.10613), whose main results concern smooth conditional stochastic optimization. A paper contribution would require a sharper relevant result and convincing learning evidence beyond these elementary independence identities.

## Residual bias and the replication budget

There is a simple conditional finite-task bound. Order the true means, put q_N=mu_(k), and let m=M-1 selection replicas be independent and uniformly sigma-sub-Gaussian. With probability at least 1-delta, every selection mean error is at most

\[
\epsilon=\sigma\sqrt{2\log(2N/\delta)/m}.
\]

On this event, every task whose membership differs between true and noisy k-smallest selection has |mu_i-q_N|<=2 epsilon: a wrongly included task must displace a truly selected task, and their true means differ by at most twice the estimation error. Define the empirical boundary mass D_N(r)=N^{-1} sum_i 1{|mu_i-q_N|<=r}. If a vector c, L and eta satisfy ||g_i-c||<=eta+L|mu_i-q_N| for tasks in that band, the difference of the two selected mean gradients is at most

\[
\frac{\eta+2L\epsilon}{\alpha}D_N(2\epsilon).
\]

If ||g_i||<=G globally, the conditional expected membership bias is bounded by this expression plus 2G delta. The deterministic ranking argument is elementary; `margin_bias_audit.py` checks it on a small exhaustive perturbation lattice. It is not a bound on the removed covariance term, and it is relative to the finite-task oracle rather than the population CVaR gradient.

For regular boundary mass proportional to epsilon, this suggests eta/sqrt(M) plus L/M, up to logarithms and finite-N boundary counts. The faster term requires strong local gradient homogeneity. Smoothness of the scalar task-mean distribution alone does not provide it: multidimensional tasks with similar expected return can have very different policy gradients.

Two closed-form population examples quantify the distinction without Monte Carlo. Let Z be uniform on [-1,1], mu(Z)=Z, and the selection mean be Z+Normal(0,1/m). Symmetry makes its population median zero. Independently evaluating g(Z)=sign(Z) gives residual bias asymptotic to sqrt(2/pi)/sqrt(m), whereas g(Z)=Z gives residual bias asymptotic to 1/(2m). At m=15 the biases are 0.2060065 and 0.0333265 respectively; at m=255 they are 0.0499655 and 0.0019608. `margin_bias_results.json` records closed-form versus numerical quadrature checks (259 checks passed). These calculations intentionally use a population noisy quantile and do not measure finite-N empirical-quantile error.

Balancing an assumed outer error N^{-1/2} with M^{-1/2} or M^{-1}, under T=NM, gives the familiar fourth-root or cube-root error scales. This is only a scaling guide here. In particular, the N proportional to T^{2/3}, M proportional to T^{1/3} allocation is already classical in [nested risk simulation](https://www.federalreserve.gov/pubs/feds/2008/200821/200821pap.pdf), and adaptive/multilevel risk estimation has substantially stronger prior results ([Giles and Haji-Ali](https://arxiv.org/abs/1802.05016)). Repackaging that law as an RL contribution is not justified.
