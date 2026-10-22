# Task-tail gradient boundary correction: mathematical audit

2026-10-07. These are proposed mechanism checks using established orthogonal-moment and kernel ideas. Neither novelty nor an improvement in RL training is established. `boundary_math_protocol.json` fixes the analytic checks before numerical integration; `boundary_math_results.json` records the results.

Let Z have a policy-independent task distribution, mu(Z) be the expected return at a fixed policy, and v(Z)=gradient_theta mu(Z). Let q be the alpha quantile of mu and assume a positive smooth density f at q, no boundary atom, conditional boundary moments, and dominated differentiation. Then G=alpha^{-1}E[1{mu<=q}v] is the task-CVaR gradient. Treat v as fixed while perturbing the estimated mean to mu+t e and recalculating its population quantile q_t. Differentiating P(mu+t e<=q_t)=alpha gives q'_0=E[e|mu=q], and hence

\[
\left.\frac{d}{dt}\frac1\alpha E[1\{\mu+te\le q_t\}v]\right|_{t=0}
=-\frac{f(q)}{\alpha}\operatorname{Cov}(v,e\mid\mu=q).
\]

This is a derivative with respect to mean-estimation error, not a policy Hessian. It explains why a smooth task-mean density alone does not make gradient estimation insensitive to mean errors. At the boundary, tasks with the same expected return can have different gradients. Value-CVaR has a different perturbation structure.

For exact finite-bandwidth orthogonality, use matched smoothing throughout. Put w_h(mu,q)=Phi((q-mu)/h), K_h(mu-q)=phi((mu-q)/h)/h, let q_h solve E[w_h]=alpha, and define

\[
\kappa_h=\frac{E[K_h(\mu-q_h)v]}{E[K_h(\mu-q_h)]},\qquad
G_h=\frac1\alpha E[w_h(\mu,q_h)v].
\]

For held-out observations R and V with E[R|Z]=mu(Z) and E[V|Z]=v(Z), consider

\[
\Psi_h=\widehat\kappa+
\frac1\alpha\left[
w_h(\widehat\mu,\widehat q)(V-\widehat\kappa)
-K_h(\widehat\mu-\widehat q)(\widehat v-\widehat\kappa)(R-\widehat\mu)
\right].
\]

At the true nuisance functions, E[Psi_h]=G_h. Its first derivative with respect to a mean nuisance perturbation e is the sum of -alpha^{-1}E[K_h(v-kappa_h)e] from the first term and its opposite from differentiating the residual in the correction. Derivatives with respect to vhat vanish because the residual has conditional mean zero. The qhat derivative is alpha^{-1}E[K_h(v-kappa_h)]=0. The kappahat derivative is 1-alpha^{-1}E[w_h]=0. Thus the population moment is exactly first-order orthogonal at every fixed h>0, under these assumptions.

Using a hard indicator in the first term with a positive-bandwidth kernel in the second does not give this exact identity: the boundary derivatives use different weights. It may give an approximate cancellation as h tends to zero. Omitting the outer kappa and centering V by kappa leaves a first-order quantile-error term unless tail mass is exactly alpha in the relevant conditional evaluation population. An independently estimated quantile applied to held-out data generally does not have that property.

V can be a pathwise derivative when interchange is valid, or an unbiased likelihood-ratio/reward-to-go policy-gradient observation with a valid baseline. No differentiation through sampled actions is implied. R and V may be correlated within the held-out trajectory; the population cancellation uses their conditional means. Nuisance estimates must be independent of the held-out trajectory conditional on the task, or a separate dependence argument is required. PPO clipping, a biased critic, GAE truncation, and same-trajectory baseline fitting are additional approximation errors not covered by this identity.

An exactly solvable smooth two-dimensional example uses independent standard normals Z1,Z2,epsilon and R_theta=Z1+theta Z2+sigma epsilon. At theta=0, mu=Z1, v=Z2, alpha=1/2, q_h=kappa_h=G_h=0. Set muhat=Z1+t Z2 and retain the exact v and kappa for this mathematical check. Symmetry keeps the hard and smoothed population quantiles zero. With c=sqrt(2/pi),

\[
E[\widehat G_{smooth,naive}]
=-\frac{ct}{\sqrt{1+t^2+h^2}},\qquad
E[\Psi_h]
=-\frac{ct^3}{(1+t^2+h^2)^{3/2}}.
\]

The first-order error vanishes; the cubic remainder is a symmetry property of this example, not a universal rate. For a hard first-term indicator, the corrected derivative at t=0 instead equals -c+c/sqrt(1+h^2), which is nonzero for positive h.

There is a real variance price. In the same example at perfect nuisance values t=0 and with the privileged observation V=Z2, the correction adds

\[
\frac{2\sigma^2}{\pi h\sqrt{h^2+2}}
\]

to the per-observation variance, while the uncorrected smoothed gradient variance is 1+(2/pi)arcsin(1/(1+h^2)). The additional term grows as 1/h. Correlation with a genuine score-gradient observation can change total variance, so this is a counterexample to automatic variance improvement rather than a universal variance formula. Averaging independent reward replicas reduces the residual noise variance but consumes simulation budget.

The target at finite h is G_h, not the original hard-tail gradient. Smoothness can yield a small smoothing error, but must be stated and checked; no finite-M general unbiased-CVaR claim follows. Generic unknown conditional means with noisy rewards also raise a nonregular boundary-inference issue. A new paper would need to establish a useful total-error or learning advantage after accounting for nuisance fitting, smoothing, variance, and all simulation costs. The cancellation identity alone is not enough.

## Bounded-reward nonregularity witness

A contextual bandit already exhibits the issue. Let Z1,Z2 be independent uniform[-1,1], A be Bernoulli(1/2), and R be Bernoulli with conditional mean

\[
m_a(z)=\tfrac12+c z_1+d(2a-1)z_2,\qquad c=d=0.1.
\]

All reward means lie in [0.3,0.7]. For the policy P_theta(A=1)=sigmoid(theta), at theta=0 the task mean is mu=1/2+c Z1 and its policy derivative is v=(d/2)Z2. The median is q=1/2 and the task-CVaR gradient G is zero. Perturb both action reward means by t h_epsilon(Z1)Z2. This changes mu but leaves v unchanged.

Choose h_epsilon(x)=sqrt(315/128)*epsilon^{-1/2}*(1-(x/epsilon)^2)^2 on |x|<=epsilon and zero outside. Then E[h_epsilon(Z1)^2]=1 and h_epsilon(0) diverges as epsilon^{-1/2}. For each fixed epsilon this defines a valid local smooth, differentiable-in-quadratic-mean Bernoulli regression submodel for sufficiently small |t|. Its observation score is

\[
s_\epsilon(O)=\frac{R-m_A(Z)}{m_A(Z)(1-m_A(Z))}h_\epsilon(Z_1)Z_2,
\]

and 4/3 <= E[s_epsilon^2] <= 100/63 uniformly in epsilon. In contrast, the boundary derivative above gives

\[
\partial_tG(P_{t,\epsilon})|_{t=0}
=-\frac{d}{6c}h_\epsilon(0),
\]

which is unbounded. If an L2 influence function D existed, each derivative would equal E[D s_epsilon] and therefore be bounded by ||D||_2 ||s_epsilon||_2. This contradiction proves nonexistence of a finite-variance influence function for the hard task-CVaR gradient in this rich conditional-reward model. In particular, no regular asymptotically linear root-n estimator exists there. `nonregularity_audit.py` checks the normalization, bounded score information, and exact derivative against numerical integration; the proof rests on the displayed identities, not the numerical checks.

The task-CVaR value is different: at this fixed on-policy distribution it has bounded influence function q-CVaR+alpha^{-1}1{mu<=q}(R-q). This gives a precise value-versus-gradient distinction. It does not refute root-n results under a correctly specified finite-dimensional reward model, given exact task means, alternative active observation oracles, or task gradients constant along the boundary. A universal if-and-only-if characterization, a minimax finite-sample rate, and a claim about arbitrarily growing replicate counts are not proved here. Novelty still requires checking the semiparametric conditional-risk literature.

## Conditional active-sampling calculation

For a finite task pool with reference probabilities p_i, write the scalar correction coefficient as c_i=K_h(muhat_i-qhat)(vhat_i-kappahat)/alpha, and Z=sum_i p_i|c_i|. For 0<lambda<1 choose q_i=lambda p_i+(1-lambda)p_i|c_i|/Z, with q=p when Z=0. An importance-weighted correction using independent held-out rewards then has second moment

\[
\sum_i\frac{p_i^2}{q_i}c_i^2 E[(R_i-\widehat\mu_i)^2]
\le\frac{Z^2}{1-\lambda}\max_i E[(R_i-\widehat\mu_i)^2].
\]

The ordinary weighted policy-gradient part has second moment at most its reference second moment divided by lambda. The combined second moment is bounded by twice the sum of these two bounds. Thus the passive 1/h correction variance can be controlled independently of h if Z, residual moments and base-gradient moments remain uniformly bounded. This is a direct importance-sampling calculation, not a new theorem.

`active_boundary_math.py` evaluates the identity exactly on a fixed pool, without sampling noise. With correct nuisance quantities, alpha=lambda=1/2, a regular uniform mean grid and unit reward noise, reducing h from 0.2 to 0.025 raises passive variance from 4.595 to 24.539 while the mixed proposal raises it from 4.071 to 5.618. At h=0.5 the active proposal is slightly worse (2.601 versus 2.576): there is no universal finite-bandwidth advantage.

Three failure cases delimit this calculation. An incorrect proposal that misses the relevant gradient contrasts leaves the passive variance scaling unchanged. Using that same incorrect gradient in the correction may reduce variance while preserving a biased target (the saved example has expected gradient -0.2 when the true gradient is zero). A mean critic that predicts a plateau can make Z proportional to 1/h, even when the true task means are well spread. Moreover, fitting the nuisance models, normalizing a population proposal, generating task features and resetting tasks all incur costs outside this conditional calculation. A finite-pool result also needs a separate argument before it describes a task population.
