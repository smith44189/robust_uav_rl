# A conditional finite-sample influence certificate, and why the current generic screen is asymptotic

2026-10-14. Formal sufficient lemma, not a proposed new optimizer or a demonstrated practical confidence bound. This note does not alter the frozen generic experiment.

## 1. What is fixed before validation

Condition on training data. A stochastic anchor model P0, M stationary candidate policies, the reference policy, initial distribution, discount gamma, raw proxy R, and validation row sample sizes n_j are now fixed. The candidates may depend arbitrarily on training. Validation consists of fresh independent categorical next-state observations for each state-action row j. Counts may depend on training, but not on validation outcomes in this fixed-n statement. Let |R_i| <= Rmax, B=gamma/(1-gamma), and let there be J transition rows and S next states.

The normalized discounted occupancies are mu(P,pi) and q(P)=mu(P,pi_ref). Define

\[
 A(P)=R^T(\mu-q),\quad v(P)=q^TR^2-(q^TR)^2,\quad
 x=A/\sqrt v,\quad \chi=\sum_i\mu_i^2/q_i-1,\quad y=\sqrt{\chi-x^2}.
\]

The robust utility at correlation r is F_r=r x-sqrt(1-r^2)y. All derivatives below include both mu and q and the q-dependent normalization of the raw proxy. The reference candidate has F_r=0 identically and should be certified directly rather than differentiated at y=0.

For x>=0 and public 0<=ell<=h<=1, min_{r in [ell,h]} F_r=F_ell. This condition matters. If x<0, the worst correlation can instead be the interior value r=-x/sqrt(x^2+y^2), when it lies in the interval, or an endpoint. An F_ell certificate alone then need not certify the full interval.

## 2. A simultaneous model event from the same validation data

Let Phat_j be the empirical transition row and allocate error delta_model. The elementary sign-vector Hoeffding bound gives, simultaneously over J rows,

\[
 \|\widehat P_j-P_j\|_1\le
 z_j:=\sqrt{\frac{2(S\log 2+\log(J/\delta_{model}))}{n_j}}
\]

with probability at least 1-delta_model. This follows by expressing the L1 norm as a maximum over 2^S sign vectors; each signed categorical observation lies in [-1,1]. Thus the data-computable anchor radius

\[
 r=\min\{2,\max_j(\|\widehat P_j-P_{0j}\|_1+z_j)\}
\]

contains the true P on that event. The cap 2 is sound because both true and anchor rows are stochastic. Every point of the segment from P0 to P is also stochastic and lies in this ball. No exact q or true model is supplied to the learner.

For a transition direction H with max_j ||H_j||_1<=1, differentiating the discounted resolvent gives, throughout any stochastic segment,

\[
 \|\mu'\|_1,\|q'\|_1\le B,\qquad
 \|\mu''\|_1,\|q''\|_1\le2B^2.
\]

For example d'=gamma (I-gamma T^T)^{-1} H_pi^T d and d''=2 gamma^2 (I-gamma T^T)^{-1} H_pi^T (I-gamma T^T)^{-1} H_pi^T d. Fixed-policy lifting from state occupancy to state-action occupancy preserves the L1 norm. For an unnormalized direction of size e, multiply these bounds by e and e^2 respectively.

The following computed quantities are sufficient floors along the true segment:

\[
 q_*:=\min_i q_i(P_0)-Br>0,\qquad
 \sigma_*^2:=v(P_0)-3R_{max}^2Br>0.
\]

If they fail, this particular certificate is vacuous; one cannot silently replace them by true or point-estimated positive values. Also require A(P0)-2 Rmax B r>=0 to certify the nonnegative-x condition above. These are deliberately conservative conditions.

## 3. Explicit second-derivative bound

Write R=Rmax and sigma=sigma_*. The following are uniform bounds for unit row-L1 directions:

\[
 X_0=\min\{2R/\sigma,\sqrt{1/q_*-1}\},
\]
\[
 X_1=2RB/\sigma+3R^3B/\sigma^3,
\]
\[
 X_2=B^2\left(4R/\sigma+14R^3/\sigma^3+
 \frac{27R^5}{2\sigma^5}\right).
\]

They bound |x|, |x'| and |x''|. To verify the constants, use |A|<=2R, |A'|<=2RB, |A''|<=4RB^2, |v'|<=3R^2B and |v''|<=8R^2B^2, and differentiate x=A v^{-1/2}. The second X0 bound uses x^2<=chi<=1/q_*-1, so it is valid only in the declared positive-variance geometry.

Differentiating chi=sum mu_i^2/q_i-1 gives

\[
 W_1=B(2/q_*+1/q_*^2),\qquad
 W_2=B^2(6/q_*+6/q_*^2+2/q_*^3),
\]

which bound |chi'| and |chi''|. For Z=y^2=chi-x^2, set

\[
 Z_1=W_1+2X_0X_1,\qquad Z_2=W_2+2X_1^2+2X_0X_2.
\]

The floor y_*^2=y(P0)^2-Z1 r must be strictly positive. This definition is not circular: Z1 requires q_* and sigma_*, not y_*. On that condition,

\[
 |F_\ell''|\le H:=\ell X_2+\sqrt{1-\ell^2}
 \left(\frac{Z_2}{2y_*}+\frac{Z_1^2}{4y_*^3}\right).
\]

If g0_j is the row gradient of F_ell at the training anchor, Taylor's integral remainder consequently gives

\[
 \boxed{\left|F_\ell(P,\pi)-F_\ell(P_0,\pi)
 -\sum_jg_{0j}^T(P_j-P_{0j})\right|\le\tfrac12Hr^2.}
\]

The gradient is defined modulo constants within each transition row; both its contrast with probability differences and the ranges used next are invariant to that choice. This is a sufficient deterministic smoothness bound, not a claim that every candidate has a positive y floor.

## 4. Valid finite-sample concentration of the linear term

For each candidate i and row j, let X_ijt=g0_ij(next_state_jt). This is a fixed function of heldout observations conditional on training. Let its observed unbiased sample variance be s_ij^2, and let L_ij=max g0_ij-min g0_ij. For n_j>=2 define

\[
 e_{ij}=\sqrt{\frac{2s_{ij}^2\log(4MJ/\delta_{lin})}{n_j}}
 +\frac{7L_{ij}\log(4MJ/\delta_{lin})}{3(n_j-1)}.
\]

The two-sided empirical Bernstein inequality, followed by a union bound over candidates and rows, gives all linear bounds with probability at least 1-delta_lin. This is the scaled and two-sided version of [Maurer and Pontil, 2009, Theorem 4](https://www.cs.mcgill.ca/~colt2009/papers/012.pdf); the factor 4 comes from applying its one-sided statement in both directions. Range-zero rows contribute zero.

Define

\[
 T_i=F_\ell(P_0,\pi_i)+\sum_j
 \left[\overline X_{ij}-g_{0ij}^TP_{0j}\right],\qquad E_i=\sum_je_{ij}.
\]

Combining the model and linear events, with probability at least 1-delta_model-delta_lin, every candidate satisfying the computed floors and A condition obeys

\[
 \boxed{\min_{r\in[\ell,h]}F_r(P,\pi_i)
 \ge T_i-E_i-\tfrac12H_i r^2.}
\]

The two events can use the same validation observations: their union bound does not require independence between them. The computed H_i may depend on validation through the ball radius because it deterministically controls every model in that confidence ball. The row gradient g0, however, is fixed before validation. One may select any certified candidate after observing the bounds. With delta_model+delta_lin=.05, the finite bank has a joint .95 safety statement. Repeated checkpoint use needs a prespecified error split or genuine time-uniform inequalities.

This lemma only certifies safety. It supplies neither a generic full-regret upper bound nor a full safe-optimum lower bound. The special 3-state certificate has those additional components because its global comparator is analytically tractable.

## 5. Practical limit and the actual experiment

The frozen `adaptive_core.py` evaluates the gradient at the validation plug-in model and uses a Gaussian normal quantile with an estimated variance. It explicitly reports `finite_sample_certificate=False` and `nonlinear_remainder_included=False` for nonreference candidates. That is an asymptotic delta-method screen. Candidate independence from validation does not make its validation-dependent gradient a fixed function for the preceding empirical Bernstein theorem. Its analytic derivative correctly needs both occupancy derivatives and proxy-normalization derivatives; independent derivative checks are appropriate but do not establish finite-sample coverage.

The explicit constants above can be unusably large. For example B=4, R=1, q_*=.02, sigma_*=.5 and y_*=.1 give X1=112, X2=8832 and a second-derivative bound of order 10^10. Even establishing the y floor can demand an extremely small anchor radius. This is a formal proof route, not an efficient replacement that has been evaluated. A practically useful general certificate requires sharper model-dependent curvature control, a certified global optimization over the model set, or a tractable structural family. Numerical bootstrap or a small observed standard error does not supply the missing remainder.

The exact-family validation layer is a rigorous positive control. Its interval-minimax optimizer was already present in `eta_core.py`; its new output here is an explicit safety and full-optimum gap certificate. Neither this standard confidence construction nor the formal Taylor/empirical-Bernstein composition is asserted to be a novel learning algorithm.
