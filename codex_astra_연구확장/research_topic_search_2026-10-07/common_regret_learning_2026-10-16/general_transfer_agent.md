# Uniform transition transfer for common-reward regret and baseline safety

16 October 2026. Proposed proof, independently derived for the continuation stage.

This is a conservative perturbation argument for a known finite discounted model and its nearby alternatives. It includes the change of the reference occupancy and the normalization of a fixed raw proxy. It does not establish optimal statistical rates, a new general perturbation principle, or a general efficient RL algorithm.

## 1 Assumptions and definitions

Models P and Q have the same finite state-action coordinates, initial state distribution, discount 0 < gamma < 1, and all stationary randomized policies Pi. A fixed stationary reference policy pi0 is used in both models. Occupancies are normalized to total mass one:

\[
\mu_P^\pi(s,a)=(1-\gamma)\sum_{t\ge0}\gamma^t
\Pr_{P,\pi}(s_t=s,a_t=a),\qquad q_P=\mu_P^{\pi_0}.
\]

Let a be a fixed, nonconstant raw proxy vector; let W = max_i a_i - min_i a_i > 0. Define

\[
\bar a_q=q^Ta,\quad \sigma_q^2=\sum_iq_i(a_i-\bar a_q)^2,
\quad w_q=(a-\bar a_q\mathbf1)/\sigma_q,
\]

\[
D_q=\operatorname{diag}(\sqrt q),\quad m_q=\sqrt q,\quad
v_q=D_qw_q,\quad T_q=I-m_qm_q^T-v_qv_q^T,\quad B_q=T_qD_q^{-1}.
\]

Assume public constants beta > 0 and sigma0 > 0 satisfy

\[
(q_P)_i,(q_Q)_i\ge\beta,\qquad
\sigma_{q_P},\sigma_{q_Q}\ge\sigma_0.
\]

For a class-uniform result these assumptions must hold for every model in the public class, rather than only for its fitted center. The ambient residual reward space must be nonzero so the raw moment ambiguity is nonempty at interior correlations. Fix 0 < ell <= h < 1 in every model.

Each model uses its own raw-moment reward set: q-mean zero, q-variance one, and correlation with w_q in [ell,h]. Define G_P(pi) as the worst regret of pi against the full stationary-policy comparator for one common realized reward. Define C_P(pi) as the worst loss relative to pi0 under the same ambiguity. Both policies inside any realized comparison are evaluated with that same reward. Put V_P(pi)=max(0,C_P(pi)); C and V have the same eta-safe set for eta >= 0.

The comparison below keeps the actual stationary policy pi fixed across models. It does not identify nominal and actual occupancies.

## 2 Occupancy perturbation

Let

\[
e=\max_{s,a}\|P(\cdot\mid s,a)-Q(\cdot\mid s,a)\|_1,
\qquad d=\min\{2,\gamma e/(1-\gamma)\}.
\]

For every stationary policy pi,

\[
\boxed{\|\mu_P^\pi-\mu_Q^\pi\|_1\le d.}
\]

Indeed its induced state-transition kernels have maximum row L1 difference at most e. The normalized state occupancies satisfy the discounted resolvent identity; the L1 norm of the Markov resolvent is at most 1/(1-gamma), giving gamma*e/(1-gamma). Multiplication by the same conditional action probabilities preserves the state-occupancy L1 difference. Probability distributions also have L1 distance at most two. In particular, delta_q := ||q_P-q_Q||_1 <= d.

For two fixed policies nu and pi, put Delta_P = mu_P^nu - mu_P^pi and similarly Delta_Q. Then

\[
\|\Delta_P-\Delta_Q\|_1\le2d,\qquad
\|\Delta_P-\Delta_Q\|_2\le\sqrt2d,\qquad
\|\Delta_Q\|_2\le\sqrt2.
\]

The L2 estimates use the fact that every displayed displacement has coordinate sum zero: ||z||_2 <= ||z||_1/sqrt(2).

## 3 Normalization and residual-operator perturbation

For any two probability vectors q,q' satisfying the floors, write delta = ||q-q'||_1. Total variation and the raw range give

\[
|\bar a_q-\bar a_{q'}|\le W\delta/2,
\qquad |\sigma_q^2-\sigma_{q'}^2|\le W^2\delta/2.
\]

For the variance inequality use sigma_q^2 = min_c sum_i q_i(a_i-c)^2, evaluate one minimum at the other model's mean, and exchange the models. The squared terms have range at most W^2. Consequently,

\[
|\sigma_q-\sigma_{q'}|\le W^2\delta/(4\sigma_0),\qquad
|\sigma_q^{-1}-\sigma_{q'}^{-1}|\le W^2\delta/(4\sigma_0^3).
\]

Define the explicit constants

\[
L_m=\frac1{2\sqrt\beta},\quad
L_f=\frac W2(\beta^{-1/2}+1),\quad
L_v=\frac{L_f}{\sigma_0}+\frac{W^2}{4\sigma_0^2}.
\]

Then ||m_q-m_q'||_2 <= L_m delta. For f_q = D_q(a-mean_q*1), the decomposition

\[
f_q-f_{q'}=(D_q-D_{q'})(a-\bar a_q\mathbf1)
 +D_{q'}(\bar a_{q'}-\bar a_q)\mathbf1
\]

gives ||f_q-f_q'||_2 <= L_f delta, and normalizing f_q by sigma_q gives ||v_q-v_q'||_2 <= L_v delta.

For unit vectors u,u', the rank-one projectors obey ||uu^T-u'u'^T||_op <= ||u-u'||_2. Therefore

\[
\|T_q-T_{q'}\|_{op}\le(L_m+L_v)\delta.
\]

The inverse square-root map and q floor give

\[
\|D_q^{-1}-D_{q'}^{-1}\|_{op}\le\delta/(2\beta^{3/2}),
\quad \|B_q\|_{op}\le\beta^{-1/2}.
\]

Thus, with

\[
L_{Bq}=\frac1{2\beta^{3/2}}+\frac{L_m+L_v}{\sqrt\beta},
\]

we have ||B_q-B_q'||_op <= L_Bq delta. These bounds do not require the effective residual rank to remain constant. They use the smooth full ambient projection T, rather than attempting to align bases of T*ker(ED) across models.

## 4 A uniform transfer theorem retaining the full comparator

For a fixed pair of policies write

\[
A_P=w_{q_P}^T\Delta_P,\qquad b_P=\|B_{q_P}\Delta_P\|_2.
\]

Mean subtraction disappears because Delta_P has sum zero, so A_P = a^T Delta_P / sigma_qP. The preceding estimates imply

\[
|A_P-A_Q|\le\frac W{\sigma_0}d
 +\frac{W^3}{4\sigma_0^3}\delta_q\le L_A d,
\quad L_A=\frac W{\sigma_0}+\frac{W^3}{4\sigma_0^3},
\]

\[
|b_P-b_Q|\le\sqrt2\beta^{-1/2}d+\sqrt2L_{Bq}\delta_q
\le L_Bd,\quad L_B=\sqrt2(\beta^{-1/2}+L_{Bq}).
\]

At a fixed r, the exact worst comparison is r*A_P + sqrt(1-r^2)*b_P. Its transfer error is at most r*L_A*d + sqrt(1-r^2)*L_B*d. Put

\[
\Lambda=\max_{r\in[\ell,h]}
\{rL_A+\sqrt{1-r^2}L_B\}\le\sqrt{L_A^2+L_B^2}.
\]

This scalar maximum is computed by the same clipped critical-correlation formula as the previous arc oracle. For every stationary policy pi,

\[
\boxed{|G_P(\pi)-G_Q(\pi)|\le\Lambda d,
\quad |C_P(\pi)-C_Q(\pi)|\le\Lambda d,
\quad |V_P(\pi)-V_Q(\pi)|\le\Lambda d.}
\]

For G, take the supremum over the same full stationary comparator nu and the same correlation index r in both models. A uniform bound on each indexed comparison bounds the difference between the suprema. The comparator occupancy may change with the model; that change is already included by the same-policy occupancy perturbation. For C, use nu=pi0 and the same argument. Clipping C at zero is 1-Lipschitz.

No candidate-comparator restriction or fixed-q approximation occurs in this theorem. It is unnecessary to construct a correspondence between individual rewards in the two model-dependent ambiguity sets, because their exact support formula has already taken the reward supremum.

### A sharper computable two-model bound

For two explicitly available models, use d as above and compute their normalized operators directly. The following may replace L_A*d and L_B*d:

\[
\delta_A=\frac{Wd}{\max(\sigma_{q_P},\sigma_{q_Q})}
 +W|\sigma_{q_P}^{-1}-\sigma_{q_Q}^{-1}|,
\]

\[
\delta_B=\sqrt2\left[d\min(\|B_{q_P}\|_{op},\|B_{q_Q}\|_{op})
 +\|B_{q_P}-B_{q_Q}\|_{op}\right].
\]

Then the transfer bound is phi_ell,h(delta_A,delta_B). A numerically evaluated bound for one explicit model pair is not automatically a uniform bound over an entire confidence set. Such a use requires taking its supremum over that set or using the public constants above.

## 5 Same-eta performance after nominal tightening

Let Delta_G and Delta_C be valid uniform transfer bounds for G and V. They may both be Lambda*d. Suppose 0 <= Delta_C < eta and let beta_safe = eta - Delta_C. Let a nominal-model policy pihat satisfy

\[
V_Q(\widehat\pi)\le\beta_{safe},\qquad
G_Q(\widehat\pi)\le g^*_{\beta_{safe}}(Q)+\xi,
\]

where g_eta^*(P) minimizes G_P over the full actual-model eta-safe policy class. Then

\[
\boxed{V_P(\widehat\pi)\le\eta.}
\]

For the performance bound take an actual-model eta-safe optimizer pi*. In Q, the same policy has safety loss at most eta+Delta_C. In the Q occupancy polytope form

\[
\lambda=\frac{\eta-\Delta_C}{\eta+\Delta_C},\qquad
\widetilde\mu_Q=q_Q+\lambda(\mu_Q^{\pi^*}-q_Q),
\]

and recover its stationary policy pitilde. Nominal safety is positively homogeneous about q_Q, so pitilde is beta_safe-safe in Q. Convexity of common regret in the nominal occupancy gives

\[
G_Q(\widetilde\pi)\le\lambda G_Q(\pi^*)+(1-\lambda)G_Q(\pi_0).
\]

Transfer G for the fixed policies before and after this comparison. The resulting exact bound is

\[
G_P(\widehat\pi)-g_\eta^*(P)
\le\xi+(1+\lambda)\Delta_G
 +(1-\lambda)[G_Q(\pi_0)-g_\eta^*(P)].
\]

A simpler computable guarantee is

\[
\boxed{G_P(\widehat\pi)-g_\eta^*(P)
\le\xi+2\Delta_G
 +\frac{2\Delta_C}{\eta+\Delta_C}G_Q(\pi_0).}
\]

One may replace G_Q(pi0) by any certified upper bound, including sqrt(1/beta-1). The nominal known-model certificate from the previous stage supplies xi at beta_safe. This theorem compares with the actual model's full same-eta optimizer, not with a tightened actual comparator.

The proof mixes occupancies only inside Q and then applies uniform same-policy transfer. It does not assume that this policy induces the corresponding occupancy mixture in P, or that mixing action probabilities mixes occupancies.

For Delta_G=Delta_C=Delta, a sufficient target condition is xi <= epsilon/2 and

\[
\Delta\le\min\left\{\eta/2,
\frac{\epsilon}{4(1+M_0/\eta)}\right\},\qquad
M_0\ge G_Q(\pi_0).
\]

Together with Delta <= Lambda*gamma*e/(1-gamma), this gives a finite, explicit accuracy requirement for transition estimation. It is a sufficient condition only; the constants and its joint eta-epsilon dependence are not asserted to be optimal.

## 6 A certificate from two nominal solves

The transfer theorem also gives a directly computable bracket without inserting the coarse reference-mixing cost. Obtain a valid nominal optimum lower bound L_loose at budget eta+Delta_C, and a nominal regret upper bound U_tight for a returned policy certified safe at budget eta-Delta_C. Then

\[
\boxed{g_\eta^*(P)\in
[\max(0,L_{loose}-\Delta_G),\ U_{tight}+\Delta_G].}
\]

The returned policy is eta-safe in P and its excess regret is at most the width of this bracket. To see the lower inequality, every P-eta-safe policy is Q-(eta+Delta_C)-safe, and its Q regret is at most its P regret plus Delta_G. The upper inequality uses the actual deployed stationary policy and uniform transfer. The two solves retain the full nominal comparator and full nominal decision class at their respective budgets. The resulting bracket concerns the full true-model same-eta decision optimum. If Delta_C >= eta, positive-budget radial convergence of the implemented nominal solver is unavailable; the fixed baseline is a separate safe fallback, not a certificate of a useful nonbaseline optimum.

For fixed, predeclared IID observation counts m_i in each of J transition rows, an elementary subset Hoeffding union gives, for S >= 2,

\[
\Pr(\|\widehat P_i-P_i\|_1>e_i)
\le(2^S-2)e^{-m_i e_i^2/2},\qquad
e_i=\min\left\{2,\sqrt{\frac{2\log[J(2^S-2)/\delta]}{m_i}}\right\}.
\]

Thus e=max_i e_i is simultaneous with probability at least 1-delta. Indeed L1 distance equals twice the maximum positive probability discrepancy over subsets; union over all nonempty proper subsets and then all rows. A fitted center Q displaced by at most e_fit from the empirical transition rows has true-model error at most min(2,e+e_fit). This triangle-inequality correction does not establish Q's public-class membership: that still requires a justified fit or a separate verification. Adaptive repeated looks require an appropriate confidence allocation; the displayed bound is not an anytime statement.

## 7 Obstacles and limits

- The universal constants can be extremely loose: inverse visitation and variance floors amplify the perturbation, and a long discount horizon amplifies the transition error. A mathematically valid bound can be computationally or statistically uninformative on the current instances.
- A learned center must satisfy the same public q and variance conditions, or the theorem cannot be applied to it. Observing a large fitted variance alone does not certify a class-wide floor.
- Exact safety eta=0 has no useful positive tightening margin in this transfer argument. Returning the fixed baseline policy is always safe, but this does not prove near-optimal exact-safe regret. No eta-zero learnability claim is obtained.
- Fixed raw proxy, fixed reference policy, common gamma, common initial distribution, and common ell,h are assumptions. Model-dependent changes to any of those inputs require additional error terms.
- The raw-normalized reward ambiguity changes with the model. The theorem explicitly bounds its resulting support function rather than treating the physical hidden reward vector as fixed across models. If the scientific learning problem requires one fixed physical reward to satisfy a transported promise, that is a distinct modeling specification.
- All statements above are exact-arithmetic analysis. Float64 demonstrations need separate numerical guards and are not formal outward-rounded certificates.
- Combining a simulation lemma, normalization perturbation, and robust-feasible-set tightening is established machinery. The specialized result is its explicit application to common-realized-reward regret with changing q and proxy normalization and a same-eta full comparator.
