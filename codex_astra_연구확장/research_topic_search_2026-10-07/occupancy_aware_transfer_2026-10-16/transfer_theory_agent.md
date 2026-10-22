# Occupancy-aware transfer under a public relative transition class

16 October 2026. Proposed continuation theorem and proof.

The preceding general transfer bound is valid but can be vacuous because it perturbs the inverse reference weights in a global operator norm. This alternative works in the nominal reference's weighted coordinates. It uses an explicit likelihood-ratio condition on occupancies, computable nominal flow supports, and an exact residual identity. Its constants contain no explicit negative power of the smallest reference probability. The stronger relative model assumption and its statistical cost remain part of the result.

## 1 Setting and public assumption

Fix a nominal finite discounted MDP Q, discount 0 < gamma < 1, initial distribution d0, raw proxy a, fixed reference policy pi0, and the entire stationary randomized policy class Pi. All action coordinates are retained. Let mu_Q^pi be normalized discounted occupancies, and let q=mu_Q^pi0 have full support. Its normalized raw proxy is

\[
w=(a-q^Ta\mathbf1)/\sigma_Q,\quad
\sigma_Q^2=\sum_iq_i(a_i-q^Ta)^2>0.
\]

Set D=diag(sqrt(q)), m=sqrt(q), v=Dw, T=I-mm^T-vv^T, and B=TD^{-1}. The original raw-moment ambiguity is used: model-specific reference mean zero, variance one, and correlation r in a fixed interval [ell,h], with 0 < ell <= h < 1. Assume the ambient residual reward space is nonzero, so interior-correlation ambiguity is nonempty.

Every actual model P in a declared public confidence class has the same gamma, d0, raw proxy, reference policy, and action coordinates. The main geometric input is a known constant R >= 1 such that, simultaneously for every P in the class, every stationary policy pi, and every coordinate i,

\[
\tag{OR}
R^{-1}\mu_Q^\pi(i)\le\mu_P^\pi(i)\le R\mu_Q^\pi(i).
\]

Zero occupancy coordinates in Q must remain zero in P. In particular R^{-1}q <= q_P <= Rq, so all actual reference occupancies have full support.

One sufficient, stronger transition-level condition is

\[
(1-\rho)Q(s'|s,a)\le P(s'|s,a)\le(1+\rho)Q(s'|s,a),
\quad 0\le\rho<1,
\]

on every transition row, with the same support. The Markov chain tree argument gives

\[
R=\left(\frac{1+\rho}{1-\rho}\right)^{S-1},
\]

where S is the number of states. More precise public reset-kernel or tree bounds can replace this R; every later conclusion only requires (OR).

For completeness, for a fixed pi the discounted occupancy state distribution is stationary for M_P=gamma*P_pi+(1-gamma)*1*d0^T. Entrywise relative transition bounds are preserved under action averaging and reset addition. This reset chain has a single recurrent class: every state can reset to the support of d0, and recurrent states are those reachable from that support. Same-support models have the same reachable recurrent class. A directed spanning tree has S-1 edges, so every positive tree weight ratio is between (1-rho)^(S-1) and (1+rho)^(S-1). Apply the same bounds to each rooted-tree sum and their normalization. Transient-state stationary masses are zero in both models. Finally multiply state masses by the identical action probabilities pi(a|s). Thus the ratio statement includes policies with zero action probabilities or unreachable states; it does not assume that every policy occupancy has full support.

## 2 Work in nominal weighted coordinates

Write q_P,i=r_i q_i, with r_i in [1/R,R], and define

\[
S_P=D_P^{-1}D=\operatorname{diag}(r_i^{-1/2}),
\quad s_P=\sigma_P/\sigma_Q,
\quad \mu_P^w=q_P^Tw.
\]

Actual normalized proxy and whitened proxy are

\[
w_P=(w-\mu_P^w\mathbf1)/s_P,
\qquad v_P=D_P(w-\mu_P^w\mathbf1)/s_P.
\]

The variance variational identity gives

\[
s_P^2=\min_c\sum_iq_{P,i}(w_i-c)^2\in[1/R,R].
\]

Define

\[
a_R=\sqrt R,\qquad k_R=\sqrt R-1,
\qquad l_R=\sqrt R-R^{-1/2}.
\]

Then

\[
\|S_P\|_{op}\le a_R,\quad
\|S_P-I\|_{op}\le k_R,\quad
|s_P^{-1}-1|\le k_R.
\]

These use relative reference changes, rather than a bound of the form ||q_P-q||/q_min^(3/2). They also include the changing raw-proxy normalization without a raw-range/std-floor ratio.

## 3 Exact residual identity

For any signed vector Delta of total mass zero, decompose its nominal whitened vector as

\[
z=D^{-1}\Delta=A v+p,\qquad
A=w^T\Delta,\quad p=Tz.
\]

There is no m component because Delta has coordinate sum zero. Let T_P=I-m_Pm_P^T-v_Pv_P^T and define c_P=T_PS_Pv. Then

\[
\boxed{T_PS_Pp=S_Pp,\qquad
T_PD_P^{-1}\Delta=S_Pp+A c_P.}
\]

Indeed m_P^TS_Pp=m^Tp=0 and

\[
v_P^TS_Pp=(v^Tp-\mu_P^w m^Tp)/s_P=0.
\]

Moreover S_P^{-1}v=D_Pw=s_Pv_P+mu_P^w*m_P is killed by T_P, so

\[
\boxed{c_P=T_P(S_P-S_P^{-1})v,\qquad
\|c_P\|_2\le l_R.}
\]

The last bound follows from ||v||=1 and

\[
\max_{r\in[1/R,R]}|r^{-1/2}-r^{1/2}|
=\sqrt R-R^{-1/2}.
\]

This identity is the important improvement: a nominal residual vector stays residual after the diagonal coordinate change, and only the nominal proxy component leaks into the new residual direction. No ambient projector perturbation bound is required.

For the same fixed Delta, if b_Q(Delta)=||p|| and b_P(Delta)=||T_PD_P^{-1}Delta||, the reverse triangle inequality gives

\[
\boxed{|b_P(\Delta)-b_Q(\Delta)|
\le k_R\|p\|+l_R|A|.}
\]

## 4 Pairwise feature transfer with weighted occupancy error

Consider two actual stationary policies nu,pi, kept fixed when deployed in P and Q. Put Delta_P=mu_P^nu-mu_P^pi, Delta_Q=mu_Q^nu-mu_Q^pi, and suppose E_Delta bounds

\[
\|D^{-1}(\Delta_P-\Delta_Q)\|_2\le E_\Delta
\]

uniformly over the public model class. Define A_Q=w^TDelta_Q and b_Q=||B*Delta_Q||. Then the actual features obey

\[
\boxed{|A_P-A_Q|\le a_RE_\Delta+k_R|A_Q|,}
\]

\[
\boxed{|b_P-b_Q|\le a_RE_\Delta+k_R b_Q+l_R|A_Q|.}
\]

For the first bound, A_P=w^TDelta_P/s_P and |w^T(Delta_P-Delta_Q)| <= ||D^{-1}(Delta_P-Delta_Q)|| because ||Dw||=1. For the second, split the actual residual into the actual residual of Delta_P-Delta_Q and that of the fixed Delta_Q. The former is bounded by ||S_P|| times the nominal weighted error; the exact identity bounds the latter.

Under (OR), coordinatewise |mu_P^pi-mu_Q^pi| <= (R-1)mu_Q^pi. Therefore

\[
\|D^{-1}(\mu_P^\pi-\mu_Q^\pi)\|_2
\le(R-1)\|D^{-1}\mu_Q^\pi\|_2,
\]

and one may take

\[
E_\Delta=(R-1)(\|D^{-1}\mu_Q^\nu\|_2
 +\|D^{-1}\mu_Q^\pi\|_2).
\]

For safety the first policy is the fixed reference, whose nominal weighted norm is ||D^{-1}q||=1.

## 5 Ordinary flow LPs give class-uniform constants

Let U_Q be the full nominal normalized occupancy polytope, and write h_Q(c)=max_{mu in U_Q} c^Tmu. No policy vertices or candidate comparator subset are required in this support LP. Compute valid upper bounds

\[
H\ge h_Q(q^{-1/2}),\quad
J\ge h_Q(c),\quad c_i=\|B e_i\|_2,
\]

\[
M_+\ge h_Q(w),\quad M_-\ge h_Q(-w),\quad
A_{span}=M_++M_-,\quad A_{ref}=\max(M_+,M_-).
\]

Since every normalized occupancy is a convex combination of coordinate vectors, Jensen's inequality gives

\[
\sup_{\mu\in U_Q}\|D^{-1}\mu\|_2\le H,
\qquad\sup_{\mu\in U_Q}\|B\mu\|_2\le J.
\]

Also |w^T(nu-mu)| <= A_span for all mu,nu in U_Q; |w^T(mu-q)| <= A_ref; ||B(nu-mu)|| <= 2J; and ||B(mu-q)||=||Bmu|| <= J.

A sharper optional weighted cap uses coordinate maxima. Compute upper bounds M_i >= h_Q(e_i), then

\[
H_{cap}^2=h_Q((M_i/q_i)_i)
\ge\sup_{\mu\in U_Q}\sum_i\mu_i^2/q_i.
\]

Any valid upper bound on the displayed support gives H_cap after taking its square root. The argument is mu_i^2 <= M_i*mu_i. One may replace H by min(H,H_cap). Also J can be replaced by min(J,sqrt(max(0,H^2-1))), because ||D^{-1}(mu-q)||^2=||D^{-1}mu||^2-1 and T is a contraction. For two occupancies the weighted inner product is nonnegative, so ||B(nu-mu)|| <= sqrt(2)*H; the residual pair cap 2J can therefore be replaced by min(2J,sqrt(2)*H). These are optional improvements; the following simpler formulas already give valid bounds.

Set

\[
E_G=2(R-1)H,\qquad E_C=(R-1)(1+H),
\]

\[
u_G=a_RE_G+k_RA_{span},\quad
v_G=a_RE_G+2k_RJ+l_RA_{span},
\]

\[
u_C=a_RE_C+k_RA_{ref},\quad
v_C=a_RE_C+k_RJ+l_RA_{ref}.
\]

For phi_ell,h(A,B)=max_{r in [ell,h]}[rA+sqrt(1-r^2)B], put

\[
\Delta_G=\phi_{\ell,h}(u_G,v_G),\qquad
\Delta_C=\phi_{\ell,h}(u_C,v_C).
\]

The exact common-reward comparison at correlation r is r*A+sqrt(1-r^2)*b. The feature bounds are uniform over P,pi,nu,r, hence

\[
\boxed{\sup_{P,\pi}|G_P(\pi)-G_Q(\pi)|\le\Delta_G,}
\]

\[
\boxed{\sup_{P,\pi}|C_P(\pi)-C_Q(\pi)|\le\Delta_C,
\quad\sup_{P,\pi}|V_P(\pi)-V_Q(\pi)|\le\Delta_C,}
\]

where V=max(0,C). The inner comparator remains all stationary policies. The policy-occupancy correspondence is used only inside its own model; the proof compares the same policy index across models and includes its actual occupancy change.

For small R-1, all feature errors are O((R-1)(H+J+A_span+A_ref)). The flow supports may be much smaller than q_min-based norm bounds when rare coordinates are also difficult to visit under every feasible policy. They need not be small in every MDP.

### Optional bounds for a particular returned policy

For fixed pi, let mu=mu_Q^pi, h_pi=||D^{-1}mu||, x_pi=w^Tmu, and y_pi=||Bmu||. One may replace E_G by (R-1)(H+h_pi), A_span by max(M_+-x_pi,M_-+x_pi), and 2J by the flow-support radius

\[
J_\pi=h_Q(c^\pi),\qquad c_i^\pi=\|Be_i-B\mu\|_2.
\]

For safety replace E_C by (R-1)(1+h_pi), A_ref by |x_pi|, and J by y_pi. These are uniform over actual models for that fixed stationary policy. An optimum lower bound over the whole true safe class still needs transfer constants uniform over all decision policies, or a separately justified policy-dependent optimization argument.

## 6 Same-eta optimization bracket and actual deployment

If Delta_C < eta, obtain a nominal lower bound L_loose for the full nominal optimum at tolerance eta+Delta_C, and a returned nominal policy certified safe at eta-Delta_C with common-regret upper bound U_tight. On the public class event,

\[
\boxed{V_P(\widehat\pi)\le\eta,\quad
g_\eta^*(P)\in
[\max(0,L_{loose}-\Delta_G),\ U_{tight}+\Delta_G].}
\]

The width bounds the returned policy's excess regret over the actual model's full same-eta optimum. If nominal occupancy repair is used to produce the tightened-safe policy, the occupancy is mixed and converted to a stationary policy in Q. The resulting stationary policy is then deployed in P. No linear-mixture identity between its nominal and actual occupancies is assumed.

The previous nominal reward-cover certificate can supply the two bounds. At every fixed positive eta and epsilon, sufficiently small R-1 and sufficiently accurate nominal optimization give finite error bounds under this public relative class. This is a conditional continuity and optimization statement; it does not supply a new unconditional transition-sampling experiment.

## 7 Numerical support corrections

The costs q^(-1/2), c, and c^pi above are auxiliary flow-support costs; they are not claimed to be admissible normalized rewards. For any such cost f, candidate potential V, normalized flow matrix E_Q and b=(1-gamma)d0,

\[
h_Q(f)\le b^TV+\max_i[f_i-(E_Q^TV)_i]_+.
\]

This follows by adding the maximum positive deficit divided by 1-gamma to every component of V. It applies to all four flow supports without a reward-normalization condition. Upper-bound guards must be used for every H,J,M_+,M_- entering the transfer formula. Computed costs, reference normalization, R and elementary functions also need arithmetic guards; ordinary float64 correction is numerical verification, not a directed-rounding proof.

## 8 Fair comparison and limits

- To compare with the previous universal L1 transfer bound on this same relative class, use e <= rho, q_floor=q_min(Q)/R, and raw_std_floor=sigma_Q/sqrt(R). Using unrelated weaker floors would inflate the old bound unfairly. A tighter valid public e or R can be used in both comparisons.
- The relative model class has known same support, or a separately justified confidence event establishing the displayed positive ratio bounds. A finite observation count cannot establish an unknown transition probability is exactly zero. Sparse structural zeros must be supplied by the model specification, or another confidence construction is required.
- If a rare next-state probability is positive but extremely small, observing enough data to certify a small relative radius may be expensive. A smaller analytic transfer constant does not by itself imply smaller observation cost.
- All transition rows can be unknown within this public class. It is not a one-row or one-parameter model, but it is a stronger class assumption than a general absolute-L1 confidence ball.
- Reference q and normalized proxy vary with P throughout. Their positive support and variance follow from the relative class; they were not held fixed silently.
- The support-function representation, weighted perturbation, Markov chain tree comparison, and feasibility tightening are established tools. This is a specialized, explicit combination for the original raw-moment common-reward target; no general new information-theoretic principle or optimal sample complexity is claimed.
- Evaluating a handful of actual perturbation models can check the implementation but does not prove class-uniformity. The stated class-wide bound follows from (OR), the residual identities, and the full-policy support inequalities.
