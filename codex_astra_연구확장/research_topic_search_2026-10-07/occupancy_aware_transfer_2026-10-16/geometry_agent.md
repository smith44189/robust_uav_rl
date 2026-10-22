# Class-uniform occupancy geometry from relative reset transitions

16 October 2026. Independent derivation. This note changes no prior-stage
artifact. The bounds concern every stationary randomized policy, including
policies with unreachable states. They do not approximate the policy class
by a candidate bank.

## 1 Confidence class and discounted reset kernels

Let Q be a known stochastic nominal transition kernel, gamma in (0,1),
and d0 the common initial distribution. For every action coordinate i=(s,a)
and successor t, suppose the unknown stochastic kernel P belongs to the
public rectangular enclosure

\[
L_{it}\le P_{it}\le U_{it}.
\]

The argument needs only simultaneous enclosure, not independence of the
uncertainty coordinates. Other public constraints can be retained and the
rectangle used as an outer class. Define action-level reset entries

\[
K^Q_{it}=(1-\gamma)d_{0t}+\gamma Q_{it},\quad
K^-_{it}=(1-\gamma)d_{0t}+\gamma L_{it},\quad
K^+_{it}=(1-\gamma)d_{0t}+\gamma U_{it}.
\]

For every positive nominal reset entry, take its lower and upper ratios.
Choose

\[
a=\min\{1,\min_{i,t:K^Q_{it}>0}K^-_{it}/K^Q_{it}\},\qquad
b=\max\{1,\max_{i,t:K^Q_{it}>0}K^+_{it}/K^Q_{it}\}.
\]

Require a>0, b<infinity, and support preservation: whenever KQ_it=0,
Kplus_it must also be zero. This last condition can follow from a public
structural-zero assumption; a zero count alone does not justify it.

If a computed lower interval endpoint is zero on an edge with positive
nominal reset probability and no reset mass, then a can be zero. The
relative certificate is unavailable in that case. Replacing such an a
by an arbitrary positive numerical floor would not be justified.

For a stationary policy pi, define the state reset transition matrix

\[
R_P^\pi(s,t)=(1-\gamma)d_{0t}
+\gamma\sum_a\pi(a\mid s)P(s,a,t).
\]

The same initial reset term appears inside each action's mixture. The
ratio of a positive RP entry to its RQ counterpart is a weighted average
of the action-level ratios, with weights proportional to
pi(a|s)*KQ_(s,a),t. Consequently, simultaneously for every P in the class
and every stationary randomized pi,

\[
\boxed{aR_Q^\pi\le R_P^\pi\le bR_Q^\pi}
\]

entrywise. Zero entries are shared. This is a genuinely policy-uniform
statement, rather than a bound checked on selected policies.

## 2 Why the tree formula remains valid with unreachable states

The normalized discounted state occupancy dP_pi satisfies

\[
d_P^\pi=(1-\gamma)d_0+\gamma(P^\pi)^T d_P^\pi
=(R_P^\pi)^T d_P^\pi.
\]

This reset chain has a unique invariant distribution even if it is not
irreducible. Every state has a positive one-step reset probability to
each state in support(d0). Thus every closed communicating class must
contain support(d0); two disjoint closed classes cannot both exist.
At least one closed class exists in a finite chain. The unique closed
class may be a proper subset of states, and the other states can have
zero discounted occupancy under pi.

For a stochastic matrix R on S states, let tau_s(R) be the sum of the
weights of directed spanning trees rooted at s, with each nonroot having
one outgoing edge and paths following edges toward s. Each tree has
exactly S-1 edges. Its weight is the product of those entries of R.

For completeness, the tree weights satisfy stationarity by a
weight-preserving unicycle bijection. A tree rooted at j with an added
edge leaving j makes a directed graph whose unique cycle contains j.
Cut the edge immediately preceding j on that cycle; the same graph is
then a tree rooted at that preceding vertex with an added edge into j.
Summing weights proves

\[
\tau_j\sum_{k\ne j}R_{jk}
=\sum_{i\ne j}\tau_i R_{ij},
\]

and including the diagonal gives R^T*tau=tau. If the chain has one
closed class, a root has a positive tree weight exactly when it is in
that class: all states reach such a root, while a root outside it cannot
be reached from the closed class. In particular the sum of tree weights
is positive, and their normalization is the unique invariant law.

This is the k=1 case of the generalized Markov-chain tree theorem; the
reducible version is stated explicitly in
[Pitman and Tang, Theorem 3.1](https://www.columbia.edu/~wt2319/Tree.pdf).
The literature reviewer independently checked that this version allows
transient states. This note does not claim the tree theorem or relative
Markov-chain perturbation as a new principle.

Support preservation gives the same positive-weight trees in P and Q
for each fixed pi. Every positive tree weight changes by a factor in
[a^(S-1),b^(S-1)]. Therefore its root sum and the total sum each satisfy
the same inequalities. Normalizing yields, with

\[
\ell_\mu=(a/b)^{S-1},\qquad u_\mu=(b/a)^{S-1},
\]

the coordinatewise inequalities

\[
\boxed{\ell_\mu d_Q^\pi\le d_P^\pi\le u_\mu d_Q^\pi.}
\]

These are inequalities, not undefined ratios on zero coordinates. A
state transient under Q is also transient under P for this pi.
Multiplying by the identical pi(a|s) gives

\[
\boxed{\ell_\mu\mu_Q^\pi\le\mu_P^\pi\le u_\mu\mu_Q^\pi}
\]

on every action coordinate, including actions with pi(a|s)=0. The entire
derivation is uniform over P in the rectangular confidence class and
over all stationary randomized pi.

## 3 Changing q and raw-score normalization without inverse q floors

Let pi0 be the fixed known baseline policy and let q=qQ_pi0 have full
support. Put l=ell_mu and u=u_mu. The preceding theorem implies
l*q<=qP_pi0<=u*q. Hence every model in the confidence class automatically
has positive baseline occupancy. For any nonconstant fixed raw score W,

\[
\sigma_P^2=\min_c\sum_i q_{P,i}(W_i-c)^2
\in[l\sigma_Q^2,u\sigma_Q^2].
\]

Thus positive nominal variance certifies a positive variance in every
enclosed model. No unverified public visitation or variance floor is
inserted afterward.

Some useful additional enclosures follow directly. Let

\[
\delta=\max(u-1,1-l),\quad
\chi=\sqrt{(u-1)(1-l)},\quad
e_m=\max(\sqrt u-1,1-\sqrt l),\quad
e_s=\max(l^{-1/2}-1,1-u^{-1/2}).
\]

Writing r_i=qP_i/q_i, the q-weighted mean of r is one and r lies in
[l,u]. Since (r-l)(u-r)>=0,
E_q[(r-1)^2]<=(u-1)(1-l). Weighted Cauchy-Schwarz gives

\[
|\operatorname{mean}_P(W)-\operatorname{mean}_Q(W)|
\le\sigma_Q\chi.
\]

It also gives ||sqrt(qP)-sqrt(q)||<=e_m and the diagonal inverse
whitening change is bounded by e_s after expressing it relative to q.
These enclosures depend on relative calibration, not on min(q)^(-1).

## 4 Nominal all-policy weighted radii from ordinary MDP LPs

Let the complete nominal normalized occupancy polytope be
UQ={mu>=0:E_Q*mu=(1-gamma)d0}. For each action coordinate compute

\[
M_i=\max_{\mu\in\mathcal U_Q}\mu_i.
\]

These are ordinary nominal MDP support LPs. Define another support LP

\[
\boxed{J^2=\max_{\mu\in\mathcal U_Q}
\sum_i\frac{M_i}{q_i}\mu_i.}
\]

For every nominal policy occupancy, mu_i^2<=Mi*mu_i, and therefore

\[
\|D_q^{-1}\mu\|^2=\sum_i\mu_i^2/q_i\le J^2.
\]

Because q itself is feasible, J>=1. For displacement from the baseline,
normalization gives the useful exact identity

\[
\|D_q^{-1}(\mu-q)\|^2
=\|D_q^{-1}\mu\|^2-1\le J^2-1.
\]

For two arbitrary feasible occupancies their whitened inner product is
nonnegative. Thus

\[
\|D_q^{-1}(\nu-\mu)\|\le\sqrt2 J.
\]

Let Tq be the full ambient residual projection and Bq=Tq*Dq^-1. Since
Bq*q=0, Jensen supplies the independent residual radius

\[
F_J=\max_{\mu\in\mathcal U_Q}\sum_i\mu_i\|(B_q)_i\|.
\]

Both arguments are valid, so the following all-policy bounds can be used:

\[
\boxed{F=\min(F_J,\sqrt{J^2-1}),\qquad
H_{\rm residual}=\min(2F,\sqrt2J).}
\]

Rare coordinates do not automatically cause the old operator catastrophe.
If all policies can put only comparable rare mass on a coordinate, Mi/qi
remains moderate. The cost is still maximized over the full occupancy
polytope. No finite policy menu is substituted for the support LPs.

## 5 A conservative complete feature-transfer fallback

The exact residual-identity constants developed by the theory reviewer
can sharpen this argument. The following independent fallback proves
that the relative occupancy theorem already yields a complete
class-uniform transfer bound with no inverse-q floor.

Write zM=DqM^-1*(muM_nu-muM_pi), vM=DqM*wM and let H=sqrt(2)*J.
The relative occupancy bounds imply

\[
\|D_q^{-1}[(\mu_P^\nu-\mu_P^\pi)
 -(\mu_Q^\nu-\mu_Q^\pi)]\|\le2\delta J.
\]

Changing whitening therefore gives

\[
\|z_P-z_Q\|\le E_z=e_sH+2\delta J/\sqrt l.
\]

For baseline comparison use H0=sqrt(J^2-1) and the sharper
Ez0=e_s*H0+delta*(J+1)/sqrt(l).

Let fM=sqrt(qM)*(W-meanM). Decomposing its change around the nominal
centered score gives ||fP-fQ||/sigmaQ<=e_m+chi. The variance-ratio
bound above then yields

\[
\|v_P-v_Q\|\le L_v^{rel}
=\min\{2,(e_m+\chi)/\sqrt l+e_s\}.
\]

The proxy pair feature A_M=vM^T*zM changes by at most
Ez+Lvrel*H. For the residual feature note that each zM has zero inner
product with sqrt(qM), so its relevant residual projection is
(I-vM*vM^T)*zM. The unit-vector rank-one projector inequality shows
that its norm changes by at most the same Ez+Lvrel*H. A separate
sqrt(q) projector-rotation term is unnecessary.

Hence deltaA=deltaB=Ez+Lvrel*H is a valid common-regret feature bound;
the corresponding safety bound replaces Ez,H by Ez0,H0. Maximizing
r*deltaA+sqrt(1-r^2)*deltaB over [ell,h] and taking suprema over the
same full policy index sets proves uniform transfer of common regret
and safety. The baseline-specific version should be used when
tightening a small safety budget.

All quantities are computed from the nominal model, known baseline,
raw score, and a simultaneous transition confidence class. A bound
checked only against one known true model would not establish this
class-uniform conclusion.

## 6 Independently audited preferred residual identity

The theory reviewer derived a sharper rotation-free version in
[transfer_theory_agent.md](transfer_theory_agent.md). Its identities and
constants were independently checked here. They can replace the
conservative feature-transfer fallback in Section 5.

Use the symmetric occupancy ratio R=u_mu=1/ell_mu. Put

\[
a_R=\sqrt R,\quad k_R=\sqrt R-1,\quad
l_R=\sqrt R-R^{-1/2},\quad S=D_{q_P}^{-1}D_q.
\]

For a zero-mass nominal displacement, write
z=Dq^-1*Delta=A*v+p with p orthogonal to both sqrt(q) and v. Then
mP^T*S*p=m^T*p=0 and
vP^T*S*p=(v^T*p-meanP(w)*m^T*p)/(sigmaP/sigmaQ)=0.
Therefore TP*S*p=S*p exactly. Also
S^-1*v=(sigmaP/sigmaQ)*vP+meanP(w)*mP, which TP annihilates. Hence

\[
c_P=T_PS v=T_P(S-S^{-1})v,\quad \|c_P\|\le l_R,
\qquad
T_PD_{q_P}^{-1}\Delta=Sp+A c_P.
\]

No standard-deviation factor is missing: mean subtraction vanishes on
each zero-mass displacement, and its proxy feature is
A_P=w^T*DeltaP/(sigmaP/sigmaQ).

Use the full nominal LP radii J,F,H_residual from Section 4, and compute

\[
A_{span}=h_Q(w)+h_Q(-w),\qquad
A_{ref}=\max\{h_Q(w),h_Q(-w)\}.
\]

All these supports require upper numerical bounds if used in a numerical
certificate. With

\[
E_G=2(R-1)J,\qquad E_C=(R-1)(J+1),
\]

valid all-policy pair-feature transfer constants are

\[
\begin{array}{ll}
\delta A_G=a_R E_G+k_RA_{span},&
\delta B_G=a_R E_G+k_RH_{residual}+l_RA_{span},\\
\delta A_C=a_R E_C+k_RA_{ref},&
\delta B_C=a_R E_C+k_RF+l_RA_{ref}.
\end{array}
\]

Here B denotes the residual-norm feature, not the raw score. Maximizing
r*deltaA+sqrt(1-r^2)*deltaB over the public correlation interval gives
DeltaG and DeltaC. These bounds are uniform over the rectangular model
class and all stationary policies. They can be inserted directly into
the previous two-budget same-eta bracket. A policy-specific bound may
tighten a returned-policy upper bound, but a lower bound on the full
true-model optimum still needs uniform transfer over all decision
policies.

## Implementation qualifications

- LP maxima used as upper radii must be replaced by valid upper support
  bounds, not bare feasible-policy values. The previous dual-residual
  corrections apply. If rounding gives J^2 slightly below one, enforce
  J^2>=1 only after adding a justified numerical guard.
- Positive confidence lower edges and shared support are real
  requirements. A model class can be too wide for this relative method.
- A scalar global edge-ratio enclosure can still be conservative when
  one rare transition has large relative uncertainty. Absence of an
  inverse-q operator factor does not imply useful sample cost in every
  rare-state problem.
- This is exact-arithmetic analysis. Float64 verification, even with
  residual guards, is not formal directed rounding.
- Existing simulation, tree, and confidence-tightening principles are
  being specialized; no new generic perturbation principle or minimax
  optimality is claimed.
