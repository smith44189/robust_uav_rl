# Unknown-transition family: common-realized-reward analysis

16 October 2026. Independent derivation for the new learning stage. This note
does not modify or reuse the old robust-value objective. It does reuse the
actual MDP family specified in
[boundary_learnability_theory.md](../research_reset_2026-10-13/boundary_learnability_theory.md).

## Model, actual deployment, and reward slopes

The four action coordinates are root, state-1 minus, state-1 plus, and
state-2. The root moves to state 1 with unknown probability p in [2/5,3/5]
and to state 2 otherwise. The latter states are absorbing; gamma=4/5.
The baseline uses the two state-1 actions equally. The learner knows the
family, the baseline policy and raw score W=(0,-1,1,1), but is not given q.

For policy u in [-1,1], the plus-action probability is (1+u)/2. Its actual
occupancy, not an estimated-model surrogate, is

\[
q_p=(1/5,2p/5,2p/5,4(1-p)/5),
\qquad
\mu_p(u)=q_p+(2pu/5)(0,-1,1,0).
\]

Write

\[
D(p)=1-\tfrac45(1-p)^2,\quad
L(p)=\sqrt{\tfrac45p},\quad
c(p)=\sqrt{p/D(p)},\quad d(p)=\sqrt{1-c(p)^2}.
\]

Here c is the normalized proxy's alignment with the controllable occupancy
direction. The raw-score mean is (4/5)(1-p), and its variance is (4/5)D(p).
Thus all normalization and baseline-occupancy changes are included.

Fix ell=sqrt(3/8), h=9/10, and s=sqrt(1-ell^2)=sqrt(5/8). For a realized
normalized true reward Z, policy value relative to the baseline has form
uY. At correlation r, the attainable scalar slopes Y fill the interval

\[
L\,[rc-\sqrt{1-r^2}d,\;rc+\sqrt{1-r^2}d].
\]

This interval is attained: after fixing correlation, the residual reward
direction can have any inner product in [-1,1] with the relevant residual
occupancy direction. The centered reward space has dimension three and its
proxy-orthogonal subspace has dimension two.

The lower endpoint is increasing in r. Meanwhile c(p) lies between
sqrt(50/89) and sqrt(75/109), hence strictly inside [ell,h]. Consequently
the smallest and largest slopes over the entire correlation interval are

\[
\boxed{m(p)=L(p)[\ell c(p)-s d(p)],\qquad B(p)=L(p).}
\]

The largest slope occurs at the interior correlation r=c(p), not generally
at an endpoint. Define A(p)=max(0,-m(p)). In particular m has the sign of
p-1/2, because

\[
c(p)^2-\tfrac58
=\frac{4p^2-1}{8D(p)},
\qquad
\ell c-sd=\frac{c^2-s^2}{\ell c+sd}.
\]

## Common regret and full-interval safety

The comparator is every stationary policy v in [-1,1], evaluated using the
same realized true reward as the returned policy. Therefore

\[
\begin{aligned}
G_p(u)&=\sup_Z\max_{v\in[-1,1]}Y_Z(v-u)\\
&=\boxed{\max\{B(p)(1-u),\;A(p)(1+u)\}}.
\end{aligned}
\]

For negative slopes the comparator is v=-1, and the factor is 1+u. This
term cannot be replaced by the old regret between separately minimized
robust values.

The raw worst safety loss and its nonnegative version are

\[
C_p(u)=\max\{-m(p)u,-B(p)u\},\qquad
\boxed{V_p(u)=\max\{0,-m(p)u,-B(p)u\}}.
\]

For u>=0, this is A(p)u. For u<0, it is B(p)(-u). These expressions already
maximize over every correlation, including the interior maximum for
negative u. For eta>=0 the whole safe set is the interval

\[
\left[-\min\{1,\eta/B(p)\},\;
\begin{cases}\min\{1,\eta/A(p)\},&A(p)>0,\\1,&A(p)=0.\end{cases}\right].
\]

Negative policies are dominated by u=0 for the optimization target:
G_p(u)>=B(p)(1-u)>B(p)=G_p(0), and the baseline is safe. Here A(p)<B(p)
throughout the class. Thus restricting the search to [0,1] loses no
same-eta optimum.

For generic B>A>=0 define the optimum function

\[
F(B,A;\eta)=
\begin{cases}
0,&A=0,\\
\max\{2BA/(B+A),\;B(1-\eta/A)\},&A>0.
\end{cases}
\]

The optimizer is

\[
u_\eta(B,A)=
\begin{cases}
1,&A=0,\\
\min\{(B-A)/(B+A),\;\eta/A\},&A>0.
\end{cases}
\]

These are obtained by intersecting the two affine regret branches and
then imposing the safety cap. The exact family answer is

\[
\boxed{g_\eta^*(p)=F(B(p),A(p);\eta),\qquad
u_\eta^*(p)=u_\eta(B(p),A(p)).}
\]

## Endpoint monotonicity and uniform Lipschitz constants

The endpoint confidence-interval construction below requires A to be
nonincreasing, which is not assumed from a plot. Put j=c^2. Direct
differentiation gives

\[
j'(p)=\frac{5(1+4p^2)}{(1+8p-4p^2)^2},\qquad
j''(p)=\frac{40(2p-1)(2p^2+p+2)}{(1+8p-4p^2)^3}.
\]

It follows that

\[
\tfrac58\le j'\le
\max\{5125/7921,7625/11881\}<\tfrac23.
\]

Let a=ell*c-s*d. Since c'=j'/(2c)>0 and d'=-cc'/d,

\[
m'=L'a+Lc'[\ell+s c/d].
\]

The following elementary rational enclosures hold on the entire class:
0.749<c<0.830, 0.558<d<0.662, |a|<0.067, 0.565<L<0.693,
0<L'<0.708, 0.612<ell<0.613, and 0.790<s<0.791. For the a enclosure,
a is increasing, so only its two exact algebraic endpoints need checking.
Substitution gives the explicit lower and upper enclosures

\[
\begin{aligned}
m'&>0.565\frac{5/8}{2(0.830)}
[0.612+0.790(0.749)/(0.662)]-0.708(0.067)
>0.2728,\\
m'&<0.708(0.067)+\frac{0.693}{3(0.749)}
[0.613+0.791(0.830)/(0.558)]<0.5994.
\end{aligned}
\]

All displayed finite decimals are rational numbers, so these estimates
can be checked by rational arithmetic after the elementary square-root
enclosures. In particular m'>0 and |m'|<3/5. Thus A=max(0,-m) is
nonincreasing and 3/5-Lipschitz, while B=L is increasing and
1/sqrt(2)-Lipschitz. For the same actual policy u in [-1,1],

\[
\boxed{|G_p(u)-G_{p'}(u)|\le\sqrt2\,|p-p'|,\qquad
|V_p(u)-V_{p'}(u)|\le\tfrac1{\sqrt2}|p-p'|.}
\]

These constants incorporate changing q and changing raw-score
normalization; no reward-distribution oracle or fixed-q approximation is
used.

## Exact confidence-interval optimization and certificate

Query only the unknown root transition. Each observation is Bernoulli(p).
For any confidence interval I=[pL,pU] subset [2/5,3/5] containing the true
p, define

\[
B_- = B(pL),\ B_+=B(pU),\quad
A_-=A(pU),\ A_+=A(pL).
\]

For every fixed u in [0,1], endpoint monotonicity gives the exact upper
envelope

\[
\sup_{p\in I}G_p(u)=\max\{B_+(1-u),A_+(1+u)\},\qquad
\sup_{p\in I}V_p(u)=A_+u.
\]

The two regret branches can reach their maxima at different interval
endpoints; that is harmless because supremum and a finite maximum commute.
The robust confidence-interval optimizer and returned upper bound are

\[
u_I=u_\eta(B_+,A_+),\qquad
U_I=F(B_+,A_+;\eta).
\]

An optimistic lower bound uses the smaller coefficients and the relaxed
safety constraint A_-u<=eta:

\[
L_I=F(B_-,A_-;\eta).
\]

Every true eta-safe policy has its nonnegative optimum in this relaxed
class, and its true regret is at least the optimistic objective. Hence

\[
\boxed{V_p(u_I)\le\eta,\qquad
L_I\le g_\eta^*(p)\le G_p(u_I)\le U_I,\qquad
G_p(u_I)-g_\eta^*(p)\le U_I-L_I.}
\]

This is a full-interval certificate with the entire same-eta safe policy
class in the outer optimization and all policies in the inner realized-
reward comparator. It does not compare against a restricted candidate bank.
It does not know the true p: q_p and normalized rewards appear in the
analysis, whereas the algorithm needs only interval endpoints and known
family formulas. Actual deployment uses plus probability (1+u_I)/2;
the true occupancy is the displayed mu_p(u_I).

For a fixed sample count n, Hoeffding's radius is
sqrt(log(2/delta)/(2n)). For adaptive stopping one can instead use

\[
r_n=\sqrt{\log(\pi^2 n^2/(3\delta))/(2n)},\qquad
I_n=[\widehat p_n-r_n,\widehat p_n+r_n]\cap[2/5,3/5].
\]

The union bound gives simultaneous coverage probability at least 1-delta.
Intersecting all previous intervals maintains coverage and nests the
intervals. An empty intersection is a confidence-failure event; an
implementation must not silently treat it as a valid model class.
At each nonempty interval, stop if U_I-L_I<=epsilon and return u_I.
On the simultaneous-coverage event, the returned policy has both claimed
properties. No additional factor of two is lost by using a data-dependent
stopping time.

## Finite stopping for eta>0

For every fixed eta>0, F is continuous at A=0 as well as at the active-cap
boundary. Therefore U_I-L_I tends uniformly to zero as interval width
tends to zero. A useful explicit modulus is available. If w=pU-pL and
Bmax=sqrt(12/25), the coefficient differences obey
DeltaB<=w/sqrt(2) and DeltaA<=3w/5. An optimistic optimizer can be mixed
toward u=0 until A_+u<=eta. The needed mixture fraction is at most
DeltaA/(eta+DeltaA), while the objective changes by at most Bmax times
that fraction. Comparing the regret branches first gives

\[
\boxed{U_I-L_I\le
\sqrt2\,w+B_{\max}\frac{(3/5)w}{\eta+(3/5)w}
\le\left(\sqrt2+\frac{3\sqrt{12/25}}{5\eta}\right)w.}
\]

This proves finite sample sufficiency for every fixed eta,epsilon>0.
Writing Keta=sqrt(2)+(3/5)sqrt(12/25)/eta, a fixed n satisfying
n>=2*Keta^2*log(2/delta)/epsilon^2 makes the interval width at most
epsilon/Keta. An anytime implementation has the corresponding additional
logarithmic n dependence. These are sufficient family-specific bounds,
not minimax optimality claims. The direct endpoint certificate can be much
sharper than this uniform modulus.

## Exact-safety impossibility survives the objective correction

At p0=1/2, m=0, B=sqrt(2/5), and

\[
S_0(p_0)=[0,1],\qquad G_{p_0}(u)=B(1-u),\qquad g_0^*(p_0)=0.
\]

At every p<p0 the only exact-safe policy is u=0, whose common regret is
B(p). Thus the jump and the statistical obstruction remain, but the
boundary baseline regret is sqrt(2/5), approximately 0.6324555, not the
old robust-value constant.

For any epsilon<B(p0), success at p0 requires a nonzero positive output.
Let an arbitrary randomized adaptive generative learner stop at tau and
output U. Uniform exact safety below p0 implies
Pr_p(tau<=n,U!=0)<=delta_s. Couple all its internal randomness and root
Bernoulli observations under p and p0; the probability their first n
query transcripts differ is at most n|p-p0|. Queries to known absorbing
rows reveal no additional parameter information. Hence

\[
\Pr_{p_0}(\tau\le n,U\ne0)
\le\delta_s+n|p-p_0|.
\]

Let p increase to p0, then n increase to infinity. The probability of a
finite nonzero output at p0 is at most delta_s. Approximate common-regret
optimality at p0 requires that probability at least 1-delta_p. These
requirements contradict delta_s+delta_p<1. This proves the corrected
common-reward impossibility directly, without importing the old
robust-value performance event.

Positive eta removes this discontinuity and the endpoint interval
certificate above supplies a concrete positive result. The conclusion is
limited to this known one-parameter transition family, root generative
samples and a final-policy safety guarantee. It is not an unknown-model
certificate for arbitrary MDPs, a neural-RL experiment, or a new statistical
impossibility principle.
