# Learning with unknown transitions and a moving Pearson calibration

16 October 2026. Companion text for revising the common-realized-reward
formulation. The existing draft PDF has not been replaced by this insert.

## Model transfer with the full oracle comparator

Let a finite discounted MDP have unknown transition kernel P, fixed initial
distribution, fixed stationary baseline pi0 and a fixed nonconstant raw proxy
W. Each model M induces the baseline occupancy q_M and the q_M-centered,
unit-variance proxy w_M. Its ambiguity set contains rewards with q_M-mean
zero, q_M-variance one and Pearson correlation r in a common interval
[ell,h] subset (0,1). The model-dependent ambiguity promise is part of the
problem specification; the guarantee does not keep an unnormalized
ambiguity set fixed while changing q.

Define common-realized-reward regret and baseline loss by

\[
G_M(\pi)=\sup_{r,Z\in\mathcal Z_{M,r}}
\max_{\nu\in\Pi}(\mu_M^\nu-\mu_M^\pi)^TZ,
\qquad
V_M(\pi)=\max\{0,\sup_{r,Z}-(\mu_M^\pi-q_M)^TZ\}.
\]

The comparator Pi is the entire stationary randomized policy class.
Only the returned policy is restricted by V_M(pi)<=eta. Write
g_eta^*(M)=min_{V_M(pi)<=eta}G_M(pi).

**Uniform transfer.** Suppose the public model class has q_M,i>=beta>0
and raw proxy standard deviation at least sigma0>0. For kernels P,Q let
e=max_sa||P(.|s,a)-Q(.|s,a)||_1. There is an explicit finite constant
Lambda depending on beta, sigma0, the raw proxy range and [ell,h] such that

\[
\sup_\pi|G_P(\pi)-G_Q(\pi)|,
\quad\sup_\pi|V_P(\pi)-V_Q(\pi)|
\le \Lambda\min\{2,\gamma e/(1-\gamma)\}.
\]

The proof compares identical stationary policies across models, whose
occupancies need not coincide. It bounds the changing normalized pair
features w_M^T(mu_M^nu-mu_M^pi) and
||T_M D_M^{-1}(mu_M^nu-mu_M^pi)||, then takes suprema over the common
policy and correlation index sets. Thus it retains the unrestricted
comparator even when a maximizing comparator or effective residual rank
changes. Constants and proof are in
[the transfer note](general_transfer_agent.md).

**Same-tolerance learning.** Let dG,dC be class-uniform transfer errors,
with dC<eta. If a nominal policy is (eta-dC)-safe in Q and its regret is
within xi of that nominal safe optimum, then

\[
V_P(\widehat\pi)\le\eta,\qquad
G_P(\widehat\pi)-g_\eta^*(P)
\le\xi+2d_G+\frac{2d_C}{\eta+d_C}G_Q(\pi_0).
\]

The actual comparator remains the full eta-safe optimum in P. In the
proof, its nominal occupancy is mixed with q_Q before constructing a
stationary policy. The transfer theorem is then applied to that policy;
no linear occupancy mixture is presumed in the unknown true model.

A directly computed bracket is also possible. Let L_Q^+ be a valid lower
bound on the nominal optimum at eta+dC, and let U_Q^- bound the nominal
regret of a returned policy verified safe at eta-dC. Then

\[
\max\{0,L_Q^+-d_G\}\le g_\eta^*(P)
\le G_P(\widehat\pi)\le U_Q^-+d_G.
\]

The previous known-model cover certificates can provide these quantities
with two safety tolerances. This composition is proved; a general learned
MDP experiment executing those two solves is not reported here. General
continuity constants can be too loose to yield a useful certificate at a
practical observation budget.

## An executable one-row model class

In the existing three-state family, only the root transition probability
p in [.4,.6] is unknown. The absorbing states have known transitions,
gamma=.8, raw proxy (0,-1,1,1), ell=sqrt(3/8), and h=.9. All stationary
randomized policies are u in [-1,1], with plus-action probability (1+u)/2.
Let

\[
B(p)=\sqrt{.8p},\quad c(p)^2=\frac p{1-.8(1-p)^2},\quad
A(p)=\left[B(p)\{\sqrt{5/8}\sqrt{1-c(p)^2}
-\sqrt{3/8}c(p)\}\right]_+.
\]

The exact common regret is

\[
G_p(u)=\max\{B(p)(1-u),A(p)(1+u)\},
\]

and the safety loss is A(p)u for u>=0. Negative policies are dominated
by the baseline for this optimization. Importantly, the maximum positive
reward slope occurs at the **interior** correlation r=c(p). Checking only
ell,h would compute a different, underestimated regret.

For any B>A>=0, the same-eta optimum is F(B,0;eta)=0 and, for A>0,

\[
F(B,A;\eta)=\max\{2BA/(B+A),B(1-\eta/A)\}.
\]

Its optimizer is u_eta=min{(B-A)/(B+A),eta/A}, with u_eta=1 if A=0.
Derivative bounds show B increases and A decreases throughout the class.
For a confidence interval [pL,pU], put B_-=B(pL), B_+=B(pU),
A_-=A(pU), A_+=A(pL). Return u_eta(B_+,A_+), and compute

\[
L_I=F(B_-,A_-;\eta),\qquad U_I=F(B_+,A_+;\eta).
\]

On interval coverage, this policy is eta-safe in the actual model and
has regret above the actual same-eta optimum at most U_I-L_I. The smaller
coefficient pair is an optimistic relaxation, not a claim that one model
attains both coefficients. Interval width w gives the sufficient modulus

\[
U_I-L_I\le \sqrt2w+\sqrt{.48}\frac{.6w}{\eta+.6w}.
\]

This yields finite sample sufficiency for every fixed positive eta and
target accuracy. It is a conservative sufficient result, not a matching
minimax rate. The learner requires counts of root transitions and the
public family; it never receives exact q_p.

## Recorded validation

The frozen experiment comprises five p values, two safety tolerances and
eight seeds, with a maximum 524,288 root observations per run. Hoeffding
failure allocations cover all 80 runs and all seven allowed observation
times jointly at probability at least .95. A run stops at its first
computed gap <=.02. Bit-packed raw observations retain all 13,998,592
new simulated root transitions.

Of 80 runs, 67 certified both safety and the performance target. Thirteen
reached the budget limit without the performance certificate. There were
no realized safety violations or confidence noncoverage events in this
record. Among certified runs the largest actual excess was about .017746.
The largest excess among all outputs was .065101; the distinction matters
because an uncertified final-budget output is not a successful stop.
Eight of the 13 uncertified outputs in fact met the performance target,
while five did not. An empirical-model policy without confidence repair,
evaluated on the same recorded observation counts, violated safety in
7/80 runs. This is a diagnostic control, not a comparison with a competing
certified robust algorithm or evidence of universal superiority.

At eta=0 the boundary obstruction survives for this corrected objective:
at p=.5 the safe optimum has zero regret, whereas below .5 only u=0 is
exact-safe. Its boundary common regret is sqrt(.4), not the old
robust-value-regret constant. A finite-transcript continuity argument
precludes uniform exact safety and near-optimal finite output at that
boundary. This is an instance of an established statistical obstruction.

## Relation to prior work and claim placement

Uniform simulation transfer, confidence-model safety, constraint
tightening and inverse-margin sensitivity are established methods.
[Lobel and Parr](https://rlj.cs.umass.edu/2024/papers/RLJ_RLC_2024_106.pdf)
analyze simulation error; [Petrik et al.](https://www.cs.unh.edu/~mpetrik/pub/Petrik2016b.pdf)
study robust baseline regret with uncertain transitions; and
[Vaswani et al.](https://arxiv.org/html/2206.06270v2) analyze conservative
constraint tightening and sensitivity. The current extension explicitly
controls the changing raw-Pearson support function and preserves the
same-eta full comparator. It does not claim a new generic learning
principle.

[Liu, Sun and Zheng](https://arxiv.org/html/2604.12086v1), Appendix G,
give density-ratio and first-order policy-gradient guarantees for their
robust utility. Their Appendix I uses differences of robust values.
Those displayed guarantees should not be relabeled as a global
full-policy common-realized-reward regret theorem. Conversely, a change
of objective alone is not a novelty claim: common-reward minimax regret
and scenario certificates already appear in Regan and Boutilier.

This material supplies a learning appendix to the revised problem and
its scope comparison. It does not by itself settle whether the paper's
main structural conclusion is independently important enough for the
target venue. The existing five-workday assessment limit is unchanged.
