# A useful model-transfer certificate under relative transition uncertainty

16 October 2026. Supplement to the common-realized-reward formulation.

The preceding absolute transition perturbation bound can be dominated by
inverse powers of the minimum reference occupancy. A rare coordinate need
not cause such a loss when every feasible policy also visits it rarely.
This section uses the nominal MDP flow constraints to retain that information.
It assumes a public relative transition enclosure; it does not establish
that a small enclosure is cheap to obtain from data.

## Relative occupancy and an exact residual identity

Let Q be a nominal discounted MDP with full-support reference occupancy q,
fixed raw proxy W and positive reference proxy variance. The actual kernel
P belongs to a supplied stochastic enclosure

\[
(1-\rho)Q_{sat}\le P_{sat}\le(1+\rho)Q_{sat},\qquad 0\le\rho<1.
\]

Every action transition row may vary. Structural support is shared. The
correlation interval, initial distribution, discount and reference policy
are fixed; q_P and the normalized proxy change with P.

For each stationary policy, normalized discounted state occupancy is the
stationary law of its reset kernel
gamma*P_pi+(1-gamma)*1*d0^T. This kernel has one recurrent class even if
some policy states are transient. The Markov-chain tree formula gives,
uniformly over all stationary policies and all enclosed models,

\[
R^{-1}\mu_Q^\pi\le\mu_P^\pi\le R\mu_Q^\pi,
\qquad R=\left(\frac{1+\rho}{1-\rho}\right)^{S-1}.
\]

More precise coordinate reset bounds can replace R. The inequalities cover
zero policy occupancies without forming undefined ratios. This is a
standard consequence of the tree theorem, including its finite reducible
case; see [Anantharam and Tsoucas, pp. 190–191](https://people.eecs.berkeley.edu/~ananth/1987-1989/MC_TreeTheorem.pdf).

Set D=diag(sqrt(q)), v=Dw and T=I-sqrt(q)sqrt(q)^T-vv^T. For any
zero-mass displacement Delta write D^-1 Delta=A v+p, with p=T D^-1 Delta.
Let S_P=D_P^-1 D. The changing raw-Pearson calibration has the exact identity

\[
T_P S_Pp=S_Pp,\quad
T_PD_P^{-1}\Delta=S_Pp+A c_P,\quad
c_P=T_P(S_P-S_P^{-1})v.
\]

In particular, ||c_P||<=sqrt(R)-1/sqrt(R). A nominal residual direction
remains orthogonal to the actual mean and proxy directions after this
diagonal coordinate change. Only the nominal proxy component needs a
separate residual leakage term. Positive proxy variance follows across
the class from sigma_P^2/sigma_Q^2 in [1/R,R].

## Full occupancy LP radii

Let h_Q(f)=max_{mu in U_Q}f^Tmu be an ordinary full-MDP occupancy support.
Compute coordinate upper supports M_i>=h_Q(e_i), then

\[
J^2\ge h_Q((M_i/q_i)_i),\qquad
\sup_{\mu\in U_Q}\|D^{-1}\mu\|\le J.
\]

The last inequality follows from mu_i^2<=M_i mu_i. Valid residual caps are

\[
F=\min\{h_Q((\|TD^{-1}e_i\|)_i),\sqrt{J^2-1}\},\quad
H=\min\{2F,\sqrt2J\}.
\]

Use upper numerical support bounds in each expression. Also put
A_span=h_Q(w)+h_Q(-w) and A_ref=max{h_Q(w),h_Q(-w)}. These supports
retain all policy occupancies and do not enumerate policy vertices in the
algorithm.

Let a=sqrt(R), k=sqrt(R)-1 and l=sqrt(R)-1/sqrt(R). The uniform pair
feature errors are

\[
E_G=2(R-1)J,\quad
\delta A_G=aE_G+kA_{span},\quad
\delta b_G=aE_G+kH+lA_{span}.
\]

For baseline safety use

\[
E_C=(R-1)(J+1),\quad
\delta A_C=aE_C+kA_{ref},\quad
\delta b_C=aE_C+kF+lA_{ref}.
\]

Maximizing r*deltaA+sqrt(1-r^2)*deltab over the entire correlation
interval gives dG and dC. These bound |G_P(pi)-G_Q(pi)| and
|V_P(pi)-V_Q(pi)| uniformly over every actual model and stationary policy.
The common-reward oracle comparator is unrestricted. Explicit inverse
q_min operator factors are absent, although the actual nominal occupancy
radii can still be large when some policies concentrate on a region rarely
visited by the reference.

## Two optimizations at the original safety tolerance

For dC<eta, solve the nominal reward-cover relaxation at eta+dC to obtain
a valid lower bound L_loose. Solve at eta-dC, repair in nominal occupancy
space and reconstruct a stationary policy, to obtain nominal safety and
regret upper bound U_tight. For every enclosed actual model,

\[
V_P(\widehat\pi)\le\eta,\qquad
\max(0,L_{loose}-d_G)\le g_\eta^*(P)
\le G_P(\widehat\pi)\le U_{tight}+d_G.
\]

The bracket width bounds actual excess relative to the full actual-model
eta-safe optimum. The implementation performs both optimizations and
evaluates the reconstructed policy. It does not assume that a nominal
occupancy mixture is preserved by actual-model deployment.

## Numerical scope and statistical cost

The frozen validation uses the existing four 3-state, 2-action MDPs and
three relative radii. It considers continuous enclosures in which all six
action transition rows can vary. These enclosures are supplied publicly;
there are no new environment observations. Finite perturbed-model stress
checks verify the implementation, while class-wide validity follows from
the inequalities above. Recorded results and independent audits are linked
in the accompanying Korean report.

A separate conservative sufficient count illustrates why improved
certification is not automatically cheaper learning. With a public true
positive transition floor p0, N IID samples per row, Jc transition
coordinates and eps=rho/(1+rho), multiplicative Chernoff and a union bound
give sufficient

\[
N\ge\frac{3\log(2J_c/\delta)}{p_0\epsilon^2}.
\]

On this event the empirical center satisfies the desired relative
enclosure around the true kernel. Coordinates within a row need not be
independent; the union bound suffices. Structural zeros must be known
separately. This is a sufficient sampling design, not a necessary lower
bound or a record of generated observations. For the rare-visits fixture
and rho=10^-4 the illustrative total sufficient count is about
1.18*10^13 transitions. The empirical center need not equal the supplied
nominal fixture used by the numerical certificates.

Occupancy-weighted simulation, relative stationary perturbation, the tree
formula and conservative same-feasible-set optimization are established
tools. The specialized result here is their explicit combination with the
moving raw-Pearson residual identity and computable full-policy radii.
This is not a new generic perturbation principle or a minimax sampling
claim. It supports a conditional model-uncertainty appendix; the main
contribution assessment and its existing five-workday limit remain intact.
