# Full comparator common reward regret with safety and optimization certificates

15 October 2026

For a known finite discounted MDP, finite reward directions suffice to compute a baseline-safe policy and a bound on its regret above the optimum at the same safety tolerance. The comparator remains the entire stationary policy class. The approximation uses ordinary MDP linear programs and has an explicit error for omitted reward directions. The guarantee below is an exact-arithmetic theorem; the accompanying implementation uses numerical primal/dual residual corrections.

## 1 Model and target

Use normalized occupancy

\[
\mathcal U=\{\mu\ge0:E\mu=b\},\quad b=(1-\gamma)d_0,
\quad E^T\mathbf1=(1-\gamma)\mathbf1,
\]

and a known full-support reference q in U. Let w have q-mean zero and variance one, and write

\[
D=\operatorname{diag}(\sqrt q),\quad m=\sqrt q,\quad v=Dw,
\quad T=I-mm^T-vv^T,\quad K=\ker(ED),\quad R=T(K).
\]

The reward ambiguity has q-mean zero, q-variance one, and proxy correlation r in [ell,h], with 0<ell<=h<1. For one common reward, define

\[
G(\mu)=\sup_{r,Z\in\mathcal Z_r}\max_{\nu\in\mathcal U}(\nu-\mu)^TZ,
\quad
C(\mu)=\sup_{r,Z\in\mathcal Z_r}-(\mu-q)^TZ.
\]

The safety set and optimum are

\[
S_\eta=\{\mu\in\mathcal U:C(\mu)\le\eta\},\qquad
g_\eta^*=\min_{\mu\in S_\eta}G(\mu).
\]

Only the decision policy is safety-restricted; the inner comparator is all of U. We will use V(mu)=max(0,C(mu)), equivalent for eta>=0. V is positively homogeneous about q, while G is convex in mu.

Let d=dim R>0. Relevant rewards can be chosen as

\[
Z_{\theta,u}=D^{-1}(\cos\theta\,v+\sin\theta\,u),
\quad u\in S(R),\quad
\theta\in[\theta_0,\theta_1]=[\arccos h,\arccos\ell].
\]

These are members of the original raw-moment ambiguity. The restriction to R preserves both extrema because every residual occupancy difference belongs to R. If d=0, a proxy-maximizing ordinary MDP policy has zero common regret and is safe, so no sphere is needed.

## 2 A finite set of attainable rewards and a global bound

Choose unit residual directions uj forming an angular alpha-cover of S(R), and a theta grid containing both endpoints with maximum gap Delta. Let

\[
Z_{ij}=D^{-1}(\cos\theta_i v+\sin\theta_i u_j),\quad
\kappa=\sec(\Delta/2),\quad\delta=1-\cos\alpha,
\quad s_{\max}=\sqrt{1-\ell^2}.
\]

For each reward solve the ordinary, full occupancy support LP

\[
H_{ij}=\max_{\nu\in\mathcal U}\nu^TZ_{ij}.
\]

Define sampled regret and sampled safety loss

\[
G_N(\mu)=\max_{ij}\{H_{ij}-\mu^TZ_{ij}\},\qquad
C_N(\mu)=\max_{ij}\{-(\mu-q)^TZ_{ij}\}.
\]

Then for any valid bounds Hmu>=sup_nu ||TD^{-1}(nu-mu)|| and Rmu>=||TD^{-1}(mu-q)||,

\[
\boxed{G_N(\mu)\le G(\mu)
\le\kappa G_N(\mu)+s_{\max}\delta H_\mu,}
\]

\[
\boxed{V(\mu)\le\kappa\max(0,C_N(\mu))
+s_{\max}\delta R_\mu.}
\]

Proof. For p=TD^{-1}(nu-mu), the nearest direction has uj^Tp>=cos(alpha)||p||. Replacing ||p|| by uj^Tp loses at most sin(theta)delta||p||. For a fixed direction and comparator, the remaining expression is A cos(theta)+B sin(theta), linear in the two trigonometric weights. Inside any adjacent grid interval its weight vector is a nonnegative combination of the endpoint weight vectors, whose coefficients sum to at most kappa. Both endpoint expressions are bounded by the global sampled regret. That regret is nonnegative because mu itself is an allowed comparator. This proves the first upper bound. For safety, the identical argument uses max(0,C_N), since C_N can be negative. The lower bounds hold because every sampled reward is genuinely admissible.

Multiplying a negative endpoint maximum by kappa would be invalid. The zero clipping in the safety bound and the full-comparator membership in the regret argument are essential.

## 3 A radius bound that uses the MDP flow

Put B=TD^{-1}, with columns Bi. Any normalized occupancy nu is a convex combination of the coordinate vectors ei. Hence Jensen's inequality gives

\[
\|B(\nu-\mu)\|
\le\sum_i\nu_i\|B_i-B\mu\|.
\]

Set ci(mu)=||Bi-Bmu||. A valid radius is therefore another ordinary MDP support:

\[
\boxed{H_\mu^{\rm flow}=\max_{\nu\in\mathcal U}\sum_i c_i(\mu)\nu_i.}
\]

This is at most max_i ci(mu), the simpler unconstrained-simplex bound. The linear objective c is only an upper-bound device; it is not claimed to be an admissible normalized reward. No deterministic policies are enumerated in this computation.

For a numerically chosen residual subspace with orthonormal basis U0, add an omission allowance. With an exact orthonormal basis K0 for K, put

\[
\tau=\|(I-U_0U_0^T)TK_0\|_{op}.
\]

If U0 lies in the original residual reward space, the regret upper bound can be enlarged by smax*tau*Bmu, where Bmu bounds sup_nu||D^{-1}(nu-mu)||. The same Jensen/MDP-support construction computes Bmu using columns of D^{-1}. This avoids silently treating a discarded small singular value as exactly zero. Numerical basis and norm computations still require arithmetic guards; this is not a directed-rounding proof.

## 4 One LP and occupancy repair at positive tolerance

For eta>0 solve the sampled relaxation

\[
v_N=\min_{\mu\in\mathcal U:C_N(\mu)\le\eta}G_N(\mu).
\]

It is an LP: the occupancy variables range over all of U, objective inequalities are t>=Hij-mu^TZij, and safety inequalities are -(mu-q)^TZij<=eta. Every true eta-safe policy is feasible in this relaxation, so vN<=g_eta^*.

For its optimizer muN, evaluate the exact full-interval safety loss. Write x=w^T(muN-q), y=||TD^{-1}(muN-q)|| and

\[
\phi(A,B)=\max_{r\in[\ell,h]}\{Ar+B\sqrt{1-r^2}\}.
\]

Then C(muN)=phi(-x,y). If B>0,A>0 its worst correlation is clip(A/sqrt(A^2+B^2),ell,h); if A<=0 it is ell; B=0 is linear. In particular, negative proxy gain can make the worst safety loss occur strictly inside the interval.

Let

\[
\lambda=\begin{cases}
1,&V(\mu_N)\le\eta,\\
\eta/V(\mu_N),&V(\mu_N)>\eta,
\end{cases}
\qquad\widehat\mu=q+\lambda(\mu_N-q).
\]

Homogeneity gives V(muhat)<=eta. Since occupancy flow is linear, muhat belongs to U. Recover the deployed policy by normalizing action occupancies within each state. Mixing action probabilities is not assumed to mix occupancies linearly.

The exact-arithmetic certificate is

\[
\boxed{g_\eta^*\in[v_N,U_N],\qquad
G(\widehat\mu)-g_\eta^*\le U_N-v_N,}
\]

where

\[
U_N=\kappa G_N(\widehat\mu)+s_{\max}\delta H_{\widehat\mu}^{\rm flow}.
\]

A subspace-omission allowance, support-LP errors, and arithmetic guards must be added when applicable. A valid computed dual lower L can replace vN in the interval. The certificate uses the actual returned policy and does not substitute a dual lower bound for an attained sampled objective in error identities.

## 5 Finite approximation at the same eta

Take uniform bounds R0>=sup_mu||TD^{-1}(mu-q)||, H0>=sup_mu,nu||TD^{-1}(nu-mu)||, and M0>=G_N(q). Let

\[
s_0=s_{\max}\delta R_0,\quad g_0=s_{\max}\delta H_0,\quad
\bar a=\frac{(\kappa-1)\eta+s_0}{\kappa\eta+s_0}.
\]

The sampled optimizer obeys V(muN)<=kappa*eta+s0, so the fraction mixed toward q is a=1-lambda<=abar. Convexity of GN yields

\[
U_N-v_N
\le(\kappa-1)v_N+\kappa a(G_N(q)-v_N)+g_0
\le\max\{\kappa-1,\kappa\bar a\}M_0+g_0.
\]

As both angular resolutions tend to zero, this bound tends to zero for every fixed eta>0. Thus every epsilon>0 is reached by a sufficiently fine finite cover and exact LP solves. Errors are quadratic in the angular resolutions. Numerical sampled optimization error adds separately.

Valid coarse choices are M0=R0=sqrt(1/qmin-1) and H0=sqrt(2/qmin). These constants prove finiteness; the flow-sensitive radius is used for a useful instance certificate. An arbitrary smaller bound on GN(q) need not bound the residual radius R0.

A constructive d-dimensional residual cover normalizes every integer vector k with max_i|ki|=N. Its size is

\[
(2N+1)^d-(2N-1)^d,
\]

and for 4N^2>d-1 it guarantees

\[
\cos\alpha\ge\sqrt{1-\frac{d-1}{4N^2}}.
\]

To prove it, scale a unit vector u to z=Nu/||u||infinity. One coordinate is exactly +/-N; round the others to their nearest integers. The error is at most sqrt(d-1)/2, while ||z||>=N. The angle is acute, with sine at most sqrt(d-1)/(2N). Rank one uses the two signs exactly. The number of directions remains exponential in effective residual dimension. This does not evade the previous exact-evaluation hardness result or establish scalable general RL computation.

## 6 Exact safety and the eta zero boundary

The radial method's convergence statement requires eta>0: at eta=0 any unsafe proposal can collapse to q. Exact full-interval safety has the alternative finite SOC formulation

\[
\exists\lambda,\rho\ge0:\quad
\|(-x-\lambda+\rho,\ TD^{-1}(\mu-q))\|_2
\le\eta-h\lambda+\ell\rho.
\]

This is the disk/strip support dual for phi(-x,y). It handles negative x and interior worst correlations. A singleton interval uses sqrt(1-r^2)||p||<=eta+r*x directly.

Combining this exact safety constraint with the finite regret scenarios gives a finite SOCP over the exact same-eta safe class, including eta=0. An exact SOCP optimizer has regret at most kappa*g_eta^*+smax*delta*Hmu; the same upper/lower certificate applies. This conic variant is derived here but was not run by the LP implementation. No eta-zero convergence is claimed for the implemented radial method.

## 7 LP dual corrections

For a support reward Z, a feasible policy gives a lower bound. A candidate potential V gives the upper bound

\[
H(Z)\le b^TV+\max_i[Z_i-(E^TV)_i]_+.
\]

For the sampled master using lower supports Hlo, the dual has multipliers a>=0 for regret cuts, tau>=0 for safety cuts, and y free:

\[
\mathbf1^Ta\le1,\quad
E^Ty\ge Z^T(a+\tau),\quad
L=a^TH_{lo}-\tau^T(\eta-Zq)-b^Ty.
\]

The inequality sum a<=1 uses t>=0. After clipping negative multipliers and scaling all duals to satisfy it, add max_i[Z^T(a+tau)-E^Ty]_+/(1-gamma) to every component of y. This repairs dual feasibility and subtracts exactly the residual from L. The implementation also uses a policy Bellman residual for support lower bounds and applies explicit floating guards. These corrections substantiate the numerical bracket; without outward arithmetic rounding they are not formal machine certificates.

## 8 Relation to existing methods

[Regan and Boutilier, UAI 2009](https://www.cs.toronto.edu/~cebly/Papers/Regan_Boutilier_uai09.pdf) already formulate common-reward minimax regret and scenario cuts. Their [AAAI 2010 Theorem 2](https://www.cs.toronto.edu/~cebly/Papers/Regan_Boutilier_aaai10.pdf) bounds error from incomplete nondominated-policy sets, and [IJCAI 2011 Theorem 1](https://www.cs.toronto.edu/~cebly/Papers/ReganBoutilier_onlineMDP_ijcai11.pdf) gives an anytime missing-value-error certificate for polyhedral reward regions. [Chassein and Goerigk, Section 3.2 and Theorem 11](https://eprints.lancs.ac.uk/id/eprint/82586/1/source.pdf) compare linear scenario cuts and comparator-fixed SOC support cuts for ellipsoids.

Finite discretization with a proved missing-direction bound is therefore established machinery. The result above realizes it with attainable raw-Pearson rewards, full occupancy supports, the correct correlation-interior safety oracle, and a same-eta feasibility repair. This is an explicit specialized guarantee, not a claim of a new generic approximation principle or a faster method than the cited algorithms.
