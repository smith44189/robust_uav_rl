# Safety price identity and the projected reward ambiguity

15 October 2026

This note resolves two scope questions in the current manuscript. Its safety-price identity is an elementary loss-cap identity, and its raw reward ambiguity pushes forward to a particular ellipsoid of policy-relevant rewards. Both observations sharpen the contribution statement without invalidating the existing theorems.

## 1 A generic identity behind the price formula

Let X be a nonempty decision set, L1,L2 real-valued losses, and

\[
S_c=\{x\in X:L_1(x)\le c\}\ne\varnothing.
\]

Suppose the following infima are finite:

\[
v_0=\inf_X\max\{L_1,L_2\},\quad
b_c=\inf_{S_c}L_2,\quad
v_c=\inf_{S_c}\max\{L_1,L_2\}.
\]

Then

\[
\boxed{v_c=\max\{v_0,b_c\}.}
\]

The right side is a lower bound. If v0<c, sufficiently accurate unrestricted near-minimizers have L1<c and are feasible, proving vc=v0. If v0>=c, choose points in Sc with L2 tending to bc. Their maximum loss tends to at most max(c,bc)<=max(v0,bc). This proves the reverse inequality without requiring attainment, convexity, compactness, or an MDP.

The draft's Theorem 3 follows by setting

\[
L_1=V_\ell-F_\ell,\quad L_2=V_h-F_h,\quad c=V_\ell.
\]

The model-specific ingredient is the reduction of its continuous correlation objective to the endpoint objective at global minimizers. The algebra of the price formula is not an independently new optimization principle. Its correctness and usefulness as an instance characterization are separate from its strength as a paper contribution.

Even the endpoint reduction is geometric rather than specifically Markovian. It applies to utilities cos(theta)a(x)+sin(theta)b(x) over a positive quarter-circle interval when the decision domain is closed under strict coordinate improvement inside the comparator domain. An interior comparison exceeding both endpoints would have to improve both coordinates, contradicting endpoint minimax optimality. Occupancy concavity is useful for computing the problem, but not required for that argument.

For positive tolerance, the endpoint objective has the same identity with c=V_ell+eta. Full-interval eta safety requires additional care: F_ell>=-eta alone need not suffice for negative proxy gain. In the draft's robust-value problem, the reference dominates negative-gain decisions, so one may restrict to x>=0 before using the low endpoint. This dominance argument does not automatically transfer to common-reward regret.

## 2 The exact projection of the raw ambiguity

Use the draft's full-support normalized occupancy q and D=diag(sqrt(q)). Write

\[
m=\sqrt q,\quad H=m^\perp,\quad
K=\ker(ED)\subset H,\quad J=H\cap K^\perp,
\]

\[
v=Dw,\quad a=\operatorname{Proj}_K v,\quad c=\|a\|,
d=\sqrt{1-c^2}.
\]

Every normalized true reward has a whitened representation

\[
t=DZ\in H,\quad\|t\|=1,\quad v^Tt=r.
\]

Only g=Proj_K t affects a feasible policy displacement. For 0<=c<1 and an interior correlation with nonempty raw ambiguity, the convex hull of its projected rewards is exactly

\[
\boxed{\mathcal E_r=
\left\{g\in K:\|g\|^2+\frac{(r-a^Tg)^2}{d^2}\le1\right\}.}
\]

Equivalently,

\[
\mathcal E_r=\{ra+\sqrt{1-r^2}(I_K-aa^T)^{1/2}u:\|u\|\le1\}.
\]

To verify this, decompose v=a+b and t=g+j with b,j in J and ||b||=d. The least squared norm of a completion j with b^Tj=r-a^Tg is (r-a^Tg)^2/d^2. If J has dimension at least two, an orthogonal completion can use any remaining norm, giving the entire ellipsoid as the exact image. If dim J=1, equality of the norm is required: the exact image is the ellipsoid boundary, with the displayed convex hull. The hull preserves every linear reward comparison, including safety and common-reward regret.

For a full-support discounted MDP with S states and n action coordinates, E has full row rank S. Hence dim K=n-S and dim J=S-1. At c=1 the hull is instead {g in K:a^Tg=r, ||g||<=1}; the exact image is this disk if J is nonzero, and its spherical boundary if J is zero. At r=+/-1 the image is the singleton +/-a. Interior raw correlations require dim H>=2. A zero-dimensional K gives only the zero projection.

For z=D^{-1}(mu-q) in K, the support of this ellipsoid gives

\[
\min_{g\in\mathcal E_r}z^Tg
=r a^Tz-\sqrt{1-r^2}\sqrt{\|z\|^2-(a^Tz)^2},
\]

recovering the established F_r. The attainability threshold rcrit=d is precisely the point where the ellipsoid stops containing the origin in its interior and then lies strictly on one side of a separating hyperplane. The wording concerns its hull: below threshold a policy-constant actual reward need not exist when dim J=1; conflicting nonconstant rewards can suffice.

## 3 Canonical angle is informative but does not specify the entire model

Assume 0<c<1, 0<r<1 and dim K>=2. Among nonzero attainable g, the possible cosines with the canonical proxy direction a/c are exactly

\[
\rho=\left\langle\frac a c,\frac g{\|g\|}\right\rangle
\in\begin{cases}
[-1,1],&r<d,\\
(0,1],&r=d,\\
[\sqrt{r^2-d^2}/c,1],&r>d.
\end{cases}
\]

For r>d, the last lower bound is the tangent angle from the origin to the ellipsoid: its parallel and transverse semiaxes are sqrt(1-r^2)d and sqrt(1-r^2). At r=d, a perpendicular nonzero g is impossible, but its direction is approached as g tends to zero. Below threshold the origin is interior and every ray intersects the ellipsoid. Boundary-only images have the same directions by ray intersection. In dimension one only signs +/-1 are available: both below threshold, and positive only at or above it. The cosine is undefined at c=0.

This does not equate the raw-moment model with fixed-norm canonical angular uncertainty. In E_r, projected norm and direction are coupled. Keeping only the angular cap and imposing a new norm changes robust values and regret.

## 4 What reward shaping does to the assumption

Add a centered policy-irrelevant component j in J to the proxy and renormalize:

\[
v'=\frac{v+j}{\|v+j\|},\qquad
a'=\frac a{\|v+j\|},\qquad c'=\frac c{\|v+j\|}.
\]

The proxy induces the same policy rankings. Reimposing the same numerical raw correlation after this replacement nevertheless produces a different ellipsoid. If c>0 and J is nonzero, that same proxy-ranking class permits every c' in (0,1]. Thus the threshold is not intrinsic to policy rankings.

A mere change of representation must transport the original reward uncertainty set. Giving the shaped proxy the same numerical correlation promise instead changes the information supplied to the problem. The defensible interpretation fixes an operational raw score, its reference distribution, and the raw moment promise; the theorem characterizes the resulting projected ellipsoid.

## 5 Relation to primary sources

Weighted reward canonicalization is established in [STARC, Proposition 10](https://proceedings.iclr.cc/paper_files/paper/2024/file/20bd42d82998bc61732c00452228e814-Paper-Conference.pdf). [Goodhart's Law in Reinforcement Learning, Proposition 4](https://proceedings.iclr.cc/paper_files/paper/2024/file/6ad68a54eaa8f9bf6ac698b02ec05048-Paper-Conference.pdf) formulates uncertainty using projected reward angles and a fixed projected norm. The calculation above specifies the exact pushforward of the different, raw-moment assumption; it does not introduce projection as a new method.

[Liu, Sun and Zheng, Appendix I](https://arxiv.org/html/2604.12086v1#A9) already propose the draft's regret between robust values. The generic loss-cap lemma identifies the elementary structure of its safety-price formula. It is our direct derivation, not a claim that a cited paper states the same identity.
