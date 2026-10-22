# A normal-calibration hard pair in the SAME 2S2A family

2026-10-14. New proof supplement; all previous artifacts and experiment protocols remain unchanged. The lower-bound mechanism is the familiar sensitivity of an active safety constraint, not a claimed new information-theoretic exponent.

## Theorem and scope

Use the existing two-state, two-action family E=E_BASE S_phi R_theta, with theta known to be zero, gamma=4/5, initial state uniform, reference actions uniform, known q=(1/4,1/4,1/4,1/4), known standardized raw proxy 2V, and public correlation interval ell=1/sqrt(2), h=.9. Let the unknown phi lie in the public interval [0,.01]. Knowing q does not reveal phi.

The learner may adaptively query any of the four Bernoulli transition rows and returns an arbitrary stationary stochastic policy, with randomized output allowed. Suppose it stops almost surely and, uniformly in this family, jointly satisfies public full-interval eta-safety and regret at most epsilon above the **same-model full-policy, full-correlation-interval eta-safe optimum**, with probability at least 1-delta.

For

\[
 0<\eta\le1/300,\quad 0<\varepsilon\le1/50=.02,
 \quad0<\delta<1/2,
\]

define cap values and two models

\[
 A_1=2/5,
 \qquad A_2=2/5+10\varepsilon\le3/5,
 \qquad\phi_i=\arcsin(\eta/A_i).
\]

Then at **each** of the two models the expected total transition count obeys

\[
 \boxed{\mathbb E_{\phi_i}N\ge
 \frac{\operatorname{kl}(1-\delta,\delta)}{50000\eta^2\varepsilon^2}.}
\]

For delta<=1/4 this is an Omega(eta^{-2} epsilon^{-2} log(1/delta)) bound. It is a worst-case local hard-pair statement: the models depend on eta and epsilon. It does not assert this rate at every fixed phi, or for history-dependent deployment policies or hidden deployment-time mixtures of stationary policies.

The state/action dimension, proxy, q, correlation interval and reward-ambiguity definition are identical to those in the orientation result. Only the uncertain transition direction changes. This closes that **mechanistic comparison within one family**; it does not make the exponent itself novel.

## 1. The valid family and its geometry

Let the orthonormal vectors be

\[
 g=(1,1,-1,-1)/2,\quad b=(1,-1,1,-1)/2,
 \quad k=(1,-1,-1,1)/2,
\]
\[
 n=(-17g+4b)/\sqrt{305},\quad
 m=(4g+17b)/\sqrt{305},\quad V=(n+m)/\sqrt2.
\]

Set C to the state-indicator matrix, P0(next state 1)=(.2,.4,.6,.8), and E0=C-gamma P0^T. The normal rotation is

\[
 S_\phi=I+(\cos\phi-1)(nn^T+mm^T)
 +\sin\phi(nm^T-mn^T).
\]

Here theta=0, so E_phi=E0 S_phi and P_phi^T=(C-E_phi)/gamma. The composition for the larger family remains S_phi R_theta; it is not reversed.

The rotation fixes the all-ones direction. Thus transition columns sum to one and E_phi q=(1-gamma)rho. Each E0 row has squared norm 66/125<gamma^2, so every successor probability is 1-Lipschitz in phi. For phi in [0,.01], all successor probabilities lie in [.19,.81], hence in [.1,.9]. This is a valid fully observed controlled MDP; both actions remain present. Uniform reference actions have the same q in every model, and the fixed raw proxy has q-mean zero and variance one.

Define u_phi=S_phi^T m=cos(phi)m-sin(phi)n. The whitened feasible occupancy space is spanned by u_phi and k. Every policy's **actual** occupancy therefore has

\[
 z_\phi=2(\mu_\phi-q)=\alpha_\phi u_\phi+e_\phi k,
\]

with

\[
 c_\phi=(\cos\phi-\sin\phi)/\sqrt2,
 \qquad s_\phi=(\cos\phi+\sin\phi)/\sqrt2.
\]

For r in [ell,h],

\[
 F_{r,\phi}(\pi)=r c_\phi\alpha_\phi
 -\sqrt{1-r^2}\sqrt{s_\phi^2\alpha_\phi^2+e_\phi^2}.
\]

At the public lower endpoint, the coefficient on a positive axis is exactly

\[
 a_\ell(\phi)=\ell c_\phi-\sqrt{1-\ell^2}s_\phi=-\sin\phi.
\]

For **every** feasible alpha, including negative alpha,

\[
 \boxed{F_{\ell,\phi}(\pi)\le-\sin\phi\,\alpha_\phi.}
\]

This follows from sqrt(s^2 alpha^2+e^2)>=s alpha. Thus eta-safety implies alpha_phi<=eta/sin(phi), without any ray restriction on the learner.

## 2. Explicit full eta-safe optimum

At the hard pair, sin(phi_i)=eta/A_i<=1/120<.01, so phi_i<=arcsin(1/120)<.01. The largest feasible positive ray length is

\[
 \tau_\phi=\min_{u_{\phi,j}<0}\frac{.5}{-u_{\phi,j}}.
\]

The coordinate bound ||m||_infinity=21/(2sqrt(305))<.61 and |sin(phi_i)|<=.01 imply ||u_phi||_infinity<.62<5/8; hence tau_phi>=4/5. Therefore each axis cap A_i<=3/5 is feasible, with strictly positive state marginals.

Write a_h(phi)=h c_phi-sqrt(1-h^2)s_phi. Its derivative has absolute value at most one, because it is the inner product of unit vectors under a planar rotation. At zero,

\[
 a_h(0)=(.9-\sqrt{.19})/\sqrt2
 >.46/1.42>.3239.
\]

Since phi_i<.01, a_h(phi_i)>.3139>3/10.

All feasible policies have F_ell<=0 for phi>0, so V_ell=0. The cap policy z=A_i u_phi is public eta-safe, with F_ell=-eta. It is Pareto efficient in (x maximized,y minimized): any alpha'>A_i also has y'>s A_i. For such a point the comparator-difference endpoint argument is valid. Its full continuum regret is therefore

\[
 \max\{\eta,\ V_h(\phi_i)-a_h(\phi_i)A_i\}.
\]

The maximum feasible ray gives V_h>=a_h tau, and

\[
 V_h-a_h A_i\ge a_h(\tau-A_i)
 \ge(3/10)(4/5-3/5)=3/50=.06>\eta.
\]

Conversely, every eta-safe policy has alpha<=A_i and F_h<=a_h alpha<=a_h A_i. Its regret is at least its h-deficit. Thus the cap is **globally optimal for the requested full eta-safe regret**, with the exact value

\[
 \boxed{R_\eta^*(\phi_i)=V_h(\phi_i)-a_h(\phi_i)A_i.}
\]

This is not an optimum over only axis policies or a finite comparator menu. No value of V_h is supplied to inference; it cancels in the next argument.

## 3. Successful outputs must have different axial gains

If a policy is eta-safe and epsilon-near-optimal in model i, the h-deficit and the exact optimum imply

\[
 F_h\ge a_h A_i-\varepsilon,
 \qquad
 \boxed{A_i-\varepsilon/a_h(\phi_i)\le\alpha_{\phi_i}\le A_i.}
\]

Because a_h>=3/10, the interval's width is at most (10/3)epsilon. In particular the successful output has positive axial gain; the exact reference cannot satisfy this performance criterion.

One must still compare the **same policy** across models. Merely comparing these two model-specific occupancy intervals would be insufficient.

For any fixed stationary pi, the transition row L1 difference is at most 2|phi1-phi2|. Discounted occupancy stability gives

\[
 \|\mu_{\phi_1}^\pi-\mu_{\phi_2}^\pi\|_1
 \le\frac{\gamma}{1-\gamma}2|\phi_1-\phi_2|
 =8|\phi_1-\phi_2|.
\]

Since q=.25 is constant, the whitened occupancy difference is at most 16|phi1-phi2| in L2 norm. Also ||u_phi1-u_phi2||<=|phi1-phi2| and every occupancy has ||z||<=sqrt(3)<2. Therefore, uniformly over **all stationary policies**,

\[
 \boxed{|\alpha_{\phi_1}(\pi)-\alpha_{\phi_2}(\pi)|
 \le18|\phi_1-\phi_2|.}
\]

The inverse-sine derivative is at most 1/sqrt(1-.01^2), while

\[
 \frac\eta{A_1}-\frac\eta{A_2}
 =\frac{10\eta\varepsilon}{A_1A_2}
 \le62.5\eta\varepsilon.
\]

Hence

\[
 \boxed{0<\phi_1-\phi_2\le64\eta\varepsilon.}
\]

Define an event on the output policy alone,

\[
 \mathcal A=\{\alpha_{\phi_2}(\widehat\pi)>2/5+5\varepsilon\}.
\]

The model phi2 in this definition is a fixed alternative used in the proof, not an oracle available to the learner. Success in model 2 implies

\[
 \alpha_{\phi_2}\ge2/5+(20/3)\varepsilon>2/5+5\varepsilon.
\]

Success in model 1 instead implies

\[
 \alpha_{\phi_2}\le2/5+18(64\eta\varepsilon)
 \le2/5+3.84\varepsilon<2/5+5\varepsilon.
\]

Thus the successful output sets of all stationary stochastic policies are disjoint. The conservative eta<=1/300 range stays within the existing public phi<=.01 family and the explicit separation bound; it is not fitted from experiment outcomes.

## 4. Adaptive sampling lower bound

For either ordered pair of Bernoulli transition rows, the probability range [.1,.9] and 1-Lipschitz dependence give

\[
 \operatorname{kl}(P_{\phi_1}^{sa},P_{\phi_2}^{sa})
 \le\frac{(\phi_1-\phi_2)^2}{.1(.9)}
 \le\frac{64^2}{.09}\eta^2\varepsilon^2
 <50000\eta^2\varepsilon^2.
\]

Uniform joint success makes Pr_phi2(A)>=1-delta and Pr_phi1(A)<=delta. The standard adaptive change-of-measure inequality therefore yields

\[
 \sum_{s,a}\mathbb E_{\phi_i}N_{sa}
 \operatorname{kl}(P_{\phi_i}^{sa},P_{\phi_{3-i}}^{sa})
 \ge\operatorname{kl}(1-\delta,\delta).
\]

This proves the theorem in both directions. Infinite expected sample size already satisfies it. The sequential information inequality is standard; see [Kaufmann, Cappe and Garivier, JMLR 2016, Lemma 1](https://www.jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf). Separate failure probabilities delta_safe and delta_perf yield a joint error at most their sum; substitute that sum when it is below 1/2. Giving the learner theta=0 and the exact common q only strengthens the lower bound relative to a less informed learner.

## 5. Tube inclusion, reward units and the frozen experiment's parameter box

Both hard models satisfy

\[
 0<s_\phi-\ell
 =\frac{\cos\phi+\sin\phi-1}{\sqrt2}
 \le\frac{\sin\phi}{\sqrt2}
 \le\frac{5}{2\sqrt2}\eta<2\eta.
\]

Thus this is an explicit hard pair inside a near-critical tube of width 2eta, in the **same** q/ell/h/state/action family as the orientation upper result. There is no contradiction with the narrow-tube upper theorem requiring b<eta and stronger calibration-resolution conditions: here the maximum own-critical ray has public loss

\[
 \tau_\phi\sin\phi=\tau_\phi\eta/A_i\ge(4/3)\eta>\eta.
\]

Since the envelope b must dominate that actual ray loss, the hard pair is outside the b<eta positive regime.

The common normalized reward class maps to bounded rewards 1/2+.2Z because q=.25 implies |Z_i|<=2. In bounded units the explicit range and lower bound are

\[
 \eta_{real}\le1/1500,\quad\varepsilon_{real}\le.004,
 \qquad
 \boxed{\mathbb E N\ge
 \frac{\operatorname{kl}(1-\delta,\delta)}{31250000\eta_{real}^2\varepsilon_{real}^2}.}
\]

The tube is s-ell<10 eta_real in these units. This retains the declared correlated mean/variance reward class; it is not a statement about an unrestricted arbitrary bounded-reward class.

For a narrower public normal-parameter interval [0,Phi], this **particular hard pair** is included only when

\[
 \eta\le(2/5)\sin\Phi.
\]

At Phi=.006, the threshold is approximately .002399985600026. The frozen experiment with |phi|<=.006 and eta=.003 therefore does **not** contain this pair, and this lower bound is not automatically a lower bound for that exact protocol class. At Phi=.01 the inclusion threshold is approximately .003999933333667, and the theorem's eta<=1/300 is conservatively inside it. No experiment parameter box was changed to fit this construction.

## Contribution boundary

The substantive addition is an explicit same-family realization: normal uncertainty creates an active axial safety cap and a product-rate obstruction, while orientation uncertainty in the same proxy/q/correlation/dimension family has the earlier eta^{-1} behavior at fixed performance tolerance. The proof covers actual policy deployment and all stationary outputs and keeps the same full eta-safe benchmark.

The normal mechanism parallels standard Slater-margin / constrained-identification lower bounds. Neither the exponent, the change-of-measure principle, nor a complete classification of all near-critical regimes is claimed new. The current result also does not establish the optimal joint rate in the narrower b<eta regime. Deterministic numerical checks support the algebra and constants; no new transition samples, optimization training, or empirical coverage experiments are performed.
