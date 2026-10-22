# Normal hard pairs inside a shrinking near-critical tube

2026-10-14 · A bounded inclusion check, not a new exponent or experiment.

## Precise conclusion

The already-proved 3-state normal-uncertainty hard pair lies inside the public class

\[
\boxed{|s(P)-\ell|\le\kappa,\qquad \kappa=\tfrac83\eta,}
\]

where η is in standardized-reward improvement units. Therefore, even this O(η)-width tube contains instances requiring

\[
\boxed{\mathbb E N\ge
\frac{\operatorname{kl}(1-\delta,\delta)}
{200000\eta^2\varepsilon^2}}
\]

for joint η-safety and ε-near-optimality relative to the **true full-policy η-safe robust-value-regret optimum**. This holds for 0<η≤1/200, 0<ε≤1/40, 0<δ<1/2. The logarithmic order statement Ω(η⁻²ε⁻² log(1/δ)) uses δ≤1/4.

This is an inclusion of the earlier hard pair and a reapplication of its answer-set argument. The proof does not require correctness outside the shrinking tube. Consequently a learner's prior knowledge that the model belongs to that tube does not remove the lower bound: both indistinguishable models remain admissible.

The correlation values in this family are **ℓ=√(3/8), h=.9**. These satisfy the general near-critical theorem's setup. They are not the numerical ℓ=1/√2 of the earlier 2S2A orientation example. We do not claim this construction proves the same lower bound for every prescribed ℓ, or embeds it in that same 2S2A family.

## 1. Unchanged model, proxy, and data access

Use exactly the model and raw proxy of `eta_policy_learning_2026-10-13/eta_minimax_lower_bound.md`. There are three states and four valid state-action pairs. The initial state is the root. The root transitions to absorbing state 1 with unknown probability p and to absorbing state 2 with probability1−p. Only state 1 has two actions. γ=.8, and the fixed raw proxy is (0,−1,+1,+1). The reference policy chooses the two state-1 actions uniformly.

For a stationary policy whose signed state-1 action balance is u∈[−1,1],

\[
q_p=(.2,.4p,.4p,.8(1-p)),
\]
\[
\mu_p(u)=(.2,.4p(1-u),.4p(1+u),.8(1-p)).
\]

On p∈[.4,.6], q_i≥.16. The raw-proxy variance is

\[
\sigma^2(p)=.8-.64(1-p)^2\ge.5696>(3/4)^2.
\]

Thus this family has public uniform support and variance floors and a fixed known raw proxy/reference policy, exactly as required by the general near-critical setup. There are no neural-policy restrictions. The lower bound already holds for the common stationary output class.

The learner may adaptively request a next-state sample from any row. Only the root row is informative; it gives a Bernoulli(p) observation. Other transitions are deterministic and known. The learner does **not** receive exact q_p, exact σ(p), exact s(p), or a true-reward oracle. In this one-dimensional family, any of those exact model-dependent quantities could identify p and invalidate the intended information lower bound. A public lower bound such as σ≥3/4 is different from an oracle returning the exact σ(p).

## 2. Explicit critical correlation and its relation to the safety deficit

Let

\[
D(p)=1-.8(1-p)^2,\qquad T(p)=\sqrt{.8p}.
\]

The whitened full-action ray has norm T(p), and its proxy alignment and critical correlation are

\[
\boxed{c^2(p)=p/D(p),\qquad s(p)=\sqrt{1-p/D(p)}.}
\]

At p0=.5, c²=5/8 and s=ℓ=√(3/8). For p<.5, s(p)>ℓ, since

\[
\frac{d}{dp}\frac{p}{D(p)}
=\frac{.2+.8p^2}{D(p)^2}>0.
\]

Write cℓ=√(1−ℓ²)=√(5/8) and define the positive low-correlation safety deficit of u=1:

\[
d(p):=-F_{\ell,p}(1)
=T(p)\{c_\ell s(p)-\ell\sqrt{1-s(p)^2}\}.
\]

For f(s)=cℓs−ℓ√(1−s²), f(ℓ)=0. If s≥ℓ, then

\[
f'(s)=c_\ell+\frac{\ell s}{\sqrt{1-s^2}}
\ge c_\ell+\frac{\ell^2}{c_\ell}=1/c_\ell.
\]

Therefore

\[
s(p)-\ell\le\frac{c_\ell}{T(p)}d(p).
\]

The old hard roots lie in J=[.45,.5]. On J, T(p)≥√(.8·.45)=.6 and cℓ<.8, giving the analytic bound

\[
\boxed{0<s(p)-\ell\le\tfrac43 d(p).}\tag{1}
\]

No estimated derivative or numerical fit is used in (1).

## 3. Inclusion of both old hard models

The old construction chooses safety caps

\[
u_1=1/2,\qquad u_2=1/2+10\varepsilon\le3/4,
\]

and the unique roots p_i∈J satisfying d(p_i)=η/u_i. Its original proof establishes root existence and

\[
\frac{80}{3}\eta\varepsilon\le p_2-p_1\le200\eta\varepsilon.
\]

Since u_i≥1/2, d(p_i)≤2η. Substituting into (1) proves

\[
0<s(p_i)-\ell\le\tfrac43d(p_i)\le\tfrac83\eta=\kappa.
\]

For η≤1/200, κ≤1/75<1/50. Thus one may use a fixed outer calibration envelope κ0=1/50, which obeys κ0<min{ℓ,h−ℓ}. The class constants c_floor=√(1−(ℓ+κ0)²)>0, s_floor=ℓ−κ0>0 and h−(ℓ+κ0)>0 are independent of η and ε. The actual class for the lower bound is the restricted tube within J; it is not the claim that every p∈[.4,.6] lies in that small tube.

For each hard model, let b_i=F_{h,p_i}(1)∈[1/5,1/2]. The full continuum regret for u≥0 is exactly

\[
\mathcal R_{p_i}(u)=\max\{d(p_i)u,b_i(1-u)\}.
\]

The η-safety caps u_i are strictly active, and the successful stationary outputs are exactly

\[
G_i=[u_i-\varepsilon/b_i,u_i].
\]

Their intervals are disjoint: supG1=.5 and infG2≥.5+5ε. Every uniformly correct learner on the tube must therefore distinguish p1 from p2. The adaptive root-observation KL is at most200000η²ε² per informative query. The old change-of-measure argument yields the displayed lower bound for each of the two models, and hence for the total generative query count. Uniform correctness on any larger near-critical class containing these two models inherits it.

This remains a minimax statement with hard parameters depending on η and ε. It does not assert the product cost at every fixed p or at p=.5. It also does not replace the full η-safe benchmark by an exact-safe benchmark.

## 4. Why this does not contradict the small-coefficient upper bound

The near-critical max-ray upper theorem requires

\[
b_{cal}:=Z\kappa/c_{floor}\le\rho\eta,
\qquad \rho<1,
\]

not merely κ=O(η). The hard models are outside this sufficient subregime for a direct reason that does not rely on loose constants. Their true maximum feasible projected ray is u=1, and its exact public-interval safety loss is

\[
\boxed{d(p_i)=\eta/u_i\in[4\eta/3,2\eta]>\eta.}
\]

It is unsafe even with perfect transition knowledge. Also its true-critical low utility is zero, so the valid calibration bound necessarily satisfies bcal≥d(p_i)>η. It cannot satisfy bcal≤ρη for any ρ<1.

To meet safety, a learner must shrink to an active policy cap between.5 and.75 and locate that cap accurately enough for ε-near-optimality. This is precisely the earlier normal/Slater sensitivity mechanism. The narrower sufficient tube avoids that active-cap regime. There is no logical conflict between an η⁻¹ sufficient bound on a smaller class and an η⁻²ε⁻² minimax lower bound on a wider class, even though both widths are described coarsely as O(η).

## 5. Bounded rewards, errors, and provenance

For real rewards .5+.2Z, all standardized admissible rewards lie in [0,1] because q_i≥.16. The correlation width κ does not rescale, while ηreal=.2η and εreal=.2ε. Thus

\[
\boxed{\kappa=\tfrac{40}{3}\eta_{real},\qquad
\mathbb E N\ge
\frac{\operatorname{kl}(1-\delta,\delta)}
{125000000\eta_{real}^2\varepsilon_{real}^2},}
\]

for ηreal≤.001 and εreal≤.005. The maximum-ray safety loss lies in [4ηreal/3,2ηreal]. Reward scaling supplies no new observations or model-dependent oracle.

The error δ is joint safety-and-performance failure. With separate errors δs and δp, replace it by δs+δp<1/2. The statement proportional to log(1/δ) uses δ≤1/4; the exact binary-KL formula permits δ<1/2.

The inverse-square safety-margin/accuracy mechanism was already compared with [Vaswani, Yang and Szepesvári, §7 and Appendix E.1](https://arxiv.org/html/2206.06270) in the old lower proof. This note claims no new exponent or information-theoretic principle. Its addition is the explicit inclusion constant for the current calibration tube, with unchanged raw proxy, unknown q normalization, data access and full-regret benchmark.

The companion JSON records deterministic root and coefficient checks, exact rational constant checks, an embedded reproducible verification program, hashes of this note and the frozen source proof, and the absence of environment sampling. The numerical checks support the algebra; inequality (1) and the hard-pair inclusion are proved analytically above.
