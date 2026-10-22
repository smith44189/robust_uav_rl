# Continuous parameter bounds with changing q and proxy normalization

2026-10-15. The implementation concerns an affine two-state/two-action transition family. It makes no exactly critical promise and does not freeze reference occupancy or raw-proxy normalization across models. Analytic formulas below are real-arithmetic statements. Float64 polynomial roots and guards are numerical evaluation, not a formal directed-rounding proof.

## Actual policy and reference distributions

For a fixed stationary policy pi, write T01(t) and T11(t) for its affine next-state-1 probabilities. The normalized discounted state mass is

`d_pi(t)=[(1-gamma)rho1+gamma T01(t)]/[1-gamma(T11(t)-T01(t))]`.

The denominator is positive and at least 1-gamma. A linear-fractional function has a derivative of constant sign, so its extrema are at the parameter interval endpoints. State-action occupancy is `((1-d_pi)pi0,d_pi pi1)`. Applying the same formula to the fixed reference gives the actual q(t); these two occupancies can vary differently. Full support of the reference and initial distribution ensures positive q throughout a valid interval.

Let m0,m1 and z0,z1 be conditional raw-proxy first and second moments under reference actions at each state. For reference state-1 mass d,

`mean_q=m0+(m1-m0)d`,

`sigma_q²=z0+(z1-z0)d-[m0+(m1-m0)d]²`.

The variance is a concave quadratic. Its minimum is at an endpoint; its maximum is at an endpoint or its vertex. Thus the helper explicitly encloses q, its mean, and sigma, including their change with the model. A zero variance or support floor is rejected.

## Fixed-policy robust utilities

The standardized proxy improvement is `x=(E_mu raw-E_q raw)/sigma_q`. Its numerator is a quadratic-over-quadratic rational function because both state masses are linear-fractional. Let d_p and d_r be policy and reference masses, and `C_s=sum_a pi_sa²/ref_sa`. Then

`chi=sum_i (mu_i-q_i)²/q_i = C0(1-d_p)²/(1-d_r)+C1 d_p²/d_r-1`.

This is another low-degree rational function with a positive denominator. For any rational N/D, all extrema occur at endpoints or real roots of `N'D-ND'`. The implementation evaluates these analytic critical candidates with a declared numerical expansion. It does not replace the continuous parameter set with a sampling grid.

Since `y=sqrt(chi-x²)`, interval x and chi bounds give y bounds using the range of x² and the fact y>=0. For each positive correlation r,

`r*x_lower-sqrt(1-r²)*y_upper <= F_r(t,pi) <= r*x_upper-sqrt(1-r²)*y_lower`.

Minimizing the lower expression over the full requested correlation interval gives a full-safety lower bound. Its minimizing r is the lower endpoint when x_lower>=0, or the clipped stationary value `-x_lower/hypot(x_lower,y_upper)` otherwise. The corresponding upper expression also yields a full-safety upper. The actual reference has mu=q and robust utility exactly zero for every model; only an exactly equal reference policy receives this structural shortcut.

The candidate whitening norm is sqrt(chi). Every simplex occupancy has norm at most `sqrt(1/min(q_lower)-1)`, which also supplies a valid continuum correlation allowance without an exactly critical geometric assumption.

## Uniform normalization remainder for all occupancies

Put `w(q)=(raw-E_q raw)/sigma_q`, `v(q)=sqrt(q)*w(q)`, and

`B(q)=diag(1/sqrt(q))-v(q)w(q)^T-sqrt(q)1^T`.

For every normalized nonnegative occupancy mu, q^T w=0, v^T sqrt(q)=0, and sum(mu)=1 imply

`x=w(q)^T mu`,

`y=||B(q)mu||`.

This removes the centering constant from the functional while retaining every normalization change. Relative to a nominal q0 in the interval,

`|x-x0| <= max_i|w_i-w0_i|`,

`|y-y0| <= max_j||B_j-B0_j||`.

The second inequality follows from convexity of the norm and the simplex weights mu_j. Interval arithmetic on positive q and sigma gives simultaneous component bounds on w and B. Thus for every occupancy and every parameter in the interval,

`|F_r(q(t),mu)-F_r(q0,mu)| <= r*Delta_w+sqrt(1-r²)*Delta_B`.

Consequently a nominal global supporting plane plus this remainder upper-bounds the TRUE normalized functional over the whole interval and entire simplex, even when the nominal occupancy is not feasible in the true model. A full-regret LP cut must use `t+g_r mu >= V_r_lower-offset-remainder_r`; a necessary eta-safety cut is `g_ell mu+offset >= -eta-remainder_ell`. A high-utility optimum floor uses the same remainder. Keeping the nominal plane without this correction would freeze the proxy normalization and use an invalid comparator relaxation.

The statistical model confidence set and the numerical LP dual certification are separate inputs. These helpers construct deterministic continuous-model bounds; they do not supply a confidence probability, a global policy optimizer, or publication novelty.

## Critical projection bound without a fixed-critical promise

In a two-state model, the row space of `E sqrt(q)` contains sqrt(q) because the sum of the two flow rows equals `(1-gamma)1^T`. Let `b1=(1-gamma)rho1` and `h=E1-b1 1^T`. Reference feasibility gives `sum(q*h)=0`, so `f=sqrt(q)*h` is the second row-normal direction, orthogonal to sqrt(q). The standardized proxy axis v is also orthogonal to sqrt(q). Its projection onto this row space therefore has length

`s=|sum(q*raw*h)|/[sigma*sqrt(sum(q*h²))]`.

The centered raw mean drops out because sum(q*h)=0. Since h is affine in t and reference state mass is linear-fractional, the numerator moment is quadratic-over-linear and the weighted normal power is cubic-over-linear. Their endpoint/derivative-root extrema, the actual sigma interval, and ordinary signed interval division give continuous s bounds. Monotonicity of sqrt(1-s²) gives c bounds. This is an interval for the true model-dependent critical scalar; it never assumes s equals a fixed public lower correlation.

For any true feasible whitened displacement, `x=c*alpha`, `y>=s*|alpha|`. Thus, for positive correlations, a model-cell norm bound Z yields

`V_r <= max(0,r*c_upper-sqrt(1-r²)*s_lower)*Z`.

In particular `r<=s_lower` proves V_r=0 for every model in the cell. This is a valid geometric upper bound even when a zero-displacement witness produces a loose nominal supporting plane. It does not justify exact-critical optimal-policy cuts or hold q fixed across the cell.
