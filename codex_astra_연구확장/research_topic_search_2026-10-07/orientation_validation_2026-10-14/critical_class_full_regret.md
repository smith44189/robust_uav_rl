# 일반 유한 MDP의 critical class: 실제 최대 ray 정책의 full-regret 충분 상한

2026-10-14 · 새 결정적 증명·고정 표본 corollary · 기존 산출물 변경 없음

## 정확한 대상

`perturbation_classification.md`의 finite discounted MDP, fixed raw proxy R, fixed reference policy πref와 같은 correlated reward class를 쓴다. 모든 true P는 알려진 class M에 속하고

\[
c(P)\equiv c_*:=\sqrt{1-\ell^2},\qquad 0<\ell<1
\]

를 만족한다. 상관 하한 ℓ는 알려진 고정값이고 h>ℓ이다. q(P)는 변해도 된다. true class의 모든 모델에서 q_i≥q0>0, proxy standard deviation σ(P)≥σ0>0를 public assumption으로 둔다. c*≥c0>0, ℓ≥s0>0도 알려진 하한이다.

학습자는 각 transition row의 plain empirical frequency Phat를 쓴다. **Phat는 critical class M에 속할 필요가 없다.** reference qhat와 raw proxy 정규화를 Phat에서 계산하여 projected unit axis uhat를 만들고, estimated full occupancy polytope에서 최대 feasible ray를 사용한다. 이 occupancy를 stationary policy로 변환하고 true P에 배치한다.

아래는 모델족의 fixed calibration·support·variance 가정을 모두 포함한 충분 상한이다. 모든 unknown MDP에 대한 보편 rate, 최적 차원 의존성, η–ε 공동 matching lower bound를 주장하지 않는다. fixed one-angle family의 문구만 바꾼 결과가 아니라 q와 proxy 정규화 변동, plain empirical model의 class 이탈, active facet ties를 포함한 finite-MDP 정리다.

## 1. Plain empirical model의 floor 확보

εP=max_i||P_i−Phat_i||₁, B=γ/(1−γ), Rmax=max_i|R_i|라 하자. true public floors에서

\[
\bar q=q_0/2,\qquad\bar\sigma=\sigma_0/\sqrt2,
\qquad\bar c=c_0/2
\]

를 만든다. 이전 criterion의 Cv, CA, CΠ는 q0,σ0 대신 qbar,σbar를 넣어 계산한다. 구체적으로 S는 상태 수, n은 valid state-action 수, Amax는 상태별 action 수 최댓값이며

\[
W=2R_{max}/\bar\sigma,\quad
C_w=R_{max}/\bar\sigma+3R_{max}^3/\bar\sigma^3,
\]

\[
C_v=B\{W/(2\sqrt{\bar q})+C_w\},\quad
C_A=\gamma+(\sqrt{A_{max}}+\gamma\sqrt n)B/(2\sqrt{\bar q}),
\]

\[
\lambda_0=(1-\gamma)\sqrt{\bar q/S},\quad
C_\Pi=2C_A/\lambda_0,\quad T=C_v+C_\Pi,
\quad C_u=2T/\bar c.
\]

Define the public error threshold

\[
\xi_{floor}=\min\{q_0/(2B),\ \sigma_0^2/(6R_{max}^2B),\ c_0/(2T)\}.
\]

If εP≤ξfloor, qhat_i≥qbar follows from ||q−qhat||₁≤BεP. The raw variance difference is ≤3Rmax²BεP, so σhat≥σbar. Both these facts are established before applying the projector bound. Then ||Πv−Πhat vhat||≤TεP gives chat≥c*/2≥cbar. Thus there is no circular assumption about estimated geometry. s(P_hat) need not equal ℓ, and no estimated-normal floor is needed.

The learner checks these three estimated floors. If a floor fails, it returns the reference. On the stated model-error event no fallback occurs. Invalid normalized proxy or zero projected axis is therefore not silently used.

## 2. 최대 ray와 facet ties

For either q or qhat and its unit projected axis u, define

\[
\tau(q,u)=\min_{i:u_i<0}\frac{\sqrt{q_i}}{-u_i}.
\]

u∈ker(ED) and u⊥√q ensure that q+Dtu is a normalized feasible occupancy for 0≤t≤τ. There is a negative coordinate because u is nonzero and mean-orthogonal. Full support gives

\[
\tau\ge\sqrt{\bar q}=:t_{min}.
\]

Every probability occupancy satisfies ||D⁻¹(μ−q)||²=Σμ_i²/q_i−1≤1/qbar−1. At the last ray point this norm is τ, so

\[
\tau\le Z:=\sqrt{1/\bar q-1}.
\]

Every active coordinate has −u_i=√q_i/τ≥g0:=√qbar/Z>0. If ||u−uhat||∞≤g0/2, a coordinate active in either model stays negative in the other. At the estimated-active coordinate,

\[
\tau(q,u)-\tau(\widehat q,\widehat u)
\le\frac{|\sqrt q_i-\sqrt{\widehat q_i}|}{-u_i}
+\widehat\tau\frac{|u_i-\widehat u_i|}{-u_i}.
\]

Use the true-active coordinate for the opposite difference. This yields

\[
\boxed{|\tau(P)-\tau(\widehat P)|\le C_\tau\varepsilon_P,\qquad
C_\tau=\frac B{\sqrt{\bar q}g_0}+\frac{2ZC_u}{g_0},}
\]

provided εP≤g0/(2Cu). The proof permits multiple active coordinates and changes of active facet. Differentiability or a unique facet is not assumed.

## 3. Actual deployment와 exact-safe optimum까지의 거리

Set μhat=qhat+Dhat τhat uhat. Convert it to πhat by statewise normalization, choosing any distribution at states of zero nominal marginal. This still satisfies μ(Phat,πhat)=μhat because the discounted stationary flow equation has a unique solution. A zero action at an active facet is allowed. No Lipschitz policy-coordinate map is assumed.

From the prior actual-deployment criterion, with tmin=√qbar and τ1=Z,

\[
C_{deploy}=B\{2/\sqrt{\bar q}+Z/(2\bar q)\},\quad
C_*=C_{deploy}+ZC_u,
\]

\[
\|z_{true}-\widehat\tau u_P\|\le C_*\varepsilon_P.
\]

If εP≤tmin/(2C*), the actual true axial component is at least tmin/2. At true critical ℓ, the safe-loss identity gives

\[
\boxed{-F_\ell(\widehat\pi;P)\le C_{safe}\varepsilon_P^2,
\quad C_{safe}=C_*^2/(s_0t_{min}).}
\]

Adding the ray-length difference gives actual distance to the true maximum exact-safe point z0=τ(P)uP:

\[
\boxed{\|z_{true}-z_0\|\le C_{model}\varepsilon_P,
\qquad C_{model}=C_*+C_\tau.}
\]

All quantities on the left are true-model evaluation objects. The learner does not receive true q, true u, true τ, or a true optimum.

## 4. Full η-safe regret gap

Every true feasible z decomposes as z=αuP+e with e⊥uP in ker A. At ℓ=s(P), Fℓ≤0, with equality exactly on the nonnegative axis. Hence Vℓ=0, and the last feasible axis point is Pareto efficient for increasing x and decreasing y. The comparator-difference endpoint argument from `orientation_regret_extension.md` applies in any finite dimension. It gives

\[
\mathcal R_0^*(P)=\mathcal R_P(z_0)=V_h(P)-M_h^0(P),
\quad M_h^0=a_h\tau(P),\quad
a_h=hc_*-\sqrt{1-h^2}\ell>0.
\]

This is full continuum robust-value regret against the full policy comparator class. η-safe regret below does not require arbitrary-policy endpoint reduction.

For any η-safe occupancy, square the inequality
√(ℓ²α²+||e||²)≤ℓα+η/c* to obtain

\[
\|e\|^2\le2\ell\alpha\eta/c_*+(\eta/c_*)^2.
\]

Since ||z||≤Z and α≤Z, for 0<η≤1,

\[
\|e\|\le C_e\sqrt\eta,
\quad C_e=\sqrt{2\ell Z/c_*+1/c_*^2}.
\]

At an active true ray coordinate, nonnegative μ implies
α≤τ(P)+e_i/(-u_i)≤τ(P)+||e||/g0. If α≥0, Fh≤a_hα; if α<0, Fh≤0≤Mh0. Consequently

\[
M_h^\eta-M_h^0\le C_\eta\sqrt\eta,
\qquad C_\eta=a_hC_e/g_0.
\]

Every policy's full regret is at least its h-deficit. Thus R*η≥R*0−Cη√η. The robust utility is 1-Lipschitz in the true whitening z, so the full regret changes by at most Cmodel εP between the learned output and z0. Together,

\[
\boxed{\mathcal R_P(\widehat\pi)-\mathcal R_\eta^*(P)
\le C_\eta\sqrt\eta+C_{model}\varepsilon_P.}
\]

The benchmark is recomputed in the same true model on both sides, so it is not incorrectly held fixed across P changes. This theorem never supplies that benchmark to inference.

## 5. 고정 generative sampling의 명시적 충분조건

Use m independent next-state observations from each of n rows and form unsmoothed empirical probabilities. For one row, the L1 error equals the maximum over 2^S sign vectors of a centered average of values in [−1,1]. Hoeffding and a union over row/sign pairs give

\[
\Pr\{\varepsilon_P>\zeta_m\}\le\delta,
\qquad \zeta_m=\sqrt{\frac{2\{S\log2+\log(n/\delta)\}}m}.
\]

Set

\[
\xi_0=\min\{\xi_{floor},\ t_{min}/(2C_*),\ g_0/(2C_u)\}.
\]

If 0<η≤min{1, εperf²/(4Cη²)} and

\[
\boxed{m\ge\left\lceil 2\{S\log2+\log(n/\delta)\}
\max\{\xi_0^{-2},\ C_{safe}/\eta,
4C_{model}^2/\varepsilon_{perf}^2\}\right\rceil,\qquad N=nm,}
\]

then with probability at least 1−δ the actual deployed policy is η-safe and has full robust-value regret at most εperf above the true full-policy η-safe optimum. Dimensions, discount, support, variance, critical alignment, and h−ℓ dependence all appear in the displayed constants. These may be extremely conservative.

For fixed public class constants, this is a small-η, restricted η–ε sufficient dependence O(η⁻¹+εperf⁻²), plus a fixed local-entry cost. It is not dimension-optimal, does not remove the fixed-critical-class assumption, does not provide ε matching lower bounds, and does not apply to offline reference logs without generative coverage. Adaptive stopping or multiple checkpoints need a confidence sequence or explicit error allocation.

## 6. 보상 단위와 아직 남은 범위

For an affine true reward .5+sZ, all improvement/regret quantities scale by s. The gap becomes Cη√(sηreal)+sCmodel εP, and Csafety becomes sCsafe. Replace the target condition by

\[
0<\eta_{real}\le\min\{s,\varepsilon_{real}^2/(4sC_\eta^2)\},
\]

and the sampling maximum by {ξ0⁻², sCsafe/ηreal, 4s²Cmodel²/εreal²}. To fit the **whole** moment/correlation ambiguity class in [0,1] uniformly over a generic varying-q class, choose s≤√q0/2. The previous s=.2 is automatically valid in the original q=.25 family; it cannot be reused for arbitrary tiny-q finite MDPs without checking this condition or reanalyzing a truncated reward class.

This is a deterministic upper theorem plus concentration corollary. The numerical checker contains finite population models and facet-tie arithmetic only, with no new environment sampling or general empirical RL performance claim. Publication novelty must be assessed against existing constrained-learning sensitivity and reward-geometry work. A broader normal/orientation minimax classification, efficient sharp constants, practical general-MDP experiments, and matching lower bounds outside the explicit one-angle family remain separate work.
