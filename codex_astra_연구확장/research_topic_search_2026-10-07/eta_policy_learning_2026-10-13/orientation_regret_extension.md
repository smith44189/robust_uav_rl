# Orientation family의 full η-safe regret 학습으로의 제한적 확장

2026-10-13 · orientation_geometry_exploration의 새 보충 · 기존 파일·실험 수정 없음

## 정확한 결론

앞 문서의 실제 2S2A unknown-transition family를 그대로 사용한다. θ∈[−.1,.1], γ=.8, q=.25, c=ℓ=1/√2, h=.9이다. 이번에는 고정 길이 τ=.2가 아니라 **추정 모델의 최대 exact-safe ray**로 정책을 구성한다.

normalized η,ε가 0<η≤1 및 η≤ε²/16을 만족하면, 이 정책은

\[
N=4\left\lceil\frac{K^2\log(2/\delta)}{2\cos^2(.1)}
\max\{1/\eta,36/\varepsilon^2\}\right\rceil,
\quad K^2=160/61
\]

개의 generative samples로 확률 1−δ 이상에서 **η-safety와 full η-safe optimal regret에 대한 ε-optimality**를 함께 달성한다. 즉 이 restricted orientation family에서는 O((η⁻¹+ε⁻²)log(1/δ))의 충분조건을 얻는다. 허용 범위 η≤ε²/16을 반드시 포함해야 한다.

이제 benchmark 자체는 앞선 η-safe regret 문제와 같지만, 모델 class는 scalar critical alignment가 고정되어 normal uncertainty가 제외된 class이다. 일반 문제의 η⁻²ε⁻² 하한을 반박하지 않는다. 최적률·matching lower bound도 아직 주장하지 않는다. 기존 fixed τ=.2 실험을 이 새 max-ray 정책의 실험으로 재해석하지 않는다.

## 1. 최대 exact-safe ray의 안정된 facet

앞 문서의 unit kernel axis를 uθ, transverse axis를 kθ라 하자. exact-safe occupancy는

\[
\mu=q+\tfrac12 t u_\theta,\qquad 0\le t\le t_0(\theta).
\]

u0=(21,−13,13,−21)/(2√305)이며 ||uθ−u0||₂≤|θ|/√2<.071이다. 따라서 coordinate 4가 유일하게 가장 작은 coordinate이고, uθ의 다른 negative coordinate는 절댓값 .5 미만이다. 특히

\[
b_\theta=-u_{\theta,4}\in[.5,.7],\qquad
\boxed{t_0(\theta)=\frac{.5}{b_\theta}\in[5/7,1].}
\]

또한 ||uθ′||₂=1/√2이므로 |t0′(θ)|≤√2<1.5이다. 여기서 t는 whitened occupancy 길이이며 action probability가 아니다.

추정값 θhat로 μhat=q+(t0(θhat)/2)uθhat를 만들고 상태별로 정규화하여 πhat를 얻는다. Coordinate 4의 action 확률은 0이 될 수 있지만 두 state marginals는 양수이므로 정책은 잘 정의된다. 참 모델에서 이 정책을 배치한 occupancy를 μtrue라고 쓴다.

## 2. 실제 배치 정책의 safety와 true exact-safe optimum까지의 거리

Δ=θhat−θ, that=t0(θhat)라 하자. 앞 문서의 정확한 flow-residual 계산은 임의의 positive ray 길이에 대해 성립하므로

\[
\|z_{true}-\widehat t u_{\widehat\theta}\|_2
\le\frac{\widehat t\sqrt{305}}5(1-\cos\Delta),
\quad z_{true}=2(\mu_{true}-q).
\]

that≤1이고 |Δ|≤.2이다. 이전의 α≥.918 that, |β|≤1.07 that |Δ| bound와 임계점 identity에서

\[
\boxed{-F_{\ell,\theta}(\widehat\pi)\le\widehat t\Delta^2\le\Delta^2.}
\]

true 최대 exact-safe ray z0=t0(θ)uθ와의 거리는

\[
\begin{aligned}
\|z_{true}-z_0\|_2
&\le1.8\Delta^2+|t_0(\widehat\theta)-t_0(\theta)|
+t_0(\theta)\|u_{\widehat\theta}-u_\theta\|_2\\
&\le1.8\Delta^2+(1.5+1/\sqrt2)|\Delta|
\le\boxed{3|\Delta|}.
\end{aligned}
\]

The robust utility F_r(z)=r vᵀz−√(1−r²)||Proj_{v⊥}z|| is **1-Lipschitz** in z: split a difference into its v and v⊥ components and apply Cauchy–Schwarz with coefficient norm one. The full comparator benchmark is the same when comparing two policies in the same true model. Consequently the continuum regret is also 1-Lipschitz, and

\[
\mathcal R_\theta(\widehat\pi)
\le\mathcal R_\theta(z_0)+3|\Delta|.
\]

## 3. Exact-safe optimum의 full regret

At critical ℓ, every feasible policy has F_ℓ≤0; equality holds only on the nonnegative exact-safe ray. Thus V_ℓ=0. The last feasible ray point z0 is Pareto efficient for increasing x and decreasing y: a strict dominating point would have F_ℓ>0, which is impossible.

For any comparator ν, its utility difference from z0 has the form A r+B√(1−r²). If A,B have opposite signs it is monotone in r. If both are nonpositive it cannot produce positive regret. Both nonnegative with one strict would dominate z0 and are impossible. Hence its largest relevant difference occurs at ℓ or h. The ℓ deficit is zero, so

\[
\boxed{\mathcal R_0^*(\theta)
=\mathcal R_\theta(z_0)
=V_h(\theta)-M_h^0(\theta),}
\]

where M_h^0=F_h(z0)=a_h t0 and a_h=(h−√(1−h²))/√2. This is the full continuum regret, not an unverified two-endpoint approximation.

## 4. η-safe optimum이 exact-safe optimum보다 얻는 이득은 최대 O(√η)

임의의 true feasible occupancy의 whitened difference를 z=αuθ+βkθ라 하자. q=.25이고 μ가 simplex에 속하므로 ||z||₂²=4Σμ_i²−1≤3이다. η-safety는 다음과 같다.

\[
\frac{\sqrt{\alpha^2+2\beta^2}-\alpha}{2}\le\eta.
\]

It implies α≥−η and β²≤2η(α+η). Thus, for 0<η≤1,

\[
|\beta|\le\sqrt{2\eta(\sqrt3+1)}\le\tfrac52\sqrt\eta.
\]

Coordinate 4 nonnegativity gives

\[
\alpha\le t_0(\theta)+\frac{\beta k_{\theta,4}}{b_\theta}
\le t_0(\theta)+2|\beta|.
\]

When α≥0, F_h(z)≤a_hα and a_h<.4. When α<0, F_h(z)≤0≤M_h^0. Therefore the best high-trust utility among all η-safe policies satisfies

\[
\boxed{M_h^\eta-M_h^0\le2\sqrt\eta.}
\]

Every policy's regret is at least its h-endpoint deficit, independently of any endpoint-reduction theorem. Hence

\[
\mathcal R_\eta^*(\theta)\ge V_h-M_h^\eta
\ge\mathcal R_0^*(\theta)-2\sqrt\eta.
\]

Combining this with Section 2 yields the central bound

\[
\boxed{\mathcal R_\theta(\widehat\pi)-\mathcal R_\eta^*(\theta)
\le2\sqrt\eta+3|\widehat\theta-\theta|.}
\]

No equality between full η-safe regret and a particular scalarized optimization is assumed here. The full benchmark V_h need not be computed by the learner.

## 5. Finite sample sufficient guarantee and units

Use the preceding document's independent per-row m Bernoulli samples, sine contrast, and clipped arcsin estimator. With probability at least 1−δ,

\[
|\widehat\theta-\theta|\le
\frac K{\cos(.1)}\sqrt{\frac{\log(2/\delta)}{2m}}.
\]

If η≤ε²/16 and this radius is at most min{√η,ε/6}, the actual deployed policy is η-safe and has regret at most ε above the **true η-safe full-policy optimum**. This proves the sample count stated at the start. The condition is sufficient, not necessary; this argument does not cover arbitrarily fine ε at fixed positive η because it deliberately targets the exact-safe ray rather than solving the full η-safe optimum.

For R_real=.5+s Z with s=.2, the bounds become

\[
-F_{\ell,real}\le s\Delta^2,\qquad
\mathcal R_{real}(\widehat\pi)-\mathcal R^*_{\eta_{real}}
\le2\sqrt{s\eta_{real}}+3s|\Delta|.
\]

It suffices that η_real≤min{s,ε_real²/(16s)} and

\[
m\ge\left\lceil\frac{K^2\log(2/\delta)}{2\cos^2(.1)}
\max\{s/\eta_{real},36s^2/\varepsilon_{real}^2\}\right\rceil.
\]

All bounds are fixed-sample statements. Simultaneous checkpoints require a confidence sequence or allocated errors. No new rollout or policy-learning experiment is included in this extension.

## Remaining contribution gate

This result removes the earlier fixed-gain/full-regret benchmark mismatch within its stated η–ε regime. It remains a structured-family upper bound. There is no η⁻¹ matching lower bound, no universal generalization to multiple uncertain flow directions, and no claim that the Slater exponent is new. A useful next theorem would characterize which model perturbations preserve this quadratic safety behavior, and establish corresponding lower bounds using **deployed-policy** answer sets. The known normal-uncertainty hard family and this orientation class may then be compared under the same benchmark without pretending their model assumptions are identical.
