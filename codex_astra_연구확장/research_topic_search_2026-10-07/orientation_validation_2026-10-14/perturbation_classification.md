# 미지 전이의 섭동이 안전 손실에 일차·이차로 들어가는 조건

2026-10-14 · 독립 결정적 증명 · 이전 산출물 변경 없음

## 결론과 범위

유한 discounted MDP에서 **고정된 raw proxy와 reference policy**를 사용하더라도, 모델 P에 따라 reference occupancy q, proxy 정규화와 controllable direction이 달라질 수 있다. 이 변화를 모두 포함해 추정 occupancy를 정책으로 바꾸고 실제 true P에 배치한다.

아래의 국소 조건에서는 true critical correlation의 안전 손실이 모델 오차의 제곱으로 제한된다. 핵심 조건은 full support와 proxy variance의 양의 하한, 투영 방향의 비퇴화, critical normal 성분의 비퇴화, 그리고 0과 떨어진 양의 ray 길이다. **q가 고정되어야 한다는 조건은 없다.** c가 고정된 모델족이면 같은 주어진 상관 하한 ℓ에서 이 결과를 사용할 수 있다.

반면 ℓ를 고정하고 true critical correlation이 일차로 변하면, 방향을 정확히 알아도 별도의 일차 손실 항이 생길 수 있다. 따라서 모든 전이 오차에 이차 손실을 주장할 수 없다. 이는 알려진 flow/projection의 국소 안정성과 cone curvature를 결합한 충분조건이며, 새로운 일반 통계 원리나 모든 모델족의 minimax rate를 증명한 결과가 아니다.

## 1. 정의

S개의 상태와 n개의 유효 state-action을 가지며, 상태별 action 수의 최댓값은 Amax이다. γ∈(0,1), 초기 분포 ρ, stationary reference policy πref, bounded raw proxy R은 알려져 있고 고정되어 있다. Rmax=max_i|R_i|이다. 각 transition row는 stochastic vector다.

\[
E(P)=C-\gamma P^\top,\quad b=(1-\gamma)\rho,
\quad E(P)q(P)=b,\quad D(P)=\operatorname{diag}\sqrt{q(P)}.
\]

q(P)는 같은 πref를 P에 배치한 normalized discounted occupancy다. proxy는 q 아래 mean 0, variance 1로 정규화한다.

\[
w_P=\frac{R-\mathbb E_{q(P)}R}{\sigma(P)},\quad
v_P=D(P)w_P,\quad A(P)=E(P)D(P),\quad K(P)=\ker A(P).
\]

ΠP는 K(P)의 orthogonal projector이고

\[
a_P=\Pi_P v_P,\quad c(P)=\|a_P\|_2,\quad
s(P)=\sqrt{1-c(P)^2},\quad u_P=a_P/c(P).
\]

mean-zero geometry에서 vP는 unit vector다. occupancy change의 whitening z=D(P)⁻¹(μ−q(P))는 K(P)에 속하고 √q(P)와 직교한다. x=vPᵀz, y=√(||z||²−x²)라 하면 본 uncertainty model의 worst true improvement는 F_r=r x−√(1−r²)y다. 참보상은 q 아래 mean 0, variance 1, raw proxy와 correlation r을 갖는 전체 class다. 추가 pointwise reward constraints로 이 class를 잘라낸 경우에는 이 식부터 다시 확인해야 한다.

## 2. Actual deployment의 명시적 국소 bound

true P와 estimated Phat에 대해 ε=max_i||P_i−Phat_i||₁라 둔다. 두 모델에서

\[
q_i\ge q_0>0,\quad\sigma\ge\sigma_0>0,\quad c\ge c_0>0,
\quad s(P)\ge s_0>0
\]

를 가정한다. c≤1은 자동이며, 아래 loss bound에는 true s의 하한만 필요하다. estimated s가 0일 때도 projected axis는 c>0이면 정의된다.

estimated occupancy는 **실제로 estimated flow를 만족하고 nonnegative**여야 한다.

\[
\widehat\mu=\widehat q+\widehat D\widehat\tau u_{\widehat P},
\qquad 0<\tau_0\le\widehat\tau\le\tau_1.
\]

상태별로 μhat를 정규화해 πhat를 만들고 true P에서 다시 occupancy μtrue를 계산한다. estimated state marginal이 0인 경우 해당 상태의 policy를 임의로 정의해도 estimated occupancy와 일치한다. 아래 proof는 policy map 자체의 Lipschitz continuity를 요구하지 않는다.

다음 상수는 보수적이지만 차원과 가정을 모두 드러낸다.

\[
B=\frac\gamma{1-\gamma},\quad W=2R_{max}/\sigma_0,
\quad C_w=R_{max}/\sigma_0+3R_{max}^3/\sigma_0^3,
\]

\[
C_v=B\{W/(2\sqrt{q_0})+C_w\},\quad
L_E=\sqrt{A_{max}}+\gamma\sqrt n,
\]

\[
C_A=\gamma+L_EB/(2\sqrt{q_0}),\quad
\lambda_0=(1-\gamma)\sqrt{q_0/S},
\]

\[
C_\Pi=2C_A/\lambda_0,\quad
C_u=2(C_v+C_\Pi)/c_0,
\]

\[
C_{deploy}=B\{2/\sqrt{q_0}+\tau_1/(2q_0)\},\qquad
\boxed{C_*=C_{deploy}+\tau_1 C_u.}
\]

그러면 실제 whitening ztrue에 대해

\[
\boxed{\|z_{true}-\widehat\tau u_P\|_2\le C_*\varepsilon.}
\]

**증명.** discounted occupancy resolvent는 동일한 stationary policy에 대해 ||μ(P,π)−μ(Phat,π)||₁≤Bε를 준다. 이는 πhat를 데이터로 선택해도 정책 전체에 균일한 결정적 bound다. reference q도 동일한 bound를 만족한다. 따라서

\[
z_{true}=D^{-1}\widehat D\widehat\tau u_{\widehat P}
+D^{-1}\{(\mu_{true}-\widehat\mu)-(q-\widehat q)\}.
\]

max_i|√qhat_i/√q_i−1|≤Bε/(2q0)이고 D⁻¹의 norm은 1/√q0 이하이다. 이로부터 Cdeploy를 얻는다.

proxy mean 차이는 Rmax Bε 이하, variance 차이는 3Rmax² Bε 이하이다. √q의 변화와 proxy 표준화의 변화를 각각 계산하면 ||vP−vhat||₂≤Cvε다. weighted column sum Σq_i=1을 사용하면 ||(E−Ehat)D||F≤γε이고, 나머지 Ehat(D−Dhat) 항을 더해 ||A−Ahat||op≤CAε를 얻는다.

A의 최소 singular value는 λ0 이상이다. 실제로 y의 최대 절댓값을 갖는 상태 s의 임의 valid action에서 |y_s−γ E[y_next]|≥(1−γ)||y||∞이며, q_i≥q0와 ||y||∞≥||y||₂/√S를 적용하면 된다. 따라서 full row rank가 유지된다.

kernel projector 차이에는 elementary bound ||Π−Πhat||op≤2||A−Ahat||op/λ0를 쓸 수 있다. 각 kernel의 벡터에 상대 모델 A를 적용하면 row-space projection norm이 model difference/λ0 이하이며, 두 cross-projection을 더하면 이 bound가 나온다. 같은 차원 projector의 더 날카로운 angle bound는 여기에서 필요하지 않다.

최소 norm c0를 가진 projected vectors를 단위화하면 ||uP−uhat||₂≤2(Cv+CΠ)ε/c0이다. 이를 실제 deployment 오차에 더하면 결론을 얻는다. □

## 3. True critical correlation에서의 quadratic 손실

ztrue=αuP+e라 쓰자. e∈K(P), e⊥uP이므로 vPᵀe=0이다. x=cα, y²=s²α²+||e||²이다. ε≤τ0/(2C*)이면

\[
\alpha\ge\tau_0/2>0,\quad \|e\|_2\le C_*\varepsilon.
\]

true critical ℓ=s(P)에서 exact identity는

\[
\boxed{F_s(z_{true})
=-\frac{c\|e\|_2^2}{\sqrt{s^2\alpha^2+\|e\|_2^2}+s\alpha}.}
\]

따라서

\[
\boxed{F_s(z_{true})\ge-
\frac{C_*^2}{s_0\tau_0}\varepsilon^2.}
\]

c≤1과 분모≥2sα≥s0τ0를 사용했다. 이 결과는 actual true occupancy를 평가하며, estimated occupancy를 true occupancy로 바꾸어 넣지 않았다.

고정 ℓ∈(0,1)를 갖는 모델족 전체에서 c(P)≡√(1−ℓ²)가 성립하면 위 critical target이 같은 알려진 ℓ이다. h>ℓ에서 a_h=hc−√(1−h²)ℓ>0이고 F_h가 whitening z에 1-Lipschitz이므로

\[
F_h(z_{true})\ge\tau_0 a_h-C_*\varepsilon.
\]

ε≤τ0 a_h/(2C*)를 추가하면 고정 양의 gain τ0a_h/2도 얻는다. 따라서 reference 또는 ray length→0으로 문제를 회피한 결론이 아니다.

uniform generative model-error bound가 ε=O(m⁻¹/²)이고 위 상수들이 목표 η와 무관한 조건에서만 이 기준이 **η-safety와 fixed positive gain의 충분 m=O(η⁻¹)**로 이어진다. 모델족의 critical calibration 가정, finite dimensions, sampling access, floor constants와 local error event를 모두 포함해야 한다. η-safe optimal full regret 근접성이나 matching lower bound는 이 기준으로 자동으로 나오지 않는다.

## 4. Critical scalar가 바뀌는 경우의 별도 일차 항

ℓ를 고정하고 true s(P)가 바뀌면, e=0인 완벽하게 정렬된 정책도

\[
F_\ell(\alpha u_P)
=\alpha\{\ell c(P)-\sqrt{1-\ell^2}s(P)\}
\]

를 갖는다. s(P0)=ℓ, c(P0)=√(1−ℓ²)일 때 해당 coefficient의 s-미분은 −1/c(P0)이다. 따라서 s(P)−ℓ=κ ε+o(ε), κ>0이면 손실이 −ακ ε/c(P0)+o(ε)로 **일차**다. s가 감소하는 방향에는 양의 안전 여유가 생긴다. critical scalar가 변한다고 언제나 음의 일차 손실이 생긴다는 주장은 아니다.

더 일반적으로 √(1−ℓ²)와 c(P)가 cbar>0 이상이면 계수 벡터 (r,−√(1−r²))의 r-미분 norm이 1/cbar 이하이므로

\[
\boxed{F_\ell(z_{true})\ge
-\frac{C_*^2}{s_0\tau_0}\varepsilon^2
-\frac{\tau_1+C_*\varepsilon}{\bar c}
|\ell-s(P)|.}
\]

즉 fixed critical scalar는 quadratic class의 충분조건이고, |ℓ−s(P)|=O(ε²) 같은 더 약한 calibration 조건도 가능하다. |ℓ−s(P)|=O(ε)이면 일반적으로 별도 linear term을 제거할 수 없다. 알려지지 않은 true critical value로 매번 ℓ를 바꾼 pointwise 계산을, 고정된 알려진 target의 학습 보장으로 표현해서는 안 된다.

## 5. 성립하지 않거나 별도 분석이 필요한 경계

- q0→0이면 whitening과 reference occupancy 추정의 상수가 발산한다. 본 기준은 support 손실이나 offline coverage 비용을 처리하지 않는다.
- σ0→0이면 Pearson proxy 표준화가 불안정하거나 정의되지 않는다.
- c0→0이면 projected axis의 단위화가 불안정하다. c=0 자체는 방향 정의가 없는 별도 퇴화 경우다.
- s0→0이면 critical cone curvature의 quadratic denominator가 사라진다. c=1, ℓ=0에서는 loss가 ||e||로 일차일 수 있다.
- α나 ray 길이가 0에 접근할 때, absolute e=O(ε)만으로 균일한 quadratic bound를 얻을 수 없다. 예를 들어 c=s=1/√2, α=||e||=ε이면 −F_s=(√3−1)ε/2다. 이는 **모든 shrinking-ray learner가 나쁘다는 뜻은 아니다**. 상대 방향 오차가 같이 줄면 더 나은 bound가 가능하며, reference z=0은 원래 안전하다. 정보가 필요한 고정 양의 gain 목표에는 τ0>0이 유용하다.
- γ→1에서는 discounted resolvent 상수가 발산한다. undiscounted average-reward 모델로 그대로 옮길 수 없다. γ=0은 transition이 occupancy에 영향을 주지 않는 별도 단순 경우다.
- 학습자가 출력한 nominal vector가 estimated flow를 만족하지 않으면 deployment bound의 μhat(P_hat,πhat) 등식이 성립하지 않는다. optimizer tolerance는 해당 residual 항으로 따로 더해야 한다.
- policy restrictions나 function approximation을 넣으면 projected ray의 feasibility를 다시 확인해야 한다. full occupancy polytope의 계산을 임의 neural policy class에 적용할 수 없다.
- 최대 ray facet나 true comparator optimum이 바뀌는 것은 safety criterion만으로 해결되지 않는다. full regret near-optimality에는 별도의 feasible-boundary와 benchmark 안정성 분석이 필요하다.

`perturbation_classification_checks.py/json`은 이 부등식을 finite known-model arithmetic으로 감사한다. 해당 모델 draw와 parameter grid는 환경 trajectory나 새 RL 학습 표본이 아니다.
