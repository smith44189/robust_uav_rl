# 고정된 q와 c, 회전하는 safe 방향: 실제 unknown-P MDP 구성

2026-10-13 · 별도 탐색적 정리 · 이전 frozen 산출물 변경 없음

## 결론과 범위

아래의 실제 2-state, 2-action MDP family는 reference occupancy q와 proxy alignment c를 정확히 유지하면서 임계 safe 방향만 회전시킨다. 추정 occupancy를 정책으로 바꾸고 **실제 미지 전이에서 다시 계산한 occupancy**까지 분석하면, η-safety 손실은 parameter error의 제곱으로 제어된다. reference를 출력해 문제를 회피하지 못하도록 고정된 positive high-trust improvement도 함께 보장한다.

구체적으로 known family의 θ∈[−.1,.1]를 학습할 때, normalized 목표 F_ℓ≥−η 및 F_h≥.05는 총 O(η⁻¹log(1/δ)) generative samples로 달성할 수 있다. 이는 아래의 명시적 충분조건이다. **Minimax optimality, matching lower bound, ε-near-optimal full regret, 일반 unknown MDP의 보장은 주장하지 않는다.** 앞선 η-safe optimum 학습의 η⁻²ε⁻² 결과와 목표·모델 class가 다르므로 더 좋은 알고리즘의 직접 비교로 읽으면 안 된다.

## 1. 정규화된 직교 좌표와 양의 전이

γ=4/5, 초기 분포 ρ=(1/2,1/2), reference policy는 각 상태에서 uniform이다. 네 state-action 좌표의 base next-state-1 확률은

\[
P_0(1\mid s,a)=(1/5,2/5,3/5,4/5).
\]

state indicator matrix를 C, flow matrix를 E0=C−γP0ᵀ라 하면

\[
E_0=\begin{pmatrix}.36&.52&-.32&-.16\\-.16&-.32&.52&.36\end{pmatrix},
\quad q=(1/4,1/4,1/4,1/4),\quad E_0q=(.1,.1)^\top.
\]

다음 네 벡터는 정규직교 기저이다.

\[
e_0=(1,1,1,1)/2,\quad g=(1,1,-1,-1)/2,
\quad b=(1,-1,1,-1)/2,\quad k=(1,-1,-1,1)/2.
\]

또한

\[
n=(-17g+4b)/\sqrt{305},\quad m=(4g+17b)/\sqrt{305},
\quad v=(n+m)/\sqrt2,\quad e=(m-n)/\sqrt2.
\]

E0의 row space는 span{e0,n}, kernel은 span{m,k}이다. 고정 raw proxy를

\[
w=2v=(8,-34,34,-8)/\sqrt{610}
\]

로 두면 q-mean 0, q-variance 1이다. e,k 평면만 회전하는 orthogonal matrix

\[
R_\theta=I+(\cos\theta-1)(ee^\top+kk^\top)
+\sin\theta(ke^\top-ek^\top)
\]

를 정의한다. Rθ는 e0와 v를 고정한다. 이제

\[
E_\theta=E_0R_\theta,\qquad
P_\theta^\top=(C-E_\theta)/\gamma.
\]

모든 column sum은 stochastic transition의 조건을 만족한다. Rθq=q이므로 Eθq=(1−γ)ρ이며, 알려진 uniform reference policy의 occupancy는 모든 θ에서 같은 q다.

각 row의 E0 norm squared는 66/125<γ²이다. 따라서 |θ|≤.1에서 각 전이 원소의 변화는

\[
|(P_\theta-P_0)_{sa,s'}|
\le\|E_{0,s'}\|_2\|R_\theta-I\|_{op}/\gamma
\le|\theta|\le.1.
\]

base 모든 전이가 [.2,.8]에 있으므로 실제 family의 모든 전이는 [.1,.9]에 있다. 이것은 arbitrary flow subspace만 회전시킨 장식적 예가 아니라 양의 전이를 가진 실제 MDP이다.

## 2. 고정 임계값과 움직이는 정책 방향

normal과 kernel basis를

\[
n_\theta=R_\theta^\top n,
\quad u_\theta=R_\theta^\top m
=\{v+\cos\theta e-\sin\theta k\}/\sqrt2,
\quad k_\theta=R_\theta^\top k
\]

라 두자. q가 uniform이므로 whitening은 z=2(μ−q)이다. projection은

\[
\operatorname{Proj}_{\ker E_\theta}v=u_\theta/\sqrt2.
\]

따라서 c=1/√2와 임계 상관 ℓ=√(1−c²)=1/√2는 모든 θ에서 같다. h=.9를 고정한다. 알려진 q 또는 c로 θ를 역산할 수 없다. 반면 uθ는 실제로 움직이며 uθ′=−kθ/√2다.

정책 제안의 ray 길이를 τ=1/5로 고정한다. 임의의 추정값 θhat∈[−.1,.1]에 대해

\[
\widehat\mu=q+(\tau/2)u_{\widehat\theta},\qquad
\widehat\pi(a\mid s)=\widehat\mu_{sa}/\sum_b\widehat\mu_{sb}.
\]

모든 μhat 원소는 .15 이상이므로 정책이 잘 정의된다. 이 μhat는 추정 모델 Pθhat의 flow를 만족한다. 실제 성능 평가에서는 **같은 πhat를 Pθ에 배치하여 계산한 μtrue**를 사용한다.

## 3. 실제 배치 occupancy 오차가 2차인 이유

Δ=θhat−θ라 하면 정확한 flow residual은

\[
\boxed{E_\theta\widehat\mu-(1-\gamma)\rho
=\frac\tau4(1-\cos\Delta)E_0n.}
\]

이는 E0m=E0k=0과 E0v=E0n/√2, E0e=−E0n/√2에서 바로 나온다. 즉 임의의 model-error Lipschitz bound를 쓰기 전에 이 family에서는 residual 자체가 2차다.

πhat 아래 state transition matrix를 T라 하고 μhat의 state marginal을 dhat라 하면 residual은 (I−γTᵀ)dhat−(1−γ)ρ이다. 실제 marginal과의 차이는 discounted resolvent로 계산할 수 있다. ||(I−γTᵀ)⁻¹||₁≤1/(1−γ)=5이고 ||E0n||₁=2√305/25이므로

\[
\|\mu_{true}-\widehat\mu\|_1
\le\frac{\tau\sqrt{305}}{10}(1-\cos\Delta).
\]

따라서 ztrue=2(μtrue−q)에 대해

\[
\boxed{\|z_{true}-\tau u_{\widehat\theta}\|_2
\le\frac{\tau\sqrt{305}}5(1-\cos\Delta).}
\]

실제 flow가 맞으므로 ztrue∈ker Eθ이다. α=uθᵀztrue, β=kθᵀztrue라 쓰면 ztrue=αuθ+βkθ이며

\[
\alpha\ge\tau\{1-(1/2+\sqrt{305}/5)(1-\cos\Delta)\},
\]

\[
|\beta|\le\tau\{|\sin\Delta|/\sqrt2+(\sqrt{305}/5)(1-\cos\Delta)\}.
\]

전체 parameter 범위에서 |Δ|≤.2이다. 1−cosΔ≤Δ²/2, √305<18, 1/√2<.71을 사용하면

\[
\alpha\ge .918\tau>0,\qquad |\beta|\le1.07\tau|\Delta|.
\]

## 4. 실제 η-safety와 고정 양의 개선

true kernel 안에서 x=cα이고 y²=(1−c²)α²+β²이다. 임계점 ℓ=c=1/√2에서

\[
F_{\ell,\theta}(\widehat\pi)
=-\frac{c\beta^2}{\sqrt{(1-c^2)\alpha^2+\beta^2}+\sqrt{1-c^2}\alpha}.
\]

앞의 α,β bound로

\[
0\le-F_{\ell,\theta}(\widehat\pi)
\le\frac{\beta^2}{2\alpha}
\le\frac{1.07^2}{2(.918)}\tau\Delta^2
\le\boxed{\tau\Delta^2}.
\]

ℓ 이상 상관에서 값은 증가하므로 이 bound는 전체 r∈[ℓ,h]에 대한 η-safety를 제어한다. 또한 a_h=(h−√(1−h²))/√2>.32이고

\[
F_{h,\theta}(\widehat\pi)
=a_h\alpha-\sqrt{.38}\,[-F_{\ell,\theta}(\widehat\pi)]
\ge\tau\{.918(.32)-.62(.04)\}>
\boxed{\tau/4=.05}.
\]

이 positive gain은 θhat를 같은 구간에 clip한 모든 출력에 성립한다. 따라서 reference u=0 또는 점점 0으로 축소되는 정책을 이용한 자명한 safety 달성이 아니다. 반대로 full-policy regret optimum과의 ε 근접성을 증명한 것도 아니다.

더 정확한 국소 해석도 가능하다. μhat의 true flow residual이 O(Δ²)이므로 실제 z의 1차 변화는 추정 ray의 1차 변화와 같다. 따라서

\[
\beta=-\tau\Delta/\sqrt2+O(\Delta^2),\quad
\alpha=\tau+O(\Delta^2),\quad
F_\ell=-\frac\tau4\Delta^2+O(\Delta^3).
\]

τ=.2이면 leading loss coefficient는 .05다. 즉 수치에서 2차로 보인다는 주장보다 강하게, 실제 정책의 비퇴화한 2차 손실을 식으로 확인한다.

## 5. 유한 표본 sufficient learner

각 네 transition row에서 독립 Bernoulli(next-state-1) 표본 m개씩 관측하여 row mean vector phat를 만든다. 다음 identity는 family 구성에서 정확하다.

\[
k^\top P_\theta(1\mid\cdot)
=-\frac{\sqrt{305}}{20\sqrt2}\sin\theta.
\]

K=20√2/√305, 즉 K²=160/61이라 하고 shat=−K kᵀphat를 계산한다. shat를 [−sin(.1),sin(.1)]로 clip한 뒤 arcsin을 취해 θhat를 얻는다. 학습에 참 θ, 참 P, 참 occupancy를 넣지 않는다. 고정된 q가 공개되어도 θ에 관한 추가 정보가 없다.

네 row의 독립 표본과 |k_j|=1/2에 weighted Hoeffding를 적용하면, 확률 1−δ 이상으로

\[
|\widehat s-\sin\theta|\le
K\sqrt{\frac{\log(2/\delta)}{2m}},\qquad
|\widehat\theta-\theta|\le
\frac K{\cos(.1)}\sqrt{\frac{\log(2/\delta)}{2m}}.
\]

clip은 참 sinθ까지의 거리를 늘리지 않고, 이 구간의 arcsin 기울기는 1/cos(.1) 이하이다. 따라서

\[
\boxed{m\ge\left\lceil
\frac{\tau K^2\log(2/\delta)}{2\eta\cos^2(.1)}
\right\rceil,\quad N=4m}
\]

이면 F_ℓ≥−η와 F_h≥.05를 확률 1−δ 이상으로 함께 만족한다. 이는 **고정 표본 수**의 충분조건이며 adaptive stopping이나 matching lower bound는 포함하지 않는다. 지금 문서의 검산은 실제 rollout sampling을 수행하지 않았다.

q=.25에서 normalized true reward Z는 |Z_i|≤2이므로 R_real=.5+.2Z는 [0,1]에 있다. 이 bounded-reward 단위에서는 목표 F_h≥.01, η_real-safety이며 위 sample formula의 τ를 .2τ로 바꾸면 된다. 분산과 평균이 고정된 correlated reward class의 bounded realization이라는 점을 유지한다.

## 6. 연구 의미의 한계와 다음 비교

확보한 것은 fixed q와 fixed critical alignment를 가진 실제 unknown-P class, 실제 정책 deployment의 quadratic 안전 손실, 그리고 fixed positive gain 목표의 유한 표본 상한이다. 희귀 action이나 q 추정 오차로 얻는 현상도 아니며, 추정 모델의 가상 occupancy만 평가한 결과도 아니다.

이 모델 class는 critical scalar의 normal 방향 불확실성을 제거한다. 따라서 앞선 일반적인 Slater sensitivity hard pair를 포함하지 않는다. 목표도 near-optimal η-safe regret에서 fixed high-trust gain으로 바뀌었다. 결과를 같은 문제에서 η⁻²를 η⁻¹로 개선했다고 표현하면 잘못이다. Quadratic geometry와 평균 추정에 의한 이 상한 자체가 새로운 일반 통계 원리는 아니다.

다음 기여 판정은 이 제한이 언제 성립하는지에 대한 구조적 조건과 실제 policy-space의 정보 하한이어야 한다. 서로 다른 θ의 safe occupancy ray만 비교하면 부족하다. 동일한 정책도 서로 다른 P에서 다른 occupancy를 만들기 때문에, matching lower bound는 **각 모델에서 실제 배치한 정책들의 성공 집합**을 분리해야 한다. Full regret near-optimality까지 확장하려면 benchmark와 radius/facet 제약을 별도로 분석해야 한다.
