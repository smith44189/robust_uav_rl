# 회전하는 안전 방향의 실제 정책 배치: 독립 감사

2026-10-13 · 기존 η policy learning 실험 변경 없음 · 환경 표본 0

## 감사 결론

`orientation_geometry_exploration.md`의 2-state, 2-action family는 실제 양의 stochastic transition을 갖는다. uniform reference의 q=.25와 raw proxy는 θ와 무관하며, controllable alignment c와 critical correlation도 모두 1/√2이다. 정확한 q를 알아도 θ가 드러나지 않는다. 이는 q에서 미지 transition parameter를 역산할 수 있었던 앞선 3-state 반례와 다른 family다.

추정 occupancy를 행동 확률로 바꾸고 **실제 true model에 같은 정책을 배치한 occupancy**로 평가해도 방향 오차가 취소되지 않는다. 아래 증명은 이 실제 occupancy의 quadratic safety loss를 상·하한으로 제어한다. 이것은 특정 고정 ray-length 정책 구성의 결과다. 모든 가능한 학습자의 정보 하한, near-optimal full regret 보장, 일반 unknown MDP에 대한 η⁻¹ 최적률을 증명하지 않는다.

## 1. 좌표와 전이

e₀,g,b,k,n,m,v,e,Rθ는 원문 정의를 그대로 쓰며, Eθ=E₀Rθ이다. Rθ는 e₀와 v를 고정하고 e,k 평면을 회전시킨다. 따라서 Eθ의 row space는 span{e₀,Rθᵀn}, kernel은 span{Rθᵀm,Rθᵀk}이다. q=e₀/2가 고정되고 Eθq=(.1,.1)ᵀ이다.

각 E₀ row의 제곱 norm은 66/125<γ²이다. |θ|≤.1에서 ||Rθ−I||op=2|sin(θ/2)|≤|θ|이므로, transition 각 원소의 변화는 .1 이하이다. base transition은 [.2,.8]에 있어 전체 family는 [.1,.9]에 포함된다. transition column sum은 Eθ의 두 row 합이 (1−γ)ones라는 사실로 정확히 1이다.

fixed raw proxy w=2v는 q-mean 0, variance 1이다. Aθ=Eθ/2이므로 proxy normal과 tangent 성분의 norm이 각각 1/√2이다. q, w, c가 고정되어도 mθ=Rθᵀm은 실제로 회전한다.

## 2. nominal occupancy와 실제 occupancy의 차이

τ=.2, μhat=q+(τ/2)mhat로 두고, μhat의 각 상태 marginal로 나눠 πhat를 만든다. μhat 원소는 .15 이상이다. Δ=hatθ−θ라 하자. 같은 πhat를 true Pθ에 배치한 μtrue는 πhat의 true discounted state distribution에서 다시 계산해야 한다.

E₀m=E₀k=0이고 E₀v=E₀n/√2, E₀e=−E₀n/√2이므로

\[
E_\theta\widehat\mu-(1-\gamma)\rho
=\frac\tau4(1-\cos\Delta)E_0n.
\]

πhat 아래 true transition matrix를 T라 하면 marginal correction은 이 flow residual에 (I−γTᵀ)⁻¹를 곱한 것이다. stochastic T에 대해 inverse의 induced 1-norm은 1/(1−γ)=5 이하이다. 같은 πhat를 사용하므로 occupancy 1-norm 오차는 state-marginal 오차와 같다. ||E₀n||₁=2√305/25를 사용하면

\[
\|\mu_{true}-\widehat\mu\|_1
\le\frac{\tau\sqrt{305}}{10}(1-\cos\Delta),
\]

\[
\|z_{true}-\tau m_{hat}\|_2
\le\frac{\tau\sqrt{305}}5(1-\cos\Delta),\qquad z_{true}=2(\mu_{true}-q).
\]

따라서 actual deployment correction은 O(Δ²)이다. arbitrary P perturbation의 1차 occupancy 오차 상한을 적용하는 것보다 이 family의 정확한 flow residual이 더 강하다.

## 3. 오차가 실제 정책에서 취소되지 않는 이유

true kernel coordinates를 α=mθᵀztrue, β=kθᵀztrue라 두면 nominal 값은

\[
\alpha_{nom}=\frac\tau2(1+\cos\Delta),\qquad
\beta_{nom}=-\frac\tau{\sqrt2}\sin\Delta.
\]

actual correction은 위의 O(Δ²) bound를 만족하므로

\[
\alpha=\tau+O(\Delta^2),\qquad
\beta=-\frac\tau{\sqrt2}\Delta+O(\Delta^2).
\]

ℓ=c=1/√2에서 actual worst improvement는 안정적인 식으로

\[
F_\ell=-\frac{\beta^2}{\sqrt{\alpha^2+2\beta^2}+\alpha}
=-\frac\tau4\Delta^2+O(\Delta^3).
\]

τ=.2이므로 normalized leading coefficient는 **.05**, bounded .5+.2Z reward에서는 **.01**이다. 추정 occupancy만 계산한 coefficient가 아니다.

전체 |Δ|≤.2에 대해 √305<17.5, .707<1/√2<.708, sin(|Δ|)≥|Δ|(1−Δ²/6), 1−cosΔ≤Δ²/2를 사용하면

\[
.184\le\alpha\le.212,\qquad
.07|\Delta|\le|\beta|\le.212|\Delta|.
\]

따라서 모든 Δ≠0에서 실제 정책은 정확한 critical-safe ray와 어긋나며, 그 손실은

\[
\frac{.07^2}{.433}\Delta^2
\le-F_\ell\le\frac{.212^2}{2(.184)}\Delta^2<.123\Delta^2.
\]

분모 상한은 √(.212²+2(.212·.2)²)+.212<.433을 사용했다. 이 **구성한 정책의 두 방향 손실 상한**과 **모든 알고리즘의 minimax information lower bound**는 서로 다르다. 후자는 여기에서 얻지 않았다.

원문의 더 간단한 normalized loss≤τΔ²=.2Δ² 및 Fh≥τ/4=.05도 유효하다. Fh의 identity는

\[
F_h=\frac{h-\sqrt{1-h^2}}{\sqrt2}\alpha
-\sqrt{2(1-h^2)}(-F_\ell).
\]

원문의 α≥.918τ, |β|≤1.07τ|Δ|와 |Δ|≤.2를 대입하면 .05의 양의 gain이 보장된다. bounded reward에서는 gain≥.01이다. reference를 출력하거나 ray length를 0으로 보내 safety를 얻는 구성은 아니다.

## 4. contrast estimator와 충분 표본 상한의 검토

원문의 contrast identity kᵀPθ(1|·)=−√305 sinθ/(20√2)는 정확하다. K=20√2/√305, K²=160/61이다. 네 row마다 m개의 독립 Bernoulli(next1) 표본을 받고 ŝ=−Kkᵀphat를 계산한다.

각 개별 표본의 coefficient는 ±K/(2m)이다. 전체 4m개 표본의 range-square 합은 K²/m이므로 weighted Hoeffding는

\[
\Pr\{ |\widehat s-\sin\theta|>K\sqrt{\log(2/\delta)/(2m)}\}\le\delta
\]

를 준다. 네 row에 추가 union factor를 넣을 필요가 없다. clip 후 arcsin의 Lipschitz 상수 1/cos(.1)와 loss≤τΔ²를 결합한 원문의 고정 m sufficient formula가 유효하다. 전이 표본 독립성이 필요하고 adaptive checkpoints에는 δ allocation이나 confidence sequence가 별도로 필요하다.

이 family와 **fixed positive gain** 목표에서 η⁻¹ sufficient upper bound를 얻는다. 앞선 unknown-p 3-state family의 **near-optimal η-safe regret** 목표와 다르므로 동일한 문제의 η⁻²를 η⁻¹로 개선했다고 표현할 수 없다. matching lower bound와 일반화 여부는 미해결이다.

## 수치 검증

`orientation_independent_audit.py`는 source learner를 import하지 않고 transition validity, q와 proxy geometry, policy conversion, true occupancy, residual exact formula, quadratic 상·하한 및 실제 derivative를 검사한다. p·θ·hatθ grid는 알려진 family의 모집단 계산이며 환경 표본 0개다. 이는 원문에 있는 독립표본 learner를 실행한 실험이 아니다.
