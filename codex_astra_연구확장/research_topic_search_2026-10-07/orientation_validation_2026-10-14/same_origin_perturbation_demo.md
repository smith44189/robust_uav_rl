# 같은 기준 모델에서 normal·orientation 섭동의 독립 비교

2026-10-14 · 모집단 수식만 사용 · 환경 표본 0

## 같은 정보를 가진 두 실제 MDP family

이 비교는 2026-10-13의 같은 2S2A base E0, γ=.8, 초기 분포 (.5,.5), uniform reference, q=.25, raw proxy 2v에서 출발한다. 두 family에서 q와 raw proxy가 모두 고정되어 있어 q knowledge나 proxy normalization을 바꾼 비교가 아니다. 동일한 base nominal occupancy q+(τ/2)m, τ=.2에서 만든 같은 π0를 true transition에 배치한다.

orientation family는 기존처럼 e=(m−n)/√2와 k를 회전시키고 v를 고정한다. normal family는 n,m을 회전시키고 e0,k를 고정한다.

\[
R_\lambda^{normal}=I+(\cos\lambda-1)(nn^\top+mm^\top)
+\sin\lambda(mn^\top-nm^\top).
\]

각 E=E0R, Pᵀ=(C−E)/γ는 stochastic transition이고 |parameter|≤.1이면 양의 전이이다. 두 rotation이 e0를 고정하므로 reference q도 같다. 이것은 abstract subspace만 바꾼 예가 아니다.

## Normal variation의 일차 손실

normal family의 true projected axis는 mλ=Rλᵀm=sinλ n+cosλ m이며

\[
c_\lambda=(\cos\lambda+\sin\lambda)/\sqrt2,
\quad s_\lambda=(\cos\lambda-\sin\lambda)/\sqrt2.
\]

상관 하한을 base 값 ℓ=1/√2로 고정하면 perfect true-axis utility의 coefficient는

\[
\ell c_\lambda-\sqrt{1-\ell^2}s_\lambda=\sin\lambda.
\]

실제로 배치한 고정 π0의 true whitening도 αλmλ+βλk로 표현된다. λ=0에서 α0=τ, β0=0이고 occupancy는 P에 대해 smooth이므로 αλ=τ+O(λ), βλ=O(λ)이다. 따라서 actual utility는

\[
F_\ell(\pi_0;P_\lambda)
=\alpha_\lambda\sin\lambda
-\sqrt{1-\ell^2}\{
\sqrt{s_\lambda^2\alpha_\lambda^2+\beta_\lambda^2}-s_\lambda\alpha_\lambda\}
=\tau\lambda+O(\lambda^2).
\]

negative λ에서는 normalized loss가 τ|λ|=.2|λ|의 leading term을 갖는다. [0,1] reward 변환에서는 .04|λ|다. 이는 nominal occupancy를 true occupancy로 대체한 계산이 아니다.

반대로 orientation family에 같은 π0를 배치하면 true c=s=ℓ가 유지되어 normalized loss가 τθ²/4=.05θ²의 leading term을 갖는다. bounded leading coefficient는 .01이다. 실제 transition row-L1 error도 각 parameter의 일차이므로 분류는 input model error로 표현해도 동일하다.

## 해석의 범위

같은 원점·reference·raw proxy·q knowledge·배치 정책을 사용해도 critical scalar가 움직이는 섭동과 critical scalar를 유지한 방향 섭동은 안전 손실 차수가 다르다. 이 fixture는 문제별 curvature를 보여주는 모집단 비교다. 두 family 전체에 대한 matching statistical lower bound, 일반 RL 알고리즘 비교, 또는 임의 모델족의 rate 개선을 주장하지 않는다. positive normal parameter는 strict safety margin을 만들 수 있으며, normal variation이 언제나 unsafe인 것은 아니다.

`same_origin_perturbation_demo.json`에는 true P에서 다시 계산한 occupancy, critical scalar, model-error metric과 utility가 저장되어 있다. 이 값들은 학습자 입력이나 새 environment sample이 아니다.
