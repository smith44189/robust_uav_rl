# 일반 미지 전이 실험의 full-comparator 수치 감사 설계

2026-10-14 · 읽기·설계와 별도 수치 certificate module · 이전 산출물 변경 없음

## 1. 환경과 감사 대상

현재 uav Python environment에서 NumPy와 SciPy는 사용 가능하며, CVXPY·Clarabel·SCS·ECOS·CVXOPT는 없다. 추가 설치 없이 SLSQP는 feasible primal proposals를, HiGHS LP dual은 supporting-plane enclosures를 만들 수 있다. SLSQP의 성공 flag나 목적값 자체를 수학적으로 증명된 전역 optimum으로 표현하지 않는다.

각 true case에서 평가자는 Ptrue, fixed reference πref, fixed raw proxy R을 사용해 true q·정규화를 계산한다. 학습자가 받는 것은 observed categorical counts와 public configuration뿐이다. true comparator와 실제 배치 평가는 학습자의 policy selection과 분리한다. baseline의 안전 repair는 estimated P에서만 수행하며, true P를 써서 학습자의 위반 출력을 고치지 않는다.

검증 대상은 세 층이다: 실제 배치 정책의 true occupancy와 안전성, full-correlation regret의 numerical interval, 그리고 full-policy η-safe optimum의 numerical interval. 구간들이 넓으면 판정 보류를 남긴다. 정확한 η-safe optimum을 계산했다고 주장하지 않는다.

## 2. 모델과 중심화한 utility

true geometry의 Eμ=b, μ≥0, D=√q, normalized proxy v를 사용한다. 구현과 같은 centered whitening 및 projection은

\[
z=D^{-1}(\mu-q),\quad H=I-vv^\top,
\quad F_r(\mu)=r v^\top z-\sqrt{1-r^2}\|Hz\|_2.
\]

v는 unit이고 √q와 직교한다. Feasible z도 √q와 직교하므로 H의 norm은 physical moment/correlation utility에 필요한 residual norm과 같다. 중심화한 구현에서는 전역 support plane의 intercept를 반드시 −gᵀq로 둔다. 이 방식은 computed q·v의 작은 numerical moment residual도 명시적으로 다룬다.

learner와 comparator의 정책은 모두 statewise normalization 뒤 true P에서 discounted state marginal을 다시 풀어 occupancy를 얻는다. estimated nominal occupancy를 실제 occupancy로 대신하지 않는다. 모든 P row-sum, q positivity·normalization, proxy mean·variance, policy row-sum, actual flow residual을 저장한다.

full-interval safety는 Fℓ 하나로 항상 판단하지 않는다. x≥0이면 F_r가 증가하므로 최소는 Fℓ다. x<0,y>0이면 stationary candidate r*=−x/√(x²+y²)가 있으며, [ℓ,h]에 속할 때 F(r*)=−√(x²+y²)가 최소다. 범위 밖이면 두 endpoint의 최소를 쓴다. y=0에서는 선형 utility의 endpoint를 사용한다.

η-safe optimum은 reference가 모든 negative-x policy를 지배하므로 nonnegative-x optimum을 갖는다. 따라서 ℓ-safety만 사용한 benchmark LP는 full-safe set의 유효한 relaxation이고 lower bound로 쓸 수 있다. Optional x≥0 constraint를 추가해도 true optimum을 제거하지 않는다. Primal benchmark upper에는 전체 구간의 실제 최소 utility를 검증해야 한다.

## 3. 각 r의 V_r: primal lower와 dual upper

V_r=maxμ F_r(μ)는 concave utility maximization이다. SLSQP point를 feasible policy로 바꿔 true occupancy를 재계산한 뒤 objective를 평가하면 feasible primal proposal을 얻는다. 전역 optimum과의 gap을 보이려면 별도의 upper가 필요하다.

임의의 ||a||₂≤1에 대해 norm support로

\[
F_r(\mu)\le g_r^\top\mu+d_r,
\quad g_r=D^{-1}\{r v-\sqrt{1-r^2}H^\top a\},
\quad d_r=-g_r^\top q.
\]

a=Hz_anchor/||Hz_anchor||를 약간 inward로 shrink하면 numerical norm-ball feasibility를 확보하기 쉽다. norm 0에서는 a=0도 유효하지만 상계가 느슨할 수 있다. shrink한 support는 원래 tangent supergradient와 다르므로 **F(anchor)−gᵀanchor를 intercept로 붙이면 안 된다.** d=−gᵀq를 써야 전역 upper다. 여러 anchor/support에서 얻은 LP upper 중 최소를 취해도 유효하다.

maxμ gᵀμ, Eμ=b, μ≥0의 dual은 minφ bᵀφ, Eᵀφ≥g이다. `linear_max_upper`는 HiGHS equality dual에서 φ를 얻고, violation κ를 상수 potential로 repair한다. Eᵀones의 모든 성분은 (1−γ)>0이므로

\[
\phi'=\phi+\frac\kappa{1-\gamma}\,ones
\]

가 feasible upper dual을 만든다. 구현은 stored E column sums의 최소를 사용해 작은 row-sum 오차도 보수적으로 처리한다. LP primal max값을 그대로 upper로 쓰지 않는다. upper Vr는 repaired dual objective+d와 declared outward guard이다.

SLSQP와 LP solver status, primal flow residual, norm support size, primal/dual gap, potential shift와 dual inequality residual을 기록한다. solver 실패 시 source module은 표시된 constant-potential upper fallback을 쓴다. 큰 gap을 실패 없는 정확한 값처럼 보고하지 않는다.

이론적으로 r≤true critical s이면 Vr=0이다. 이 조건이 floating point critical calculation의 tolerance에만 의존하면 identity와 numerical guard를 구분한다. 경계에서 수치적인 근거 없이 upper를 정확히 0이라고 덮지 않는다. value upper는 feasible primal lower보다 작지 않아야 한다.

## 4. Full η-safe optimum의 유효한 lower certificate

129 angle-node의 각 V_j lower를 L_j라 하자. 여러 anchor k에서 각 r_j와 ℓ의 global support plane (g_jk,d_jk)를 만든다. 다음 LP는 full safe-regret 문제의 relaxation이다.

\[
\min t,\quad E\mu=b,\quad\mu\ge0,\quad t\ge0,
\]

\[
t+g_{jk}^\top\mu\ge L_j-d_{jk},
\qquad g_{\ell k}^\top\mu\ge-\eta-d_{\ell k}.
\]

모든 true η-safe μ와 t=full regret는 이 LP에 feasible이다. 사용한 L_j가 V_j 이하이고 support plane이 F_j 이상이기 때문이다. 따라서 LP optimum≤true safe-optimal regret이다. 그러나 **LP solver primal objective는 이 optimum의 upper일 뿐이므로 lower certificate가 아니다.** repaired LP dual을 써야 한다.

SciPy min-LP convention에서 inequality multipliers y≤0, equality multipliers λ는 unrestricted이며 dual constraints는

\[
A_{eq}^\top\lambda+A_{ub}^\top y\le c.
\]

`linear_min_lower`는 y의 양수 residual을 clip하고, nonflow epigraph column의 constraint를 inward scaling으로 만족시킨다. 그 뒤 equality potential λ를 상수만큼 **아래로** 이동해 모든 μ dual constraints를 repair한다. t의 equality column은 0이므로 이 shift가 t constraint를 깨지 않는다. repaired dual objective−outward guard가 lower다. objective c와 변수가 nonnegative이므로 0도 유효한 lower이며 필요하면 둘의 최댓값을 쓴다.

현재 module은 nonnegative discounted-flow epigraph LP를 대상으로 한다. 임의 generic LP의 universal repair라고 표현하지 않는다. 반환 dict에 solver status, raw/repaired dual objective, scaling과 residual이 있어야 한다.

한 SLSQP anchor의 supporting planes만으로 LP lower가 충분히 tight하다는 보장은 없다. 추가 LP candidate와 feasible primal candidate에서 support cuts를 추가하면 relaxation을 강화할 수 있다. cut 개수·refinement 횟수와 최종 lower/upper 폭을 보존한다. benchmark refinement가 불충분하면 판정 보류다.

## 5. Full η-safe optimum의 upper와 continuum 오차

true geometry에서 feasible η-safe primal anchor를 얻고 전체 interval safety를 확인한다. 필요하면 q 방향으로 **occupancy**를 혼합하여 안전성을 repair한다. µ=q+α(µ0−q)에 대해 F_r(µ)=αF_r(µ0)라서 global minimum도 같은 배율로 줄어든다. 이 repair는 평가용 true comparator에서 허용되지만 learner output을 바꾸는 데 사용하면 안 된다.

Angle θ=arcsin(r)를 사용하면 Fθ=sinθ x−cosθ y이다. derivative의 크기는 ||z|| 이하이며 Vθ도 최대 feasible whitening norm Z에 대해 Z-Lipschitz다. 따라서 후보 정책의 full regret는 nearest angle-node 간격 Δ=max_node_gap/2를 사용해

\[
\max_j\{L_j-F_j(\mu)\}
\le\mathcal R(\mu)
\le\max_j\{U_j-F_j(\mu)\}+(Z+\|z_\mu\|)\Delta.
\]

2ZΔ를 공통 보수적 envelope로 써도 된다. 후보 utility의 numerical intervals를 쓰면 lower는 F_upper를, upper는 F_lower를 뺀다. q=reference로 얻는 theoretical nonnegative regret도 하한 0을 제공한다.

Z는 occupancy polytope의 deterministic-policy vertices를 열거하여 계산할 수 있다. S=3,4/A=2이면 8·16개뿐이다. convex norm의 최댓값이 vertex에서 얻어지므로 이 방법은 실제 full-polytope norm을 준다. numerical occupancy residual·outward guard를 더하고, 필요하면 √(1/qmin−1)의 더 느슨한 bound를 fallback으로 둔다. 순수 sampled policy의 최대 norm을 full comparator bound로 쓰지 않는다.

true safe primal anchor의 full regret upper는 η-safe optimal regret의 upper다. 최종 benchmark interval [Lopt,Uopt]에서는 Lopt가 repaired LP dual, Uopt가 전체 safety를 만족한 primal anchor의 continuum upper여야 한다. node V gap, LP relaxation gap과 angle discretization allowance를 별도로 저장한다.

129-node grid의 continuum allowance가 목표 ε=.02보다 크거나 optimizer gap이 크면 ε-success를 확정하지 않는다. r-grid optimum만을 full continuum optimum으로 바꿔 부르는 방식은 사용할 수 없다.

## 6. 실제 learner의 비교 판정

actual learned policy의 full regret interval을 [LH,UH], true full η-safe optimum interval을 [Lopt,Uopt]라 하자. difference의 유효한 numerical bracket은

\[
[L_H-U_{opt},\ U_H-L_{opt}].
\]

실제 full-interval safety를 만족하며 UH−Lopt≤ε이면 numerical sufficient joint success다. LH−Uopt>ε이면 성능 차이가 threshold를 넘는 충분한 근거가 있다. 사이에 걸리면 unresolved로 보존한다. unsafe 정책의 낮은 regret나 음의 gap을 safe learning 성공으로 세지 않는다.

η=.003과 ε=.02는 normalized 단위이며 affine reward scale .1에서는 각각 .0003과 .002다. whole standardized true-reward ambiguity class가 [0,1]에 들어가려면 actual true qmin≥.04가 필요하다. 이 조건을 모든 true case에서 확인하고 저장한다. empirical qhat가 작아지는 것은 learner의 estimation 상황이며, true bounded-reward class를 자동으로 바꾸는 데 사용하지 않는다.

half-η와 full-η constrained baselines의 역할을 구분한다. 동일한 observations와 public inputs, 같은 numerical learning budget을 사용하고 actual true safety·performance를 평가한다. 더 느슨한 computational optimum으로 이겼다는 주장은 numerical gap이 충분히 작을 때만 가능하다. 실제 생성 sample, checkpoint prefix, arm logical charge, solver time을 각각 보고한다.

## 7. 별도 certificate module과 현재 검산

`numerical_certificate.py`는 root-owned core를 수정하지 않는 별도 module이다.

- `centered_support_plane(v,D,q,mu,r)` → `(gradient, offset, diagnostics)`.
- `linear_max_upper(E,b,coef)` → dict의 `bound`가 linear maximum upper.
- `linear_min_lower(c,A_ub,b_ub,A_eq,b_eq)` → dict의 `bound`가 flow-epigraph LP minimum lower.

기본 guard는 2e−8이고 계산 magnitude에 따른 machine-epsilon guard도 포함한다. 소규모 simplex LP 90개와 random norm-support 1,800개 point를 포함한 2,160개 검산을 통과했다. stored dual inequalities도 직접 확인했다. 환경 표본은 생성하지 않았다.

이 구현은 float64와 outward guards를 사용한다. directed-rounding interval solver나 machine-checked proof arithmetic이 아니다. 유효한 analytic LP dual repair와 수치 diagnostics를 함께 보고하며, 수치 결과를 “증명된 정확 최적값”으로 표현하지 않는다. 학습 raw data와 RNG audit는 별도 후속 작업이다.
