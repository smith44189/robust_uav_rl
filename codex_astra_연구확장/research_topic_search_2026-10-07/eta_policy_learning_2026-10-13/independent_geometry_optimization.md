# η-safe policy learning의 독립 기하·최적화 감사

2026-10-13 · 기존 research_reset 결과 변경 없음 · 환경 표본 0

## 범위와 결론

고정된 3-state family, γ=.8, p∈[.4,.6], ℓ=√(3/8), h=.9를 다룬다. 정책은 absorbing state 1에서 action +를 확률 (1+u)/2로 선택하며 u∈[0,1]이다. 음의 u는 reference u=0에 모든 허용 r에서 지배되므로 이 제한은 최적 정책을 제거하지 않는다. 정확한 q는 학습자의 입력이 아니다. 각 후보 p에 대응하는 q와 정규화 보상을 알려진 family 식에서 계산한다.

이 family에서는 모든 r∈[ℓ,h]에 대해 F_r(p,1)가 p의 엄격한 증가 함수다. 따라서 confidence interval 전체의 η-safety와 robust regret 최적화는 **두 모델 끝점의 닫힌 수식**으로 정확히 계산할 수 있다. 일반 unknown MDP의 confidence set에는 이 결론을 확장하지 않는다.

아래 상수는 관측 결과를 보고 조정하지 않았다. 도함수의 유리수 상계만으로 **normalized L=1.04**, [0,1] true-reward 변환에서는 **L=.208**이 유효하다. 기존 normalized L=5.2도 유효하지만 더 보수적이다. 수치 grid의 최대 기울기를 증명 상수로 쓰지 않았다.

## 1. 도함수에 대한 명시적 상계

γ=4/5이고 D(p)=1−γ(1−p)²라 하자. 이전 family의 exact geometry는

\[
x(p)=\frac{\sqrt\gamma\,p}{\sqrt{D(p)}},\qquad
y(p)=\sqrt{\gamma p-x(p)^2},
\]

\[
f_r(p):=F_r(p,1)=r x(p)-\sqrt{1-r^2}y(p).
\]

도함수는

\[
x'(p)=\frac{\sqrt\gamma(1-\gamma+\gamma p)}{D(p)^{3/2}}>0,
\qquad y'(p)=\frac{\gamma-2x(p)x'(p)}{2y(p)}.
\]

D∈[89/125,109/125]이고 1−γ+γp∈[13/25,17/25]이므로

\[
0.5711808 < m_x\le x'(p)\le M_x<1.0123576,
\]

여기서 정확한 제곱 상수는 m_x²=422500/1295029, M_x²=722500/704969이다.

t(p)=x(p)x'(p)=γp(1−γ+γp)/D(p)²라 두면 t는 증가한다. t'의 부호를 정하는 분자는, 양의 γ를 제외하고,

\[
(1/5+8p/5)D(p)-2(p/5+4p^2/5)D'(p)
=1/25+12p^2/25+32p^3/25>0.
\]

따라서 t∈[2600/7921,5100/11881]이며

\[
|\gamma-2t|\le5684/39605<.1435173.
\]

또한

\[
y^2=\frac{\gamma p(1-p)(1-\gamma+\gamma p)}{D(p)}
\ge(4/5)(6/25)(13/25)=312/3125.
\]

분자는 p(1−p)≥6/25, 1−γ+γp≥13/25를 사용하고, 분모는 D≤1을 사용했다. 그러므로

\[
|y'|\le M_y:=\frac{5684/39605}{2\sqrt{312/3125}}<.2271025.
\]

유리수 제곱을 비교하면 M_x²+M_y²<(26/25)²이다. 계수 벡터 (r,√(1−r²))의 길이가 1이므로

\[
|f_r'(p)|\le\sqrt{M_x^2+M_y^2}<1.04.
\]

u∈[0,1]에서는 F_r(p,u)=u f_r(p)이므로 같은 L이 정책 전체에 균일하게 성립한다. V_r(p)=[f_r(p)]₊도 L-Lipschitz이고 endpoint regret H_p(u)는 2L-Lipschitz다.

## 2. 모델 p에 대한 단조성

r≥ℓ에서 r는 증가하고 √(1−r²)는 감소한다. 따라서

\[
f_r'(p)\ge \ell m_x-\sqrt{1-\ell^2}M_y>.1702>0.
\]

이 마지막 양수 비교도 유리수 제곱으로 확인된다: (3/8)m_x²>(5/8)M_y². 따라서 f_ℓ와 f_h를 포함한 전체 허용 r의 함수가 증가한다. 특히 f_ℓ(.5)=0이고 f_h(p)>0이다. 후자는 f_h(.4)>0과 단조성으로 확인된다.

## 3. confidence interval의 정확한 robust 최적 정책

I=[a,b]⊂[.4,.6]가 비어 있지 않다고 하자. d=[−f_ℓ(a)]₊, B=f_h(b)>0라 쓰면

\[
\inf_{p'\in I}F_{\ell,p'}(u)=u f_\ell(a).
\]

따라서 d u≤η는 interval 전체 η-safety와 정확히 같다. η>0이고 η는 normalized improvement 단위로 쓰며, bounded reward에서는 함수와 η를 같이 .2배한다.

한 모델의 full-policy benchmark는 V_j(p)=[f_j(p)]₊이고,

\[
H_p(u)=\max\{[f_\ell(p)]_+-u f_\ell(p),\ f_h(p)(1-u)\}.
\]

낮은 endpoint 항은 f_ℓ(p)<0이면 −u f_ℓ(p)로 감소하고, f_ℓ(p)≥0이면 (1−u)f_ℓ(p)로 증가한다. 따라서 interval 내부의 최대값은 모델 끝점 중 하나에 있다. 높은 endpoint 항은 p에 대해 증가하므로 b에서 최대다. f_ℓ(b)≥0일 때 해당 낮은 항은 (1−u)f_h(b)에 지배되고, f_ℓ(b)<0일 때는 −u f_ℓ(a)에 지배된다. 결과적으로

\[
\boxed{\sup_{p'\in I}H_{p'}(u)=\max\{d u,\ B(1-u)\}.}
\]

그러므로 정확한 interval-robust optimum은

\[
\boxed{u_I^*=1\quad(d=0),\qquad
u_I^*=\min\{B/(B+d),\ \eta/d\}\quad(d>0).}
\]

이 식은 robust objective의 두 선분 교점을 safety cap으로 자른 것이다. 이 family에서 별도의 scipy 최적화나 model-p grid를 정책 선택에 사용할 필요가 없다. 수치 grid는 감사에만 사용할 수 있으며 샘플이나 learner oracle로 세지 않는다.

## 4. 공정한 기준선

모든 learned arm은 **동일한 observed Bernoulli prefixes, confidence interval, known raw proxy와 reference policy**를 사용해야 한다. 참 p, 참 q, 참 benchmark는 평가에만 사용한다. 실제 샘플은 공유된 prefix 한 번이고 arm별 logical charge와 구별한다.

Lipschitz tightening만 비교하면 매우 보수적인 상수 때문에 apparent win이 생길 수 있다. 따라서 다음을 포함해야 한다.

- L=5.2(normalized)의 기존 sufficient bound를 사용한 point-tightening.
- 위 analytic L=1.04(normalized)를 사용한 더 강한 point-tightening. [0,1] reward 단위의 L은 각각 1.04와 .208이다.
- **CI-safe point objective**: 동일한 exact safety cap d u≤η를 쓰되 estimated p의 H를 최소화한다. estimated model의 unconstrained optimum을 cap에 투영하면 된다. estimated p에서 f_ℓ≥0이면 u=1, 그렇지 않으면 u=f_h/(f_h−f_ℓ)를 쓰고 cap으로 자른다.
- CI minimax: 위의 interval 전체 worst-regret closed form을 사용한다.

CI-safe point objective와 CI minimax는 모두 같은 η-safety confidence 보장을 갖는다. 차이는 안전성 보장이 아니라 policy selection objective다. 안전 cap이 양쪽 최적 교점보다 작으면 둘은 같은 u=η/d를 내므로, 그 영역에서 성능 우위를 주장할 수 없다. 정확한 model regret 추정법의 차이나 보수적 상수 개선 자체를 새로운 RL 알고리즘이라고 표현하지 않는다.

plugin은 보장 없는 진단 arm으로 구분해야 한다. reference u=0은 알려진 안전 기준이며 이를 쓰는 빈도도 보존해야 한다. 고정 N의 δ 보장은 adaptive checkpoint 전체의 공동 보장과 다르므로 계획된 checkpoint 비교에는 별도 δ allocation이 필요하다.

## 독립 검증의 범위

`independent_geometry_optimization.py`는 rational derivative bounds, 실제 nonrectangular occupancy와 proxy geometry, 여러 interval의 dense population evaluation, closed-form optimum을 독립적으로 확인한다. 생성한 p·u grid는 알려진 수식의 산술 검사이며 환경 표본 0개다. 실제 연구 샘플이나 넓은 MDP 일반화 근거로 세지 않는다. 수치 검사와 별개로 위 부등식이 연속 interval 전체의 증명이다.
