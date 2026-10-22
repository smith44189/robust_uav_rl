# 공유 기준분포를 추정하는 robust-regret 학습: 이론 감사

2026-10-13. 이 문서는 추정 오차의 전달과 상쇄 조건을 정리한다. 새로운 표본복잡도나 최적 배분 정리를 완성했다는 주장은 하지 않는다. 현재 실험은 알려지지 않은 전이를 표본으로 추정한 뒤, 같은 유한 정책 집합에서 고정 예산 배분법을 비교하는 휴리스틱 검사다. 원본 프로토콜·실험 코드·이전 결과는 수정하지 않았다.

## 1. 무엇을 추정하는가

알려진 초기 분포와 할인율을 사용한 정규화 점유율을

\[
\mu_P^\pi=(1-\gamma)\sum_{t\ge0}\gamma^t\Pr_{P,\pi}(s_t,a_t)
\]

로 둔다. 모든 정책과 benchmark는 같은 정책 집합 \(\Pi\)를 사용한다. 유한 메뉴에서 얻은 최적값을 전체 MDP 정책 공간의 최적값으로 부르지 않는다.

원시 proxy \(p\)와 양의 기준 분포 \(q\)에 대해

\[
m_q=q^\top p,\quad \sigma_q^2=q^\top(p-m_q)^2>0,
\quad w_q=(p-m_q)/\sigma_q
\]

를 정의한다. \(e_q=\sqrt q\), \(v_q=\sqrt q\,w_q\)는 직교 단위벡터다. 따라서

\[
Q_q=I-e_qe_q^\top-v_qv_q^\top,\qquad
B_q=Q_q\operatorname{diag}(q)^{-1/2},
\]

\[
x_q(\mu)=w_q^\top\mu,\qquad y_q(\mu)=\|B_q\mu\|_2
\]

이고, \(y_q^2=\chi^2(\mu\Vert q)-x_q^2\)다. 다음 utility는 true reward를 기준분포에서 평균 0, 분산 1로 놓은 단위다.

\[
U_r(\pi)=r x_q(\mu_P^\pi)-\sqrt{1-r^2}\,y_q(\mu_P^\pi),
\quad V_r=\max_{\pi\in\Pi}U_r(\pi).
\]

연속 구간 regret를 \(R(\pi)=\sup_{r\in[\ell,h]}[V_r-U_r(\pi)]\), 두 끝점 objective를 \(H(\pi)=\max_{r\in\{\ell,h\}}[V_r-U_r(\pi)]\)로 쓴다. 기존에 감사한 구조 명제는 \(0\le\ell\le h\le1\)에서

\[
t^*=\min H=\min R,\qquad
R(\pi)-t^*\le\kappa[H(\pi)-t^*],\quad
\kappa=\sec\!\left(\frac{\arccos\ell-\arccos h}{2}\right)
\]

를 준다. 임의의 지배당하는 정책에 \(R=H\)를 주장하지 않는다. 또한 이것은 정책마다 따로 최악 보상을 적용한 utility 사이의 regret다. 하나의 동일한 숨은 보상으로 모든 정책을 비교하는 regret와 다르다.

## 2. 공유 데이터 plug-in 보장

하나의 동시 사건에서 모든 \(\pi\in\Pi\)에 대해

\[
|\hat x_\pi-x_\pi|\le e_x,\qquad
|\hat y_\pi-y_\pi|\le e_y
\]

가 성립한다고 하자. \(r\)마다 별도 추정값을 만드는 것이 아니라, 같은 \((\hat x_\pi,\hat y_\pi)\)로 추정 utility 전체를 정의한다. Cauchy–Schwarz로

\[
\sup_{r,\pi}|\hat U_r(\pi)-U_r(\pi)|
\le\delta_u:=\sqrt{e_x^2+e_y^2}.
\]

따라서 benchmark 오차는 \(\delta_u\), 각 정책의 regret 오차는 \(2\delta_u\), 최적 regret 값의 오차도 \(2\delta_u\) 이하다.

추정 모델의 끝점 benchmark를 인증된 대칭 오차 \(\beta\)로 계산하고, 이 approximate endpoint objective를 전역 오차 \(\varepsilon_{\rm opt}\)로 최소화했다고 하자. 추정 문제에 먼저 구조 명제를 적용하면

\[
\hat R(\hat\pi)
\le\hat t^*+\kappa(\varepsilon_{\rm opt}+2\beta).
\]

선택된 정책과 최적값을 각각 실제 문제로 옮기면

\[
\boxed{R(\hat\pi)-t^*
\le4\delta_u+\kappa(\varepsilon_{\rm opt}+2\beta).}
\]

이는 \(\kappa(\varepsilon_{\rm opt}+4\delta_u+2\beta)\)보다 타이트하다. benchmark가 실제로 one-sided lower bound이고 오차가 \(\beta\) 이하면 \(2\beta\)를 \(\beta\)로 줄일 수 있다. 인증 없는 local optimizer에는 어느 버전도 자동 적용되지 않는다.

이 정리는 데이터 독립성을 요구하지 않는다. 동시 사건이 benchmark·기준분포·선택 정책을 모두 덮으면 같은 표본을 재사용할 수 있다. 반대로 고정 정책 한 개에 대한 오차 확률만으로 데이터가 선택한 정책을 보장할 수는 없다. 위 계산은 조건부 결정론적 전파이며 새로운 통계율은 아니다.

## 3. 알려진 \(q\)와 함께 추정하는 \(q\)

**알려진 고정 \(q\).** 모든 전이 행의 \(L_1\) 오차가 \(\epsilon_P\) 이하면 resolvent 항등식으로

\[
\sup_\pi\|\hat\mu_\pi-\mu_\pi\|_1
\le\frac{\gamma\epsilon_P}{1-\gamma}.
\]

\(q_i\ge a>0\)일 때 직교성을 사용하면

\[
|U_r(\mu)-U_r(\nu)|
\le\|\operatorname{diag}(q)^{-1/2}(\mu-\nu)\|_2
\le\frac{\|\mu-\nu\|_1}{\sqrt a}.
\]

첫 부등식의 이유는 \(|\Delta y|\le\|Q_qD_q^{-1/2}\Delta\mu\|\)이고, 이 성분이 \(\Delta x=v_q^\top D_q^{-1/2}\Delta\mu\)와 직교하기 때문이다. 그러므로 \(e=\gamma\epsilon_P/[(1-\gamma)\sqrt a]\)를 위 정리의 \(\delta_u\) 대신 쓸 수 있다. 이는 표준 model perturbation과 구조 명제의 결합이다. 모든 \(r\)가 같은 통계를 쓰므로 상관값 격자의 크기만큼 새로운 표본이 필요한 것도 아니다.

**\(q=\mu_P^{\rm ref}\)도 추정하는 경우.** 후보 점유율 오차뿐 아니라 \(m_q,\sigma_q,Q_q,D_q^{-1/2}\)의 변화를 함께 제어해야 한다. 다음은 그 사실을 숨기지 않는 보수적 bound다. \(|p_i|\le R_0\), 양쪽 기준분포의 최소 질량이 \(a\), 양쪽 proxy 표준편차가 \(s_0>0\) 이상이고

\[
\|\hat q-q\|_1\le e_q,\quad
\sup_\pi\|\hat\mu_\pi-\mu_\pi\|_1\le e_\mu
\]

라고 하자. 다음 상수를 둔다.

\[
W=2R_0/s_0,\qquad C_w=R_0/s_0+3R_0^3/s_0^3,
\]

\[
C_Q=(1+W)/\sqrt a+2C_w,
\qquad C_B=C_Q/\sqrt a+1/(2a^{3/2}).
\]

그러면 \(\|\hat w-w\|_\infty\le C_w e_q\), \(\|\hat B-B\|_{\rm op}\le C_B e_q\)이고,

\[
\sup_{r,\pi}|\hat U_r(\pi)-U_r(\pi)|
\le e_\mu/\sqrt a+\sqrt{C_w^2+C_B^2}\,e_q.
\]

간단한 증명은 다음과 같다. proxy 분산 오차는 \(3R_0^2e_q\), 따라서 표준편차 오차는 \(3R_0^2e_q/(2s_0)\) 이하다. 이것으로 \(C_w\)를 얻는다. \(\|\sqrt{\hat q}-\sqrt q\|_2\le e_q/(2\sqrt a)\), \(\|\hat v-v\|_2\le W e_q/(2\sqrt a)+C_we_q\)와 두 rank-one projector의 차이를 이용하면 \(C_Q\)가 나온다. 마지막으로 inverse-square-root diagonal의 차이가 \(e_q/(2a^{3/2})\) 이하여서 \(C_B\)를 얻는다. utility 차이는 추정 \(q\)에서의 점유율 변화와 같은 점유율에서의 geometry 변화로 나눈다.

같은 \(\hat P\)로 모든 점유율과 \(\hat q\)를 만들면 \(e_\mu,e_q\) 모두 전이 오차로 제어된다. 독립 기준분포 표본은 필수가 아니다. 위 상수는 의도적으로 느슨하며 최적 sample complexity로 제시하지 않는다.

Jeffreys smoothing은 추정 모델을 양수로 만들지만 실제 \(q\)의 support floor를 증명하지 않는다. 각 다음 상태에 pseudocount \(\lambda\)를 넣으면 전이 행의 추가 \(L_1\) bias 상한은 \(2S\lambda/(n+S\lambda)\)다. 또한 실제 보상을 관측하지 않는 전이·proxy 표본만으로 상관 구간을 알아낼 수는 없다. 구간은 실제 기준분포에서 성립한다고 별도로 가정한다.

## 4. 정확히 무엇이 상쇄되는가

1. 같은 모델에서 \(\hat q=\hat\mu_{\rm ref}\)를 계산하면 \(\hat x_{\rm ref}=\hat y_{\rm ref}=0\)이 항등적으로 유지된다. 참값도 0이다. 공유 추정이 가짜 reference penalty를 방지하지만 이는 정규화 일관성이다.
2. \(\hat U_r(\pi)=cU_r(\pi)+b_r\)이고 \(c>0\)가 모든 \(r,\pi\)에서 같으면 regret는 \(c\)배가 되고 최적 정책은 같다. \(c\)가 \(r\)에 따라 달라지면 minimax 선택이 바뀔 수 있다.
3. \(x_q(\nu)-x_q(\mu)=(\nu-\mu)^\top p/\sigma_q\)에서 proxy 평균은 정확히 사라진다. 분산과 직교 노름까지 사라지는 것은 아니다.
4. 두 정책의 endpoint maximum이 같은 끝점 \(j\)에서 달성되면 \(H(\pi)-H(\nu)=U_j(\nu)-U_j(\pi)\)여서 benchmark가 사라진다. 활성 끝점이 다르면 \(V_\ell-V_h\)가 남는다. 미분 계산에는 활성 끝점이 바뀌지 않는 근방도 필요하다.
5. 매끄러운 구간에서 contrast의 model derivative가 특정 오차 방향에 0이면 그 방향의 1차 오차는 상쇄된다. 이것은 일반적인 paired contrast 원리다. \(\mu(P)\)와 \(q(P)\)의 공분산을 포함해야 하며, 2차 오차까지 없어지지는 않는다.

일반적인 상쇄는 다음 작은 반례로 기각된다. 네 행동에서

\[
p=(-1,0,0,1),\quad
q_\eta=(1/4,1/4+\eta,1/4-\eta,1/4),\quad0<|\eta|<1/4
\]

이고 두 정책이 \(e_2,e_3\)라고 하자. \(\eta\)의 부호와 관계없이 proxy 평균은 0, 분산은 \(1/2\)다. 두 정책의 \(x\)는 모두 0이지만 \(y(e_j)=\sqrt{1/q_j-1}\)이다. 따라서 \(\eta\)의 부호를 바꾸면 모든 \(r<1\)에서 정책 순위가 뒤집힌다. 평균과 분산이 정확히 같아도 공유 norm geometry의 오차는 소거되지 않는다. 이것은 해석적 measure-level 반례이며 MDP 학습 하한으로 포장하지 않는다.

support 문제도 실질적이다. \(q_\eta=(\eta,(1-\eta)/2,(1-\eta)/2)\), \(p=(0,1,-1)\), \(\mu=e_1\)이면 \(x=0,y=\sqrt{1/\eta-1}\)이다. 기준분포의 \(L_1\) 변화는 \(O(\eta)\)여도 utility 변화는 \(O(\eta^{-1/2})\)가 될 수 있다.

한편 \(y=0\)은 value continuity와 gradient regularity를 구분해야 하는 지점이다. 고정 \(q\)의 값은 Lipschitz지만 일반적인 norm gradient는 존재하지 않는다. 현재의 finite-difference 배분이 이 근방에서도 인증된 최적 배분이라고 말할 수 없다.

## 5. 적응적 배분의 최소 증명 경로와 기존 연구

generative sampler의 한 실험은 전이 행 \(e=(s,a)\) 하나에서 다음 상태를 뽑는 것이다. 이 행의 정보가 모든 정책과 기준분포에 공유된다. 따라서 독립 정책 arm 문제가 아니라 구조화된 pure exploration 문제다.

가장 단순한 유효성 경로는 모든 행과 모든 row count에 동시에 성립하는 모델 신뢰집합 \(\mathcal C_t\)를 만든 뒤, 선택 정책 \(i\)에 대해

\[
\sup_{P'\in\mathcal C_t}
\left[H_i(P')-\min_jH_j(P')\right]\le\tau/\kappa
\]

를 인증하는 것이다. 그러면 실제 continuum excess가 \(\tau\) 이하다. 모델 집합은 reference support와 proxy variance가 정의된 영역이어야 한다. 이 supremum은 보통 비볼록이므로, 식을 적는 것만으로 계산 가능한 알고리즘이 생기지는 않는다.

예를 들어 categorical coordinate 수가 \(d=(SA)S\)일 때, 각 행의 \(n\)개 표본 평균에

\[
\rho_n=\sqrt{\frac{\log[d\pi^2n^2/(3\alpha)]}{2n}}
\]

를 쓰면 모든 좌표와 모든 \(n\ge1\)의 Hoeffding union event가 확률 \(1-\alpha\) 이상이다. 각 행의 IID prefix를 사용하면 적응적 행 선택에도 유효하다. simplex 제약도 함께 적용한다. 이 역시 표준 confidence-set 방식이다.

유일한 최선 정책을 가정할 때 정보론적 경로는

\[
\operatorname{Alt}(P)=\{P':i^*(P')\ne i^*(P)\},\qquad
T^*(P)^{-1}=\sup_{w\in\Delta}\inf_{P'\in\operatorname{Alt}(P)}
\sum_e w_e\operatorname{KL}(P_e\Vert P'_e)
\]

이다. 모든 alternative에서 \(q(P')\)까지 다시 계산해야 한다. 일반적인 change-of-measure로 \(\mathbb E\tau\ge T^*\operatorname{kl}(\alpha,1-\alpha)\)를 얻는다. 답이 여럿이거나 허용 오차가 있는 경우에는 그에 맞는 answer set을 사용해야 한다. 이 공식은 알려진 식별 원리이며 새로운 정리가 아니다.

활성 branch가 안정적이고 \(y>0\)이면 contrast의 행별 민감도 \(d_e\)와 categorical covariance \(\Sigma_e\)를 사용한 local variance는 \(\sum_e d_e^\top\Sigma_ed_e/n_e\)다. 하나의 contrast에 대한 square-root 배분, 여러 gap에 대한 experimental design도 표준적인 출발점이다. 실제 finite-difference·gap floor·강제 탐색 조합은 이 아이디어의 휴리스틱 구현이다. 유효한 stopping이나 최적 sample complexity는 별도 증명이 필요하다.

직접 읽은 선행의 범위는 다음과 같다.

- [Liu 등, correlated-proxy 원문](https://arxiv.org/html/2604.12086): Appendix G의 ratio 분석은 독립 occupancy 표본, realizability, ratio 양·상한과 finite cover를 가정한다. utility 분석은 별도 score·gradient 조건을 둔다. Appendix I는 이미 불확실한 상관값에 대한 robust-value regret를 제안한다. 현재 메뉴의 결정론적 정책에는 점유율 비가 0인 좌표가 있을 수 있어, 원문의 양의 ratio 하한은 자동 성립하지 않는다. Population norm 식이 0 점유율을 허용한다는 사실과 discriminator 추정정리의 가정은 구분해야 한다.
- [Al Marjani–Proutiere, ICML 2021](https://proceedings.mlr.press/v139/marjani21a/marjani21a.pdf): generative discounted MDP에서 유일한 expected-return 최적 정책을 식별한다. Proposition 1의 KL 하한, Theorem 1의 배분 상한과 KLB-TS가 직접적인 비교 대상이다. 해당 expected-return theorem을 현재 비선형 objective에 그대로 적용한다는 뜻은 아니다.
- [Degenne–Koolen–Ménard, NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/file/8d1de7457fa769ece8d93a13a59c8552-Paper.pdf): general query, alternative model과 best-response oracle을 이용하는 pure-exploration framework가 이미 있다. 답 함수를 교체하는 것만으로 새 원리가 되지 않는다.
- [Degenne 등, ICML 2020](https://proceedings.mlr.press/v119/degenne20a/degenne20a.pdf): Gaussian linear 관측에서 identification과 experimental design의 연결을 분석한다. 현재 비선형 multinomial MDP의 국소 선형화가 그 정리의 전역 가정을 만족하는 것은 아니다.

## 6. 이번 단계의 판정

완성한 것은 표준 plug-in 보장, 공동 reference 추정의 명시적 조건, 상쇄와 비상쇄의 구분이다. 아직 완성하지 못한 것은 새로운 통계율, 계산 가능한 alternative oracle, 기존 구조화된 식별 방법을 넘어서는 이론적 분리다.

이번 fixed-budget 실험에서 decision-sensitive 배분이 uniform sampling보다 좋아도 그 사실만으로 신규성 gate를 통과하지 않는다. 같은 데이터와 비용을 쓰는 transition-variance 및 utility-sensitive 기준선까지 비교하는 것은 적절하다. 다음 단계가 정당화되려면 개선을 설명하는 비일반적인 alternative 구조나 증명 가능한 계산 절차가 나와야 한다. 그렇지 않으면 적응적 배분의 논문 기여 주장은 닫는 것이 맞다. 서로 다른 목적함수인 same-hidden-reward regret의 평가 경도는 이 빈자리를 채우지 않는다.
