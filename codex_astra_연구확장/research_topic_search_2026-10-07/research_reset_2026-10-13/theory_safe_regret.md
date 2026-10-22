# 안전 개선을 요구하는 correlated-proxy regret: 성립하는 정리와 정확한 한계

2026-10-13 · 독립 이론 검토 · known finite MDP · 신규성 판정 전

이 문서는 실제로 증명한 결과를 남긴다. 안전 제약 자체나 기존 max–min 공식을 새 기여로 주장하지 않는다. 학습되지 않은 작은 수치 예제의 개선을 논문 성과로 바꾸어 부르지 않는다. `theory_safe_regret.py`는 아래 증명의 경계와 산술을 확인하는 보조 검사이며, 증명을 대신하지 않는다.

## 1. 설정과 기존 결과의 정확한 관계

유한 discounted MDP의 normalized occupancy 집합을

\[
\mathcal U=\{\mu\ge0:E\mu=b\},\quad
E_{s,(s',a)}=1\{s=s'\}-\gamma P(s\mid s',a),\quad b=(1-\gamma)d_0
\]

로 둔다. 기준 occupancy \(q\in\mathcal U\)는 모든 유효 좌표에서 양수라고 가정한다. 고정 proxy \(w\)는 \(q^Tw=0,\sum_iq_iw_i^2=1\)로 정규화한다. 보상 불확실성은 같은 \(q\) 아래 평균 0, 분산 1, proxy와의 정확한 상관 \(r\)을 갖는 **전체 보상 집합**이다. 이 집합이 모든 관심 \(r\)에서 비어 있지 않아야 한다. 별도의 보상 범위나 feature 제약을 추가하면 공식을 다시 유도해야 한다.

\[
x(\mu)=w^T\mu,\quad y(\mu)=\sqrt{\chi^2(\mu\Vert q)-x(\mu)^2},\quad
F_r(\mu)=rx(\mu)-s_ry(\mu),\quad s_r=\sqrt{1-r^2}.
\]

`y`는 선형사상의 Euclidean norm이므로 convex이고 \(F_r\)는 concave이다. 이 설정에서 \(F_r\)는 해당 보상 집합의 정확한 worst normalized improvement이며 \(F_r(q)=0\)이다. [Max-Min 원문 Theorem 1, §3.1](https://arxiv.org/html/2604.12086)은 이미 이 수량을 true improvement의 하한으로 사용하고 Appendix I에서 unknown-correlation regret를 제안한다. 따라서 “true-improvement와 무관했던 문제를 처음 안전하게 바꾼다”는 설명은 부정확하다. 여기서는 max–min 목적을 유지하는 대신, 상관 구간에 대한 regret를 최소화하면서 improvement를 제약으로 요구한다.

[ORPO Theorem 5.1 및 Appendix A.1](https://arxiv.org/html/2403.03185v4#S5)의 정규화된 하한은 \(L_r=(x-s_r\sqrt{x^2+y^2})/r\)이다. \(r>0\)에서 \(L_r\ge0\iff F_r\ge0\). 따라서 **zero-safety feasible set은 ORPO와 정확히 같다**. ORPO Lemma A.3는 실제 true/proxy 개선이 있어도 하한이 양수가 될 수 없는 예를 이미 준다. 아래의 기여 후보는 이 안전 cone 자체가 아니라, known occupancy에서의 필요충분 임계값·regret 비용·계산 구조이다. 선행 전체에 없는 정리라는 결론은 아직 없다.

우리는 동일한 미지 보상 하나를 공유한 \(\max_\nu J(\nu,R)-J(\mu,R)\)를 다루지 않는다. 목적은

\[
V_r=\max_{\nu\in\mathcal U}F_r(\nu),\quad
\mathcal R(\mu)=\sup_{r\in[\ell,h]}\{V_r-F_r(\mu)\}
\]

인 **robust-value regret**이다. 비교자 집합은 계속 \(\mathcal U\) 전체이고, 결정 집합만 안전 정책으로 제한한다.

## 2. 안전 집합과 놓치기 쉬운 경계

주된 경우는 \(0<\ell\le h\le1\)이다. 이때

\[
\mathcal S=\{\mu\in\mathcal U:F_r(\mu)\ge0\ \forall r\in[\ell,h]\}
=\{\mu\in\mathcal U:F_\ell(\mu)\ge0\}.
\]

증명: \(F_\ell\ge0\)이면 \(x\ge0\). 이 영역에서 \(rx-s_ry\)는 \(r\)에 대해 nondecreasing이다. 역방향은 구간에 \(\ell\)이 포함되므로 자명하다. 따라서 \(s_\ell\|B\mu\|\le\ell w^T\mu\)인 SOC 제약 하나이다.

하지만 \(\ell=0<h\)에서는 \(F_0\ge0\)만으로 부족하다. 정확한 조건은 \(y=0,x\ge0\)이다. 반례 \((x,y)=(-1,0)\)는 \(F_0=0\)이나 모든 \(r>0\)에서 음수이다. 구간이 \([0,0]\)이면 \(y=0\)만 요구한다. \([1,1]\)이면 \(x\ge0\)이다. 이하 정리는 이 경계에서 **정확한** \(\mathcal S\)를 사용한다.

## 3. 정리 A: 비교자를 제한하지 않아도 안전 끝점 축약이 정확하다

\[
H(\mu)=\max\{V_\ell-F_\ell(\mu),V_h-F_h(\mu)\},\qquad
t_S=\min_{\mu\in\mathcal S}H(\mu).
\]

집합의 compactness와 연속성으로 최적해가 존재한다고 하자. 그러면

\[
\boxed{\min_{\mu\in\mathcal S}\mathcal R(\mu)=t_S,\quad
\text{모든 정확한 }H\text{ 최적해에서 }\mathcal R=H.}
\]

이 결과는 \(\mathcal S\)가 convex라서만 성립하는 것이 아니다. 필요한 구조는 \((x\uparrow,y\downarrow)\)로 엄격하게 지배하는 전체 비교자가 있으면 그 비교자도 \(\mathcal S\)에 속한다는 upward closure이다. 안전 집합은 이 성질을 갖는다.

증명: 후보 \(\mu\)와 비교자 \(\nu\)의 차이를 \(A=x(\nu)-x(\mu),B=y(\mu)-y(\nu)\)라 두면 차이는 \(d_r=Ar+B\sqrt{1-r^2}\)이다. \(A,B\)의 부호가 반대이면 단조이므로 끝점에서 최대이다. 둘 다 nonpositive이면 차이도 nonpositive라, 비교자 \(\nu=\mu\)가 주는 0을 넘지 못한다. 오직 \(A>0,B>0\)인 경우만 내부 최대가 끝점보다 클 수 있다. 그러나 \(H\)의 안전 최적해를 이처럼 지배하는 \(\nu\)가 있다면 \(\nu\)도 안전하고 두 끝점 regret를 모두 엄격히 줄여 모순이다. 따라서 그 최적해에서는 내부 최대가 추가 비용을 만들지 않는다. 항상 \(H\le\mathcal R\)이므로 최적값도 같다. 끝점이 0 또는 1이어도 두 좌표를 엄격히 개선하면 해당 끝점의 개선은 양수여서 증명은 유지된다. □

주의: 임의 정책의 continuum regret가 끝점 평가와 항상 같은 것은 아니다. \(\mu=(0,1),\nu=(1,0),[\ell,h]=[0,1]\)에서는 끝점 차이 1, 내부 차이 \(\sqrt2\)이다. 또 비교자를 포함할 수 없는 임의 제한 결정 집합에는 위 정리가 일반적으로 적용되지 않는다.

**근사해 보강.** \(\Delta=\arccos\ell-\arccos h\), \(\kappa=\sec(\Delta/2)\le\sqrt2\)이면 모든 안전 \(\mu\)에서

\[
\boxed{\mathcal R(\mu)-t_S\le\kappa[H(\mu)-t_S].}
\]

증명: \(e=H(\mu)-t_S\)라 두자. 엄격 지배 비교자 \(\nu\)는 안전하므로 \(t_S\le H(\nu)\le H(\mu)-\min(d_\ell,d_h)\), 즉 작은 끝점 개선은 \(e\) 이하이다. 내부 unit weight는 양 끝점 unit weight의 nonnegative 조합으로 표현되며 각 계수는 1 이하, 계수 합은 \(\kappa\) 이하이다. 따라서 내부 차이는 큰 끝점 차이 \(M\)에 작은 차이 \(m\)의 \((\kappa-1)\)배를 더한 값 이하, 즉 \(H(\mu)+(\kappa-1)e\) 이하이다. 다른 부호 비교자는 이미 \(H\) 이하이다. □

이는 **안전 feasible 출력**과 global endpoint optimization error에 관한 결과다. 비안전 출력, local neural optimizer, 미지 \(P,q\) 추정 오차는 이 식에 자동 포함되지 않는다.

## 4. 정리 B: 안전성 비용의 정확한 instance 공식

비제약 최적값과 높은 끝점의 안전 최댓값을

\[
t_0=\min_{\mu\in\mathcal U}H(\mu),\qquad M_h^S=\max_{\mu\in\mathcal S}F_h(\mu)
\]

라 두면

\[
\boxed{t_S=\max\{t_0,V_h-M_h^S\},\qquad
\mathrm{Price}_{safe}=t_S-t_0=[V_h-M_h^S-t_0]_+.}
\]

증명: \(t_S\ge t_0\)와 \(t_S\ge V_h-M_h^S\)는 정의에서 바로 나온다. \(t_0<V_\ell\)이면 임의 비제약 endpoint 최적해가 \(F_\ell\ge V_\ell-t_0>0\)라 이미 안전하며 \(t_S=t_0\)이다. \(t_0\ge V_\ell\)이면 \(F_h=M_h^S\)를 달성하는 안전 정책에서 낮은 끝점 regret는 \(V_\ell-F_\ell\le V_\ell\le t_0\), 높은 끝점 regret는 \(V_h-M_h^S\)이다. 따라서 위 하한을 달성한다. \(\ell=0<h\)에서는 \(V_0=0\)이므로 두 번째 경우만 필요하고, 정확한 안전 집합을 쓰면 그대로 성립한다. □

이 공식은 단순히 “안전 최적해와 비제약 최적해가 같으면 비용 0”을 반복하지 않는다. 안전 비용을 **높은 상관에서 안전하게 회복할 수 있는 값** 하나로 환원한다. 예를 들어 \(t_0<V_\ell\)이면 비용은 반드시 0이다. 반대로 \(V_h-M_h^S>t_0\)이면 비용이 양수이며 안전 최적해는 \(F_h\)의 안전 최댓값을 달성해야 한다. 수치 계산에는 비제약 endpoint minimax와 constrained high-end maximize 두 문제로 비용을 구할 수 있다.

## 5. 정리 C: 안전 개선 가능성을 가르는 정확한 flow 투영 임계값

\[
D=\operatorname{diag}(\sqrt q),\quad v=Dw,\quad
K=\ker(ED),\quad a=\operatorname{Proj}_K v,\quad c=\|a\|\in[0,1],\quad r_c=\sqrt{1-c^2}.
\]

모든 feasible \(\mu\)의 \(z=D^{-1}(\mu-q)\)는 \(K\)에 있고

\[
x=v^Tz=a^Tz,\quad \chi^2=\|z\|^2,\quad y=\sqrt{\|z\|^2-x^2}.
\]

따라서 \(x\le c\|z\|\), \(y\ge r_c\|z\|\). \(q>0\)이므로 모든 \(z\in K\) 방향은 충분히 작은 크기에서 실제 feasible occupancy 변화를 준다.

**필요충분 정리.** \(F_\ell(\mu)>0\)인 정책이 존재할 필요충분조건은 \(\ell>r_c\)이다. 특히 \(0<\ell<r_c\)이면 \(\mathcal S=\{q\}\). \(0<c<1\), \(\ell=r_c\)이면

\[
\boxed{\mathcal S=\{q+tDa:t\ge0,\ q+tDa\ge0\},}
\]

즉 단 하나의 feasible ray segment만 남으며 모두 \(F_\ell=0\)이다.

증명: \(F_\ell\ge0\)이고 \(\ell>0,z\ne0\)이면 \(x\ge0\). 제곱하여 정리하면 \(x/\|z\|\ge\sqrt{1-\ell^2}\)이다. 좌변의 가능한 최댓값은 정확히 \(c\)이고, \(a\)의 양의 방향에서 달성된다. 따라서 임계 아래에서는 불가능하고, 임계 위에서는 작은 양의 이동으로 엄격 개선한다. 임계에서 Cauchy–Schwarz equality는 \(z\)가 \(a\)의 nonnegative 배수임을 강제한다. □

경계: \(c=0\)이면 모든 feasible 정책에서 \(x=0\); \(\ell<1\)에는 \(q\)만 안전하고 \(\ell=1\)에는 모든 정책이 안전하지만 strict improvement는 없다. \(c=1\)이면 \(r_c=0\); \(\ell>0\)에서 strict improvement가 가능하다. \(\ell=0<h\)에서는 \(v\)의 nonnegative ray가 안전하다. \([0,0]\)은 \(\pm v\) 방향 모두 가능하다. 집합이 실제로 singleton인 경우도 이 진술에 포함된다.

이 정리는 전체 occupancy polytope와 full-support \(q\)에 대한 것이다. 추가 정책 제약으로 \(q\)가 상대 내부점이 아니면 tangent cone을 써야 하며, 위 subspace projection 공식은 그대로 적용할 수 없다. 알려지지 않은 \(P\)나 학습된 occupancy에 대한 표본 보장은 여기 없다.

**해석.** \(v-a\in\operatorname{row}(ED)\)이므로 이 proxy 성분은 모든 feasible occupancy 차이에 0으로 작용한다. 즉 정책으로 바꿀 수 없는 성분이 상관의 분산을 차지할수록 \(r_c\)가 올라간다. 이는 reward shaping/canonical reward geometry와 직접 연결되는 표준 선형대수이다. 이 연결 자체를 처음 발견한 것처럼 표현하면 안 된다.

구체적으로 [STARC, ICLR 2024, Proposition 3 및 Appendix Proposition 10](https://proceedings.iclr.cc/paper_files/paper/2024/file/20bd42d82998bc61732c00452228e814-Paper-Conference.pdf)은 weighted-L2 최소 canonicalization을 정책 순위를 바꾸지 않는 reward subspace의 orthogonal complement projection으로 설명한다. [Goodhart's Law in Reinforcement Learning, ICLR 2024, Proposition 4](https://proceedings.iclr.cc/paper_files/paper/2024/file/6ad68a54eaa8f9bf6ac698b02ec05048-Paper-Conference.pdf)는 projected reward의 angle/norm 불확실성에서 linear gain와 orthogonal norm을 조합하는 robust 목적을 준다. 따라서 projection이나 robust norm 목적은 신규 주장이 아니다. 여기서 따로 확인하는 것은 **raw q-Pearson 상관으로 정의된 원래 불확실성**에서 가능한 개선의 정확한 임계값과 안전 regret의 비용이다. 읽은 해당 명제에서 이와 동일한 결론을 확인하지 못했지만, 이것만으로 신규성을 확정하지 않는다.

## 6. 정리 D: 작은 chi-square trust region에서는 전체 곡선이 닫힌 형태다

\(c>0\)일 때 \(u=a/c\), \(T=\min_{i:u_i<0}-\sqrt{q_i}/u_i\)라 하자. \(0<R\le T\)를 고정하고 비교자와 결정자 모두

\[
\mathcal U_R=\{\mu\in\mathcal U:\chi^2(\mu\Vert q)\le R^2\}
\]

를 사용한다. 그러면 모든 \(r\in[0,1]\)에서

\[
\boxed{V_r^{(R)}=R[\alpha_r]_+,\qquad \alpha_r=rc-s_rr_c.}
\]

증명: 임의 정책의 \(t=\|z\|\le R\)에 대해 동일한 길이의 \(tu\)는 실제 feasible하고 \((x,y)=(ct,r_ct)\)를 가지므로 원래 정책을 지배한다. 따라서 모든 효율적인 결정은 동일한 ray 위에 있고 최댓값은 \(\max_{0\le t\le R}t\alpha_r\)이다. □

특히 \(\ell<r_c<h\), \(A=-\alpha_\ell>0,B=\alpha_h>0\)이면

\[
t_{\rm ray}^*=\frac{RB}{A+B},\quad
t_0=\frac{RAB}{A+B},\quad t_S=RB,\quad
\boxed{\mathrm{Price}_{safe}=\frac{RB^2}{A+B}.}
\]

이때 safe set은 \(q\)뿐이다. \(h\le r_c\)이면 모든 benchmark가 0이고 \(q\)가 모든 상관에 최적이므로 비용 0이다. \(\ell\ge r_c\)이면 끝 ray 정책이 모든 상관에 최적이므로 역시 비용 0이다. \(c=0\)이면 모든 상관의 값이 0이다. **이 닫힌 형태의 benchmark는 trust region 안에서 계산한 값이다. full-\(\mathcal U\) benchmark와 바꾸어 쓰면 안 된다.**

## 7. 실제 contextual bandit에서 양의 비용, 무한 비율, 불연속이 모두 발생한다

두 context를 각각 확률 \(1/2\)로 관측한다. 첫 context에는 두 action, 두 번째에는 한 action만 있다. 기준 occupancy와 전체 정책 집합은

\[
q=(1/4,1/4,1/2),\quad
\mu(t)=(1/4+t/4,1/4-t/4,1/2),\quad -1\le t\le1.
\]

\(k=(1,-1,0)/\sqrt2\), \(u=(1/2,1/2,-1/\sqrt2)\), \(v=(3/5)k+(4/5)u\), \(w_i=v_i/\sqrt{q_i}\)로 proxy를 정의한다. 그러면 \(w\)는 q-normalized이고

\[
x(t)=\frac{3t}{5\sqrt2},\quad y(t)=\frac{4|t|}{5\sqrt2},\quad c=3/5,\quad r_c=4/5.
\]

상관 구간 \([3/5,24/25]\)에서 \(A=7/(25\sqrt2)\), \(B=44/(125\sqrt2)\)이다. 비제약 최적 정책은 \(t=44/79\), 안전 정책은 \(t=0\)만 가능하며,

\[
t_0=\frac{1540}{9875\sqrt2},\quad
t_S=\frac{44}{125\sqrt2},\quad
\mathrm{Price}_{safe}=\frac{1936}{9875\sqrt2}.
\]

높은 끝점 \(h>4/5\)를 고정하고 \(\ell\uparrow4/5\)로 보내면 \(A\downarrow0\)이고 \(t_S/t_0=1+B/A\to\infty\). 따라서 모든 문제에 적용되는 유한 multiplicative price bound는 없다. 또한 \(\ell<4/5\) 내내 안전 regret는 같은 양수 \(B\)지만, 정확히 \(\ell=4/5\)에서는 \(t=1\)이 안전하고 모든 상관에 최적이 되어 regret가 0으로 떨어진다. 실제 full-support bandit에서 발생하는 현상이다. known-model 임계 판정과 추정 모델의 안전 보장이 서로 다른 난도임을 보여준다.

## 8. Scalarization과 conic 계산: 가능한 결론과 tie 주의

\(\ell>0\)에서 안전 높은 끝점 값은

\[
M_h^S=\max_{\mu\in\mathcal U,F_\ell\ge0}F_h(\mu).
\]

Slater 조건 \(F_\ell>0\)인 feasible 정책이 있으면 표준 convex duality로

\[
M_h^S=\min_{\lambda\ge0}\max_{\mu\in\mathcal U}\{F_h(\mu)+\lambda F_\ell(\mu)\}.
\]

내부 목적은 \(A x-C y\), \(A=h+\lambda\ell,C=s_h+\lambda s_\ell\)이며 양의 scale을 제외하면 \(r_{eff}=A/\sqrt{A^2+C^2}\in[\ell,h]\)에서의 원래 max–min 문제이다. 안전성의 shadow price \(\lambda\)가 effective correlation을 낮춘다. 임계 이하나 경계에서는 Slater가 없으므로 finite multiplier attainment를 일괄 보장하지 않는다.

안전 endpoint minimax의 쌍대는 같은 조건 아래

\[
\max_{\alpha\in[0,1],\lambda\ge0}
\{\alpha V_\ell+(1-\alpha)V_h-
\max_{\mu\in\mathcal U}[(\alpha+\lambda)F_\ell+(1-\alpha)F_h]\}.
\]

따라서 여기에도 하나의 \(r_{eff}\in[\ell,h]\)가 나타난다. 하지만 **그 상관에서 임의의 최적 정책을 뽑으면 안전 minimax를 푼다는 뜻은 아니다.** feasibility, complementary slackness, active regret의 균형을 만족하는 최적해 선택이 필요하다. 위 bandit의 constrained high-end dual에서는 \(\lambda=B/A=44/35\)이고 \(r_{eff}=4/5\)이다. 이 상관에서 모든 양의 ray 점이 scalarized optimum이지만, 원래 낮은 상관 \(3/5\)에서는 그중 q만 안전하다. scalarization tie를 무시하는 구현은 틀릴 수 있다.

계산은 두 full benchmark conic optimization 뒤, norm epigraph 변수 \(z\ge y(\mu)\)와
\(V_j-r_jx+s_jz\le\tau\), \(s_\ell z\le\ell x\)를 둔 하나의 SOCP로 가능하다. 안전성 비용은 별도의 constrained high-end 문제로 검증할 수 있다. 이는 known-model finite occupancy에서의 tractability이며 신경망 정책 최적화의 global 보장이 아니다.

## 9. 표본으로 옮길 때: 단순 TD 제곱은 다른 양을 추정한다

위 투영은 다음 regression 형태로도 쓸 수 있다.

\[
\boxed{c^2=\min_\phi\ \mathbb E_{(s,a)\sim q}
[(w(s,a)-\phi(s)+\gamma\mathbb E[\phi(s')\mid s,a])^2].}
\]

이는 \(\|\operatorname{Proj}_K v\|^2\)가 \(v\)와 \(\operatorname{row}(ED)\) 사이 거리의 제곱이라는 선형대수 항등식이다. 목적 내부에 **조건부 평균 다음 potential**이 들어간다는 점이 중요하다. 이를 한 개의 표본 \(s'\)로 바꾼 뒤 제곱하면

\[
\begin{aligned}
&\mathbb E[(w-\phi(s)+\gamma\phi(s'))^2]\\
&=\mathbb E[(w-\phi(s)+\gamma\mathbb E[\phi(s')\mid s,a])^2]
+\gamma^2\mathbb E_q[\operatorname{Var}(\phi(s')\mid s,a)].
\end{aligned}
\]

따라서 naive population minimum은 항상 \(c^2\) 이상이다. 이를 \(c^2\)로 잘못 해석하면 임계값 \(\sqrt{1-c^2}\)를 과소평가하여 안전 개선이 가능하다는 거짓 판정을 내릴 수 있다. 이는 표본 수를 늘려도 사라지지 않는다. 조건부 평균 제곱의 double-sampling 문제 자체는 기존 개념이며, 새 발견으로 주장하지 않는다.

**닫힌 형태의 반례.** 두 state와 각 state의 두 action을 두고, 어떤 state/action에서도 다음 state는 균등분포라고 하자. 초기 state도 균등이면 모든 정책에서 state 점유가 같다. 기준 \(q_i=1/4\), proxy \(w(s,a)=+1\) 또는 \(-1\)을 state에 따라 둔다. 정책이 proxy return을 바꿀 수 없으므로 정확한 \(c^2=0,r_c=1\)이다. 반면 \(\phi(s)=\pm t\)에 대한 naive 목적은

\[
(1-t)^2+\gamma^2t^2,
\quad \min=\frac{\gamma^2}{1+\gamma^2},
\quad \widehat r_{c,naive}=\frac1{\sqrt{1+\gamma^2}}<1.
\]

상수 potential 성분은 별도의 nonnegative 제곱항을 더하므로 위 minimum은 두 potential 전체에 대한 전역 minimum이다. \(\gamma=.9\)라면 naive 임계는 약 .7433으로, 예를 들어 상관 .9에서 strict 안전 개선이 가능하다고 오판한다. 정확한 문제에서는 어떤 정책도 proxy gain을 만들 수 없다. 이 반례는 작은 실제 MDP이고 raw 보상·flow를 바꾸지 않는다.

따라서 이후 학습 알고리즘 목표는 “sampled TD residual을 잘 최소화한다”가 될 수 없다. 조건부 평균을 보존하는 모델 추정, 독립 next-state 쌍, 또는 적절한 saddle formulation과 그 오차 인증을 따로 설계해야 한다. 이 문서에서는 그 중 어느 것도 새 표본복잡도 정리로 완성했다고 주장하지 않는다.

## 10. 지금 확보한 것과 아직 논문에서 해결해야 할 것

확보한 것은 (i) 전체 comparator를 유지하는 안전 끝점 정리와 근사 인증, (ii) 정확한 instance별 safety-price 공식, (iii) flow projection으로 계산하는 안전 개선의 필요충분 임계값, (iv) 명시적 finite-step trust-region 곡선, (v) 실제 full-support bandit에서의 무한 상대 비용·경계 불연속이다. 이들은 과거 allocation pilot의 수치 우위에 의존하지 않는다.

남은 문제는 “증명이 없어서”가 아니다. 안전 cone은 ORPO와 같고, projection·scalarization은 표준 최적화 구조이므로, 이 정리 묶음이 기존 canonical reward geometry 및 robust optimization의 즉각적인 특수화보다 얼마나 나아가는지 입증해야 한다. 알려진 q/P에서 계산 가능한 정리와 미지 모델에서 안전한 학습 알고리즘은 다르다. 현 시점에 새로운 학회 논문 핵심을 확보했다고 확정하지 않는다. 그렇다고 위 명제를 모두 “표준이므로 성과 없음”으로 지우지도 않는다. 이제 구체적인 정리와 반례를 놓고 선행 대조와 하나의 후속 알고리즘 목표를 정할 수 있다.

재현 산출물은 같은 폴더의 `theory_safe_regret.py`와 `theory_safe_regret.json`이다. 전체 상관 최댓값은 grid가 아니라 pair별 analytic stationary point를 포함해 계산한다. rational endpoint 검사는 exact arithmetic을 사용한다. 환경 샘플 생성과 정책 학습 횟수는 모두 0이다.
