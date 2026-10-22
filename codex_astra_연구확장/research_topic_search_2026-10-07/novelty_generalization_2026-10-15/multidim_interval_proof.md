# 두 미지 전이행의 연속 box 구간 계산

작성일: 2026-10-15. 소유 파일은 `multidim_interval.py`, 본 문서, `multidim_interval_selftest.py/json`이다. 이전 단계의 동결 파일은 변경하지 않았다. 본 구현과 검산에는 새 환경 전이 쿼리가 없다.

## 1. 입력과 범위

두 상태, 상태마다 두 행동, 고정된 초기분포와 할인율을 다룬다. `Pcoeffs[k,s,a,next]`는 각각 `1,t0,t1`의 계수이며 shape은 `(3,2,2,2)`이다. 공개 box 전체에서 전이가 확률행이고, 기준 정책 및 초기분포는 full support이며, `0 < gamma < 1`이어야 한다. 기준 정책의 occupancy와 원시 proxy의 표준편차에 양의 구간 하한이 없으면 함수가 오류를 반환한다. 실제 실험의 두 미지행은 첫 행 `.2+t0`, 마지막 행 `.8+t1`이며 두 축은 각각 `[-.03,.03]`이다.

API는 다음과 같다. `parameter_box=((lo0,hi0),(lo1,hi1))`이고 `rs`는 `[0,1)`의 상관계수 배열이다. `full_safety_lower/upper`는 `min(rs)`부터 `max(rs)`까지 **모든** 상관계수에 대한 최소 utility를 감싼다.

```python
utility_bounds(Pcoeffs,raw,ref,rho,gamma,pi,parameter_box,rs)
normalization_remainder(Pcoeffs,raw,ref,rho,gamma,parameter_box,rs,
                        nominal_parameters=None)
critical_bounds(Pcoeffs,raw,ref,rho,gamma,parameter_box)
```

모든 후보는 동일한 고정 stationary policy를 각 실제 전이모델에 배포한 것으로 평가한다. 후보 정책과 기준 정책의 실제 occupancy가 모두 변한다. 알려진 q, 고정 proxy 정규화, 정확한 critical calibration을 가정하지 않는다.

## 2. 양의 분모 tensor Bernstein 범위

사각형을 단위 정사각형으로 옮기고 다항식 N,D를 동일한 축별 차수의 tensor Bernstein basis로 표현한다. 계수를 각각 n_ij,d_ij라 하고 모든 d_ij가 양수라면

`N(t)/D(t) = sum_ij [d_ij B_ij(t)/D(t)] [n_ij/d_ij]`.

대괄호 첫 항들은 음이 아니고 합이 1이다. 따라서 계수 비율들의 최솟값과 최댓값은 사각형 **전체**에서의 연속 함수 범위다. 이 성질은 내부 정지점의 위치나 수를 요구하지 않는다. 구현은 독립 다항식 convolution과 power-to-Bernstein 변환을 사용한다. 양의 분모 계수를 확인할 수 없으면 추측값을 반환하지 않고 오류를 낸다.

여기에 사용되는 분모는 양의 affine 함수들의 곱이다. 고정 정책의 상태 1 mass를 `d_pi=N_pi/D_pi`라 하면

`N_pi=(1-gamma)rho1+gamma T01`,

`D_pi=1-gamma(T11-T01)`.

확률 전이에 의해 `D_pi >= 1-gamma`, `N_pi >= (1-gamma)rho1`, `D_pi-N_pi >= (1-gamma)rho0`이다. 각 affine 인자의 Bernstein 계수는 box 꼭짓점의 값이므로 양수다. 곱과 차수 상승은 이 양의 계수 성질을 보존한다. 이는 아래 x, chi 계산의 분모에도 적용된다.

양의 분모 affine 비율의 각 좌표별 도함수 부호는 그 좌표에 의존하지 않는다. 각 축을 차례로 끝점으로 옮길 수 있으므로 `d_pi`와 `d_ref`의 극값은 꼭짓점에 있다. 이 경우 더 날카로운 꼭짓점 범위를 사용한다. `parameter_critical_points` 반환값은 이 mass 계산에 사용하는 꼭짓점 목록이며 일반 rational 함수의 모든 정지점 목록이라는 뜻이 아니다.

## 3. 변하는 q, sigma와 후보 utility

기준 occupancy는 `q_sa=d_ref(s) ref(a|s)`다. 원시 proxy의 상태별 1차/2차 모멘트가 고정되어 있으므로 평균은 `d_ref`에 affine하고 분산은 concave quadratic이다. 분산의 최솟값은 두 끝점, 최댓값은 끝점 또는 포함되는 꼭짓점에서 얻는다. 이 값들로 q와 sigma 구간을 감싼다.

`z=(mu-q)/sqrt(q)`, `v=sqrt(q)(raw-Eq raw)/sigma`, `x=v'z`, `y=||z-xv||`라 하자. 고정 정책에 대해

`x=(E_mu raw-E_q raw)/sigma`,

`chi=||z||²=C0(1-d_pi)²/(1-d_ref)+C1 d_pi²/d_ref-1`,

`Cs=sum_a pi(a|s)²/ref(a|s)`.

x의 분자는 분모 `D_pi D_ref`의 rational 함수다. chi의 분모는 `D_pi² N_ref(D_ref-N_ref)`다. 위 Bernstein 결과로 각 rational 범위를 구하고 양의 sigma 구간으로 나누며, `y²=chi-x²`를 사용한다. 종속성을 버리면 구간이 느슨해질 수 있지만 포함 관계는 유지된다. 기준 정책과 정확히 같은 배열인 경우 실제 `mu=q`이므로 x,y,chi,utility를 구조적으로 0으로 반환한다. 근접 정책을 기준 정책으로 간주하는 tolerance shortcut은 사용하지 않는다.

`F_r=r x-sqrt(1-r²)y`에서 r은 음이 아니므로 x,y 구간으로 각 r의 상하한을 구한다. 전체 r 최소는 x가 음이 아니면 왼쪽 끝점, x가 음수이면 `r=-x/hypot(x,y)`를 공개 r 구간으로 자른 점에서 얻는다. 이 공식을 `(x_lower,y_upper)`와 `(x_upper,y_lower)`에 각각 적용하면 실제 full-correlation 최소를 감싼다.

## 4. 모든 simplex occupancy에 공통인 정규화 오차

`w=(raw-Eq raw)/sigma`, `v=sqrt(q)w`라 하고

`B=diag(1/sqrt(q))-v w' - sqrt(q) 1'`

로 두면 합이 1인 임의의 비음수 mu에 대해

`F_r(q,mu)=r w'mu-sqrt(1-r²)||B mu||`.

q와 sigma 구간에서 w와 B의 성분 구간을 얻는다. nominal 점의 w0,B0에 대해

`|F_r(q,mu)-F_r(q0,mu)| <= r max_i|w_i-w0_i| + sqrt(1-r²) max_j||(B-B0)[:,j]||`.

이는 mu의 simplex convex combination과 norm의 삼각부등식에서 따른다. 반환된 `remainder`는 후보나 학습 데이터에 의존하지 않고 **모든 simplex mu에 공통**이다. 따라서 명목 모델의 전역 supporting plane에 이 remainder를 더하는 것이 정당하다. 실제 전이모델에서 가능한 occupancy만으로 범위를 제한하지 않는다.

## 5. 정확 critical 약속을 쓰지 않는 s,c 범위

flow 행렬을 `E=state_indicator-gamma P`라 하자. 기준 occupancy는 `E q=(1-gamma)rho`를 만족한다. `h=E1-(1-gamma)rho1 1`로 두면 `sqrt(q)h`는 `sqrt(q)`에 직교하고, `E diag(sqrt(q))`의 row space는 이 두 방향으로 생성된다. v 역시 `sqrt(q)`에 직교하므로 row-space projection 길이는

`s=|sum_i q_i raw_i h_i| / [sigma sqrt(sum_i q_i h_i²)]`, `c=sqrt(1-s²)`.

분자의 signed moment와 분모 normal power는 각각 q의 mass 비율을 포함한 rational polynomial이다. Bernstein 범위와 양의 분모 구간을 적용해 `s_lower/upper`, `c_lower/upper`를 구한다. 이는 실제 q 및 proxy normalization을 사용하며 s가 고정 공개 상관계수와 같다고 가정하지 않는다. 따라서 cone 상한 `max(0,r*c_upper-sqrt(1-r²)*s_lower)*Z`에 사용할 수 있다.

## 6. 검증과 수치적 한계

`multidim_interval_selftest.json`에는 18개 box, 26개 정책, 66,300개 실제 flow 배포, 임의 simplex와 상관계수의 3,019,200개 비교, 별도 generic rational의 43,350개 비교가 기록되어 있다. 넓은 box, 작은 box, 한 축 singleton, 점 box, deterministic/near-reference 정책을 포함한다. 실제 occupancy는 독립 full discounted-flow 선형계로 계산했고 s는 QR row-space projection으로 별도 확인했다. 연속 포함 관계의 근거는 §2–5이며 밀집 검산 자체가 증명은 아니다.

계산은 float64이고 outward guard와 `nextafter`를 사용한다. 이는 수치적 안전장치이며 모든 연산을 directed rounding으로 수행한 machine-checked enclosure라는 주장이 아니다. 본 모듈은 `formal_directed_rounding_proof=False`를 반환한다. 공통 helper를 사용하는 후속 raw-data 감사는 완전히 독립된 두 번째 interval 알고리즘의 검증과 구분해야 한다. 실험 범위 밖의 높은 차원, 더 많은 상태, 분산이 0에 가까운 proxy로의 일반화를 주장하지 않는다.
