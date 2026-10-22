# 기여 범위 독립 점검

2026-10-14. 기존 정리·코드·관측자료를 읽은 범위 검토이며 새 환경 표본, 학습, 문헌 검색은 수행하지 않았다. 원래 산출물은 수정하지 않았다.

**현재 확보한 핵심은 조건부 이론 결과다.** 같은 known fixed-critical class의 두 모델 사이에서, 축 위 정책으로 제한하지 않은 nominal 근사 안전 정책의 실제 배치 오차를 `A sqrt(eta) epsilon_P + D epsilon_P²`로 통제했다. 이어 전역 regret 최적 정책의 양의 axial floor, occupancy 수준의 안전 예산 축소, 모델에 따라 바뀌는 전체 비교값을 연결하여 **동일한 참모델의 전체 eta-safe 최적값** 대비 성능을 증명했다. 이는 이전 최대 안전 축 정책의 `O(sqrt(eta))` 비교값 근사 비용을 그대로 남긴 결과보다 강하다. 다만 신규성 판정, 일반적으로 효율적인 알고리즘, 최적 상수까지 확보한 것은 아니다.

## 일반 상계는 실용 표본 수를 뒷받침하지 않는다

`geometry_safe_transfer_checks.json`의 작은 2상태 예제에서도 보수적 상수가 크다. 저장된 일반 전달 예제는 `a0=.1`에서 A≈151,672, D≈149,735,567이다. 같은 공개 floor를 전체 최적 정책에 맞는 `a0=sqrt(q0)/2≈.2400`으로 바꿔도 A≈63,190, D≈62,382,785다. eta=.003에서 안전 예산의 절반만 오차에 쓰려면 이 상계는 모델오차 약 `4.30e-7` 이하를 요구한다.

4개 행, 2개 상태, 실패확률 .05의 단순 행별 Hoeffding 반경에 이를 넣으면 행당 약 `6.24e13` 관측이다. empirical model을 critical class로 minimum-distance projection하여 오차가 두 배 되는 일반 구성에서는 행당 약 `2.50e14`까지 커진다. 이는 **해당 충분상계의 보수성을 보이는 계산**이며, 필요한 표본 수의 하한도 아니고 실제 prototype의 관측량도 아니다. 실제 성능 보장까지 넣으면 더 엄격해질 수 있다. 따라서 `O(eta^-1+epsilon^-2)` 표기만으로 일반 changing-q MDP에서 실용적인 PAC 알고리즘이 완성됐다고 쓸 수 없다.

## 상·하한이 실제로 일치하는 범위

| 항목 | 확보한 범위 |
|---|---|
| 일반 상계 | 고정 critical class, 공개 support/variance floor, class 안의 모델 추정, 전역 전체-regret constrained solve 또는 인증된 그 오차. 고정 class 상수 아래 충분 의존도 `eta^-1+epsilon^-2`. |
| 기존 하계 | 특정 2상태 2행동 orientation family, c=ell=1/sqrt(2), h=.9, gamma=.8. 모든 stationary stochastic 출력과 적응적 generative queries를 포함. |
| 일치하는 부분 | 이 orientation family를 포함하는 class에서, 고정된 작은 성능 허용오차 epsilon에 대한 worst-case eta 의존도. delta<=1/4이면 `eta^-1 log(1/delta)`. |
| 아직 없는 부분 | eta–epsilon 공동 최적 하계, epsilon^-2 항의 필요성, 차원·discount·support·correlation-gap 최적 의존도, 모든 임계값과 모든 class에서의 matching minimax 정리. |

기존 하계의 명시적 정규화 범위는 eta<=1/160000, epsilon<=1/20이다. bounded scale .2에서는 eta_real<=1/800000, epsilon_real<=.01이다. hard model은 eta에 따라 움직이며, 모든 고정 모델의 instance-wise 하한은 아니다. 새 upper proof는 최대 축 upper에 있던 별도의 eta–epsilon 조건을 제거했지만, 이 사실이 하계의 범위를 넓히지는 않는다. known constant q를 추가로 줘도 어려운 하계이므로, unknown varying-q를 허용하는 더 큰 class가 그 family를 포함하면 하계를 적용할 수 있다.

## Exact critical 가정의 의미

두 모델이 동일한 critical class에 있다는 조건은 편의적인 표기 이상의 역할을 한다. 양의 안전 축에서 1차 미분이 사라지는 구조를 유지시켜 위 혼합 차수의 전달식을 만든다. 임의 empirical model은 이 class 밖에 있을 수 있으므로 자동 적용되지 않는다. exact class membership을 유한 noisy 자료만으로 무조건 검증할 수 있는 것도 아니다. 공개 모델족 약속 또는 별도로 정당화된 구조가 필요하다.

이는 모든 유용한 안전학습에 exact criticality가 필수라는 뜻은 아니다. 작은 알려진 calibration defect를 포함하는 확장은 가능하지만 추가 항과 계수를 계산해야 한다. 앞선 normal-family 결과는 폭이 O(eta)인 tube에도 더 어려운 사례가 들어갈 수 있음을 보여 줬다. 따라서 현재 정리에서 class 조건을 지우거나, 계수를 확인하지 않고 approximate critical에도 같은 rate라고 일반화하면 안 된다.

## 구조화된 finite certificate가 보여 준 것

현재 `run_01/results.json`은 **연속인 하나의 orientation parameter family**를 다룬다. 단순히 유한 theta grid에서 통과한 결과가 아니라, 모델 신뢰구간 전체의 analytic enclosure와 비교값 LP bounds, correlation-grid 오차를 함께 사용한다. q=.25가 알려져 있으며 변하지 않는다. 이 실험은 일반 changing-q 상수를 사용하거나 일반 critical-class projection을 구현한 실험이 아니다. 후보 bank도 전역 nominal optimizer로 간주하지 않고, 각 후보에 대한 별도의 전체 최적값 gap certificate로 평가한다.

보고된 40개 실행 모두 geometry-selected 정책과 단순 nominal-half 정책이 같은 최종 관측량에서 joint finite certificate를 얻었다. 따라서 **적응적 후보 선택의 우월성이나 표본 절감은 입증되지 않았다.** 최대 축 정책은 실제 안전성 40/40, population sufficient success 16/40, 명확한 성능 실패 8/40이며 나머지 16개를 실패로 세면 안 된다. 이 차이는 축 밖 정책의 유용성을 지지하지만 geometry bank가 단순 half-budget보다 우수하다는 증거는 아니다.

이 실험의 정규화 eta=.003, epsilon=.02는 이전 최대 축 충분조건 eta<=epsilon²/16보다 120배 큰 eta다. 충분조건 밖이라는 사실 자체가 실패를 뜻하지는 않으며, 별도의 population bounds가 위 8개 실패를 확인한다. 통계 보장은 각 theta-seed 실행의 사전 지정 checkpoint 전체에 대한 .95이고, 40개 실행을 동시에 .95로 덮는 주장은 아니다. 통계적으로 유한 표본인 것과 float64 계산이 형식적 directed-rounding 증명인 것도 구별해야 한다.

## 최종 판단

논문 후보의 중심으로 방어 가능한 것은 **실제 MDP 배치와 moving reference normalization을 포함한 구조별 전달 정리, 동일 eta-optimum 성능 비교, 그리고 제한된 모델족에서 유효한 인증의 실현 가능성**이다. confidence-set 최적화, 안전 여유분 조정, 일반적인 2차 오차 원리 또는 eta 지수만을 새로운 것으로 내세우는 것은 현재 근거로 정당화되지 않는다. 기존 문헌 범위 감사 역시 이러한 구성요소의 선행을 확인했다.

현재는 구체적인 증명과 유한 표본의 구조화된 positive control이 있는 이론 중심 후보로 평가한다. **일반 실용 알고리즘, 새 joint minimax rate, 적응적 선택의 실험적 우월성, top-tier 논문 기여의 완성**으로 평가하지 않는다. 다음 기여 판단은 좁고 명시적인 선행 정리와의 차별성, 구조 가정의 활용 가치, 보수적 일반 상수 없이 인증할 수 있는 더 넓은 class에 달려 있다. 이 검토는 추가 실험 착수를 요구하거나 승인하는 문서는 아니다.
