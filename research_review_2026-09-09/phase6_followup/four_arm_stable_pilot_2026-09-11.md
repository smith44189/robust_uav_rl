# Phase 6 네 조건 안정화 pilot 결과

## 목적과 범위

기존 Phase 6 최종 정책의 성능을 부정하는 실험이 아니다. 기존 `long5_druni_s4`는 별도 held-out 평가에서 clean과 공격 조건 모두 clean TD3보다 우수했다. 이 실험은 동일한 초기 actor·critic과 동일한 학습 안정화 규칙 아래에서 다음 기여를 분리하기 위한 1-policy-seed engineering pilot이다.

| 조건 | 의미 |
|---|---|
| A `clean_sq` | 공격·DR 없음 |
| B `dr30_sq` | 30% uniform DR |
| C `rarl30` | 30% DR + 학습 적대자, eta=0 |
| D `rddpg30` | 30% DR + 학습 적대자, eta=2 |

공통 설정은 clean TD3 actor·critic warm-start, critic-only 20k step, actor LR `1e-5`, actor update 주기 20, gradient clip 1, 초기 정책 residual scale 0.05, anchor coefficient 1000, 총 40k step이다. Validation seed 10개로 checkpoint를 선택하고 별도 test seed 20개로 평가했다.

## 선택 결과

모든 조건에서 초기 checkpoint가 아닌 fine-tuned checkpoint가 선택됐다. 이전 실험의 actor 전면 붕괴는 해소됐다.

| 조건 | 선택 step | validation 종료율 | validation 평균 J_user |
|---|---:|---:|---:|
| A clean | 40k | 0% | 25,836 |
| B DR-only | 30k | 0% | 24,103 |
| C RARL+DR | 40k | 0% | 23,681 |
| D RDDPG+DR | 35k | 0% | 23,817 |

## Test 결과

| 조건 | clean | uniform | delayed | reverse | 네 시나리오 평균 |
|---|---:|---:|---:|---:|---:|
| A clean | 25,010 | 32,739 | 32,379 | 29,417 | 29,886 |
| B DR-only | **18,518** | **27,746** | 25,638 | **24,726** | **24,157** |
| C RARL+DR | 17,890 | 28,874 | **25,234** | 25,128 | 24,282 |
| D RDDPG+DR | 19,746 | 30,409 | 27,526 | 26,691 | 26,093 |

모든 조건의 엄격한 mission success는 0%였다. 따라서 성공률을 근거로 우열을 주장할 수 없고, 현재 차이는 추종 비용과 종료율에 관한 것이다.

동일한 20개 episode의 paired 비교 결과는 다음과 같다.

- A→B, DR 효과: 10개 전체 시나리오 pooled 평균 J_user가 4,150 감소했고 bootstrap 95% 구간은 `[-5,998, -2,579]`였다. clean은 26.0%, uniform은 15.3% 감소했다.
- B→C, 학습 적대자 추가 효과: pooled 평균은 128 감소, 95% 구간 `[-936, 647]`로 사실상 구분되지 않았다.
- C→D, eta=2 효과: pooled 평균은 1,536 증가, 95% 구간 `[953, 2,134]`였다. 이 seed와 설정에서는 eta가 성능을 악화했다.

## 해석

이 pilot이 지지하는 가장 강한 설명은 **기존 Phase 6 성능의 핵심 기여가 uniform DR일 수 있다**는 것이다. 학습 적대자의 독립 기여는 확인되지 않았고, eta=2의 H-infinity 항은 이 비교에서 도움을 주지 않았다.

그러나 정책 학습 seed가 하나이므로 알고리즘 수준의 결론으로 쓰면 안 된다. 다음 다중 seed 실험에서 같은 방향과 불확실성이 재현되는지 확인해야 한다. 또한 scripted attack 평가는 worst-case certificate가 아니므로, 선택된 정책에 독립 best-response 공격자 평가도 필요하다.

기존 Phase 6의 우수한 `long5_druni_s4` 성능은 여전히 유효하다. 다만 이 결과만으로 그 성능을 RDDPG 또는 H-infinity 항의 독립 효과라고 귀속할 수 없다는 제한이 더 분명해졌다.
