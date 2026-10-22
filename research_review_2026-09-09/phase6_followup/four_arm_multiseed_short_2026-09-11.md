# Phase 6 네 조건 5-seed 단기 검증

## 결론

actor 붕괴는 막았지만, 40k-step 안정화 fine-tuning은 일반화되는 성능 향상을 만들지 못했다. 새 validation seed에서는 20개 run 중 17개가 공통 초기 정책을 선택했다. 선택된 세 fine-tuned 정책도 새 test seed에서는 평균적으로 초기 정책보다 좋아지지 않았다.

이 결과는 기존 Phase 6의 2M-step RDDPG+DR 정책이 실패했다는 뜻이 아니다. 서로 다른 질문에 대한 결과다.

- 기존 Phase 6: 충분히 긴 학습으로 최종적으로 좋은 정책을 얻을 수 있는가?
- 이번 단기 검증: 동일 초기 정책에서 40k step만 fine-tuning해 DR·학습 적대자·eta의 효과를 분리할 수 있는가?

첫 질문에는 기존 결과가 `예`라고 답한다. 두 번째 질문에는 이번 결과가 `아니오`라고 답한다.

## 프로토콜

- 정책 학습 seed: 1~5
- 조건: clean, DR-only, RARL+DR(eta=0), RDDPG+DR(eta=2)
- 공통 clean TD3 actor·critic 초기화
- actor 동결 20k, 총 40k gradient step
- actor LR `1e-5`, update 주기 20
- anchor coefficient 1000, gradient clip 1, residual scale 0.05
- checkpoint 선택: 새 validation seed `820000..820009`
- 최종 평가: 새 test seed `920000..920019`

20개 학습 run은 모두 수치 오류 없이 완료됐다.

## Checkpoint 선택

| seed | clean | DR-only | RARL+DR | RDDPG+DR |
|---:|---:|---:|---:|---:|
| 1 | init | init | init | 40k |
| 2 | init | init | init | init |
| 3 | init | init | init | init |
| 4 | init | 40k | init | init |
| 5 | init | 35k | init | init |

모든 선택 checkpoint의 validation 종료율은 0%였다. 따라서 초기 정책 선택은 붕괴 때문이 아니라 fine-tuning 비용이 더 높았기 때문이다.

## Test 집계

아래 값은 5개 정책 seed의 평균이며, 각 정책은 동일한 test episode 20개를 사용했다.

| 조건 | clean J | uniform J | delayed J | reverse J | 네 조건 평균 |
|---|---:|---:|---:|---:|---:|
| clean | 22,715 | 31,674 | 25,905 | 29,123 | 27,354 |
| DR-only | 22,282 | 32,158 | 26,981 | 29,512 | 27,733 |
| RARL+DR | 22,715 | 31,674 | 25,905 | 29,123 | 27,354 |
| RDDPG+DR | 22,497 | 31,918 | 26,350 | 29,341 | 27,527 |

네 조건 모두 엄격한 mission success는 0%였다. 평균 종료율은 시나리오에 따라 0~20%였고, 구성요소별로 일관된 개선은 없었다.

Seed별 네 시나리오 평균의 paired 차이는 다음과 같다. 음수일수록 앞 조건이 좋다.

- DR 효과 B−A: `[0, 0, 0, +1121, +774]`, 평균 `+379`
- 학습 적대자 효과 C−B: `[0, 0, 0, −1121, −774]`, 평균 `−379`
- eta 효과 D−C: `[+864, 0, 0, 0, 0]`, 평균 `+173`

대부분의 차이가 0인 이유는 selector가 동일한 초기 actor를 골랐기 때문이다. Fine-tuned 정책이 선택된 seed에서는 validation의 작은 이득이 test에서 유지되지 않았다. 10-episode validation의 선택 잡음도 확인됐다.

## 다음 결정

이 안정화 pilot을 더 미세 조정하는 것은 논문의 중심 결과와 멀어진다. 기존 Phase 6이 성공한 학습량은 2M step이고 actor·critic을 처음부터 함께 학습했다. 공정한 인과 비교도 같은 장기 조건으로 수행해야 한다.

다음 실험은 네 조건을 모두 다음 공통 규약으로 다시 학습하는 것이다.

- 2M gradient step, 5 seed
- from-scratch actor·critic
- 동일한 single-Q, privileged critic, 환경, DR 비율, 학습 예산
- 수정된 실행 공격 semantics 사용
- clean / DR-only / RARL+DR eta=0 / RDDPG+DR eta=2
- checkpoint 선택과 test seed 완전 분리

이 장기 실험 전까지 논문에서 안전하게 말할 수 있는 내용은 “기존 RDDPG+DR 정책이 평가상 가장 좋았다”까지다. 그 우위를 H-infinity 항의 독립 기여로 귀속하면 안 된다.
