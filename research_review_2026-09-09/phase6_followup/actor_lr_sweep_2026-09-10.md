# Phase 6 actor learning-rate 안정성 실험

## 실험 설정

- 대상: `RDDPG + 30% uniform DR`, `eta=2`
- 공통 초기 정책: `long5_td3_s3/checkpoints/selected.pt`
- 총 환경 step: 100,000
- actor 동결: 최초 50,000 step
- actor learning rate: `3e-6`, `1e-5`, `3e-5`
- checkpoint: 10,000 step 간격
- 선택용 validation: seed `620000..620009`, clean/uniform/delayed/reverse 각 10 episode
- 선택 규칙: mission success 최대, 종료율 최소, `J_user` 최소, 동률이면 이른 checkpoint

## 결과

세 실험 모두 학습 프로세스와 평가가 정상 종료됐다. 그러나 세 learning rate 모두 actor 업데이트가 시작된 뒤 첫 평가 checkpoint인 60,000 step부터 정책이 붕괴했다. 선택기는 세 실험 모두 0-step 공통 초기 정책을 선택했다.

| actor LR | 선택 checkpoint | 0-step 평균 종료율 | 60k 평균 종료율 | 100k 평균 종료율 | 0-step 평균 J_user | 60k 평균 J_user | 100k 평균 J_user |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3e-6 | 0 | 5.0% | 100% | 100% | 25,674 | 42,381 | 57,603 |
| 1e-5 | 0 | 5.0% | 100% | 85.0% | 25,674 | 53,036 | 46,795 |
| 3e-5 | 0 | 5.0% | 100% | 100% | 25,674 | 64,967 | 54,157 |

`3e-6`에서도 60k에 네 validation 시나리오 모두 종료율 100%가 됐다. 따라서 기존 `1e-4`가 너무 컸다는 설명만으로는 붕괴를 설명할 수 없다. actor가 움직이기 시작한 직후부터 실패가 발생했고, critic loss와 Q scale도 이후 계속 커졌다. 현재 증거는 warm-start actor를 새로 학습한 critic의 불안정한 action gradient가 빠르게 훼손하는 문제와 일치한다.

## 판단

이 상태로 네 조건의 본 실험을 돌리면 모든 조건에서 초기 checkpoint가 선택되거나 붕괴한 정책끼리 비교될 가능성이 높다. 그러면 DR, adversarial training, `eta`의 효과를 분리할 수 없다.

다음 실험은 learning rate를 더 줄이는 sweep보다 공통 actor 안정화 규칙을 먼저 검증해야 한다. 우선순위는 다음과 같다.

1. 초기 정책에 대한 trust-region 또는 behavior-cloning anchor를 actor loss에 추가한다.
2. actor gradient clipping과 낮은 actor update 빈도를 적용한다.
3. 1k~2k step 간격으로 clean/uniform validation을 수행해 첫 붕괴 지점을 찾는다.
4. 최소 한 개의 fine-tuned checkpoint가 초기 정책의 종료율을 유지하면서 비용을 낮출 때만 네 조건 pilot으로 넘어간다.

네 조건은 최종적으로 `clean/no-DR`, `DR-only`, `RARL+DR eta=0`, `RDDPG+DR eta=2`이며, 마지막 조건이 주 실험군이다. 네 조건 모두 같은 초기 정책과 같은 안정화 규칙을 사용해야 한다.
