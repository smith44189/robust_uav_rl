# H∞ + log-barrier 강화학습 연구 현황 및 인계 보고서

작성 기준일: 2026-09-16  
문서 성격: 다른 컴퓨터·새 Codex 대화에서 연구를 이어가기 위한 독립적인 현황 보고서  
범위: 연구 목적, 구현 정의, 주요 실험과 한계, 최신 방향 전환, 재현·인계 절차

> 이 문서만으로 연구의 맥락과 현재 판단을 이해할 수 있도록 작성했다. 실제 재현에는 아래에 명시한 코드·설정·결과 파일도 필요하다. 과거 대화를 알고 있다고 가정하지 않는다. 여기서 “확인”은 해당 실험 조건에서의 관찰 또는 명시한 수학적 조건에서의 확인이며, 일반적인 성능 보장이나 게재 가능성의 확정을 뜻하지 않는다.

## 1. 핵심 요약

### 1.1 연구 목적과 사용자의 의사

최종 목적은 RL 관련 저널·학회에 투고할 수 있는, 설명 가능하고 재현 가능한 기여를 만드는 것이다. 출발점은 H∞ disturbance attenuation과 log-barrier의 결합이다. 그러나 특정 목적식이나 기존 구현을 반드시 유지해야 하는 것은 아니다. 사용자는 다음 방향에 동의했다.

- reward convention으로 용어와 부호를 통일한다.
- 단순히 두 기법을 결합했다는 사실보다 실제 개선과 그 이유를 중요하게 본다.
- 파라미터·학습 길이·seed 부족 때문에 성급히 실패를 선언하지 않는다.
- 반대로 유리한 seed나 환경만 골라 성공으로 포장하지 않는다.
- 명확한 가설을 작은 문제에서 검증한 뒤 큰 RL 실험으로 확장한다.
- 필요하면 로컬 GPU를 사용하되, 작은 검증까지 GPU를 사용할 필요는 없다.

log-barrier의 주 참고 논문은 지도교수님 연구실 논문이다. 따라서 그 논문과 무엇을 공유하고 무엇을 변경하는지 명확히 설명해야 한다. 새 방향은 기존 논문의 단순 재현·확장이 아니라 제약 대상 자체를 바꾸는 후보 설계이다.

### 1.2 현재 가장 정확한 결론

1. **기존 H∞+Bellman-barrier 결합의 안정적이고 고유한 추가 이점은 아직 확보하지 못했다.**
2. Walker2d에서 H∞+barrier가 barrier 단독보다 좋은 관찰은 있었지만, random disturbance 학습도 좋은 성능을 보였다. 따라서 이를 H∞ adversary만의 기여라고 주장할 수 없다.
3. Hopper에서는 학습 붕괴·행동 포화가 반복되었고, 여러 안정화 변경이 일부 지표를 개선했지만 신뢰할 만한 성공으로 이어지지는 않았다.
4. 고정 critic·선형 회귀 진단에서도 barrier가 더 좋은 정책 정보를 준다는 일관된 증거를 얻지 못했다. 선형 회귀의 초기 5-seed 긍정 결과는 새 20-seed 검증에서 재현되지 않았다.
5. 그렇다고 모든 H∞+barrier 설계가 불가능하다는 결론은 아니다. 서로 다른 문제·목적식·barrier를 시험했기 때문에 범위를 구분해야 한다.
6. 최근에는 **Bellman Q 상한 대신 외란 억제 조건을 직접 제약하는 방향**으로 전환했다. 정확한 선형 모델에서의 수식·구현 검증은 통과했지만, 데이터 기반 RL의 성능 개선과 신규성은 아직 검증하지 않았다.

### 1.3 진행 상태

| 항목 | 상태 | 의미 |
| --- | --- | --- |
| 기존 MuJoCo 실험·안정화·critic 진단 | 주요 결과 확보 | 긍정·부정 결과 모두 보존 |
| 선형 noisy-Q 회귀 새 20-seed 검증 | 완료 | 초기 개선 재현 실패 |
| 새 방향의 가까운 선행연구 점검 | 1차 완료 | 상당한 중복 발견, 신규성 판단은 미완료 |
| 정확한 모델의 직접 외란 제약 검증 | 완료 | 32개 설정, 다섯 검증 조건 통과 |
| 제한된 데이터·모델 오차를 고려한 새 알고리즘 | 미실행 | 아직 설계·차별성 검토 단계 |
| 새 방향의 신경망·MuJoCo 장기 학습 | 미실행 | 작은 검증을 통과한 뒤 진행 |

이 보고서를 작성하면서 새 학습은 실행하지 않았다. 최신 연구 단계에서도 장기 백그라운드 학습을 새로 시작하지 않았다. 다른 컴퓨터에서 재개할 때 실행 중인 프로세스가 있다고 가정하지 말고 실제 상태를 확인해야 한다.

## 2. 용어와 지표: 혼동하면 안 되는 것

### 2.1 기본 기호와 reward 부호

| 기호 | 의미 |
| --- | --- |
| \(s\), \(x\) | 상태; 선형 예제에서는 스칼라 상태 \(x\) |
| \(u\) | 제어 정책(user actor)의 행동 |
| \(w\), \(\hat w\) | 외란; 실제 실험에서는 정규화 단위를 명시해야 함 |
| \(y\) | 위치·각도·속도 오차, 제어입력 등으로 정의한 성능 출력 |
| \(\gamma\) | 할인율; 주요 실험에서 0.99 |
| \(\kappa\) | H∞ 외란 감쇠 수준; 작을수록 엄격한 기준이며 run 안에서 고정 |
| \(\tau\) | barrier 가중치; \(\kappa\)와 다른 파라미터 |
| \(Q\) | 누적 reward의 행동가치 함수 |
| \(S\) | 새 방향의 storage function; 에너지 부등식을 위한 함수이며 reward-Q와 구분 |

기본 정의는 다음과 같다.

\[
r_{\rm task}=-\|y\|^2,\qquad
r_\kappa=r_{\rm task}+\kappa^2\|\hat w\|^2.
\]

기존 zero-sum game에서는 user가 누적 robust reward를 최대화하고 adversary가 최소화한다. 외란 항의 **플러스 부호**는 잘못된 것이 아니다. reward를 최소화하는 adversary가 과도하게 큰 외란을 쓰는 것을 억제한다.

실패 페널티가 있는 실험에서는 task reward에 실패를 반영한 추가 음의 항이 포함된다. 따라서 그 출력 에너지는 순수 물리 오차만의 에너지가 아니라 실패를 반영한 평가량이다.

### 2.2 입력 외란 에너지와 출력 에너지는 다르다

- 외란 에너지: 외부에서 주입한 외란의 제곱 크기를 시간에 따라 누적한 값.
- 출력 에너지: 그 상황에서 발생한 오차·제어입력 등을 제곱하여 누적한 값.
- 출력 에너지는 외란의 크기 자체가 아니다. 같은 외란을 받아도 제어기가 좋으면 출력 에너지가 작을 수 있다.
- 여기서 에너지라는 표현은 신호의 제곱합을 뜻하며 반드시 SI 단위의 물리적 에너지(J)인 것은 아니다.

일반적인 평가 형태는 다음과 같다.

\[
E_y=\sum_t\gamma^t\|y_t\|^2,\quad
E_w=\sum_t\gamma^t\|\hat w_t\|^2,\quad
g_{\rm emp}=\sqrt{E_y/E_w}.
\]

| 지표 | 어느 쪽이 좋은가? | 해석상 주의 |
| --- | --- | --- |
| Task return | 높을수록 좋음; 음수라면 덜 음수 | 실패 처리·출력 정의가 같아야 비교 가능 |
| Robust return | 같은 \(\kappa\)·외란 에너지 조건에서 높을수록 좋음 | 외란이 커져 플러스 항이 증가한 것을 정책 개선으로 오해하지 않음 |
| Benchmark return | 높을수록 좋음 | Gymnasium 원래 reward; task reward와 다름 |
| Empirical gain | 동일 정의·조건에서 낮을수록 좋음 | 유한 시험의 비율이지 전 외란에 대한 H∞ norm 증명은 아님 |
| 실패율 | 낮을수록 좋음 | 고정 평가 길이 및 실패 정의 필요 |
| Reward CVaR-10% | 하위 10% reward 평균이 높을수록 좋음 | 10회 평가의 하위 10%는 사실상 한 회이므로 불확실성이 큼 |
| Critic gradient norm | 일률적으로 높거나 낮다고 좋은 것이 아님 | 폭증은 불안정, 거의 0은 수렴 또는 포화·학습 정지를 뜻할 수 있음 |
| Bellman 위반율 | 같은 제약 정의에서는 낮을수록 제약에 부합 | 좋은 행동 선택·생존·높은 return을 자동으로 의미하지 않음 |

zero disturbance에서는 분모가 0이므로 gain을 정의하지 않는다. 초기 오차가 있으면 그것이 만든 출력 에너지도 있으므로, 단순한 gain 비율을 바로 외란 증폭률의 보장으로 읽어서는 안 된다.

### 2.3 세 가지 서로 다른 “경계”

1. 상태 경계: CartPole의 넘어짐 또는 Hopper/Walker의 health 조건 등.
2. Bellman LP 경계: critic의 Bellman 부등식 slack이 0에 가까운 지점.
3. 새 외란 억제 제약 경계: 허용한 에너지 증폭 수준에 가까운 정책.

이 세 경계는 다르다. Bellman log-barrier가 상태 안전 경계를 직접 보장한다고 주장하지 않는다. 이번 새 설계도 일반적인 control barrier function(CBF) 기반 상태 안전과 자동으로 동일해지는 것은 아니다.

## 3. 기존 알고리즘의 구현 정의

### 3.1 이름과 비교군

초기 명칭은 SC-HLB-RDPG였지만, 이후 교수님 논문의 upper-bound LP 구조를 따르는 구현으로 이동했다. 코드 이름의 `lb` 문자열만 보고 lower bound라고 판단하지 말아야 한다.

| 코드 이름 | 학습 외란 | Critic 구조 |
| --- | --- | --- |
| `ddpg` | 학습 adversary 없음 | Single TD-MSE |
| `paper_lb_ddpg` | 학습 adversary 없음 | 논문형 upper-bound practical log-barrier |
| `sc_rdpg` | 학습 adversary 있음 | Single TD-MSE, H∞ robust reward |
| `hinf_lb_rdpg` | 학습 adversary 있음 | 논문형 upper-bound practical log-barrier, H∞ robust reward |
| `random_lb_ddpg` | 무작위 외란 | 같은 논문형 barrier; adversary optimizer 없음 |
| `lb_ddpg`, `sc_hlb_rdpg` | 이름에 따라 다름 | 초기 lower-bound prototype; 과거 결과 재현용 |
| `rddpg` | 학습 adversary 있음 | reward 부호로 변환한 twin-critic baseline |

모든 모델에 barrier를 넣어야 공정한 비교가 되는 것은 아니다. 공통 network·데이터·학습 예산 등을 맞추고, barrier와 adversary의 유무를 의도적으로 달리해야 각 구성요소의 효과를 분리할 수 있다. 단, adversary를 추가하면 reward와 방문 상태도 달라져 순수한 단일 요인 실험은 아니다.

`reward_source=auto`에서는 adversary 또는 random 외란을 쓰는 알고리즘이 robust reward를, 나머지가 task reward를 사용한다. 다른 값으로 덮어쓸 수 있으므로 run의 `resolved_config.yaml`을 확인해야 한다. benchmark reward를 학습에 사용할 수 있는 인터페이스가 있더라도 연구의 task/robust 정의와 혼동하지 않는다.

### 3.2 Upper-bound Bellman 제약과 loss

고정 정책쌍의 reward policy evaluation에서

\[
TQ=r_\kappa+\gamma\mathbb E Q(s',\pi(s'),\mu(s')),
\quad TQ-Q\le0,\quad \min_Q\rho^\top Q
\]

를 사용한다. 정확한 tabular 고정 정책 문제의 이론과, target network·미니배치·함수근사를 사용하는 실제 학습은 구분해야 한다.

구현 residual은

\[
h=r+\gamma(1-d)Q_{\rm target}'-Q,\qquad \sigma=-h
\]

이며 `terminated`일 때만 \(d=1\)로 하고 `truncated`는 bootstrap한다. 초기 lower-bound 구현은 residual 방향이 반대이므로 raw `bellman_h_mean`을 그대로 비교하면 안 된다.

논문형 practical barrier 구현은

\[
b_{\epsilon,\nu}(h)=
\begin{cases}
-\log(-h+\epsilon),&h<0,\\
\nu h,&h\ge0,
\end{cases}
\quad L_Q=\mathbb E[Q+\tau b_{\epsilon,\nu}(h)].
\]

주요 설정은 \(\tau=.015,\epsilon=.01,\nu=100\)이었다. 이 함수는 해당 설정에서 0에서 불연속이며, strict barrier나 C1-smoothed barrier와 동일하지 않다. strict barrier의 이론을 신경망 practical barrier에 그대로 적용할 수 없다.

User loss는 \(-\mathbb E Q\), adversary loss는 \(+\mathbb E Q\)이다. 각 업데이트에서 상대 actor 출력을 detach하며 user 다음 adversary 순으로 갱신한다. 주요 결합 모델은 online critic 하나와 target critic 하나를 사용한다.

### 3.3 주요 MuJoCo 설정과 후속 변경

Hopper 200k pilot의 기본값: \(\gamma=.99\), hidden `[256,256]`, actor/critic LR `.001`, batch 256, replay 1,000,000, warm-up 10,000, Polyak `.005`, actor delay 1, exploration noise `.1`, episode limit 1000, \(\kappa=2\). 원 설정의 gradient clip은 `1e9`로 사실상 매우 느슨했다.

이 값은 모든 과거 run의 공통값이라는 뜻이 아니다. 예를 들어 일반 템플릿 `configs/hinf_paper_mujoco.yaml`과 실제 pilot 설정이 다르므로 실제 저장 설정을 우선한다.

진단 과정에서 추가한 주요 opt-in 옵션:

- `adversary_lr`: actor LR와 분리.
- `project_disturbance`: 실제 적용 외란과 critic 입력의 물리적 동등성을 맞추는 projection.
- `critic_gradient_clip`: actor clipping과 별개로 critic만 제한.
- `freeze_adversary`: online adversary optimizer만 중단; target은 고정 online actor를 향해 Polyak 갱신.
- `barrier_td_mse_weight`: barrier critic에 TD-MSE 보조항 추가. 기본 0.

기존 결과를 보존하기 위해 기본 동작은 유지했다. `project_disturbance` 설정이 다른 checkpoint는 그대로 섞어 로드하지 않는다.

## 4. 환경·평가 공정성을 위해 수정한 사항

### 4.1 외란의 물리적 의미

MuJoCo의 외란은 torso에 가하는 sagittal 방향의 \(x,z\) 외력이다. 전체 질량을 \(M\)이라 하면 기준 힘은 \(F_{\rm ref}=0.25M\times9.81\) N이다.

\[
v=\operatorname{clip}(w)/\max(1,\|\operatorname{clip}(w)\|),
\quad\hat w=\text{scale}\,v,\quad F=F_{\rm ref}\hat w.
\]

scale 1/1.5/2/3의 힘 크기 상한은 각각 체중에 해당하는 힘의 25/37.5/50/75%이다. 실제 힘이 매 순간 상한에 도달하는 것은 아니다. reward의 외란 에너지는 N 단위 힘이 아니라 정규화된 \(\hat w\)로 계산하므로 \(\kappa\)도 그 정의에 종속된다.

CartPole은 기존 이산 좌우 행동과 달리 연속 제어력을 쓰도록 파생 구현했고, 별도 수평 외력을 외란으로 넣었다. Pendulum·MountainCar·추가 MuJoCo 지원 계획/코드와 실제 완료된 성능 검증 범위를 혼동하지 않는다.

### 4.2 실패와 fixed horizon

실패 후 에피소드를 끝내고 출력 에너지 누적을 멈추면, 빨리 넘어진 모델이 에너지가 작아 보여 유리해질 수 있다. 이를 줄이기 위해 주요 후속 평가에 길이 1000의 공통 horizon과 absorbing failure 처리를 적용했다.

- 학습: 실패 시 남은 기간의 할인된 실패 페널티를 terminal lump sum으로 반영. 주요 설정의 단계당 실패량은 10, 할인율은 .99.
- 평가: terminal lump를 중복 합산하지 않고 실패 시점·이후에 단계별 실패량을 반영.
- 실패 이후에도 미리 정한 외란 sequence의 에너지를 평가 horizon 끝까지 누적.
- task/robust return과 에너지는 할인합. benchmark return은 실제 진행한 구간의 Gym reward 비할인합.

따라서 실패를 반영한 gain은 유용한 공정 비교용 empirical score이지만 순수 물리 시스템의 인증된 H∞ norm이 아니다. 실패 이후 실제 시뮬레이터를 계속 움직였다는 뜻도 아니다.

### 4.3 동일 외란과 반복 단위

주요 paired stress 평가: Gaussian/impulse/sinusoidal 3종 × scale 4종 × 10 episodes = 학습 seed당 120 episodes. 비교 모델 사이 episode key와 외란 에너지를 맞췄다.

주의사항:

- 각 모델의 자체 `learned` adversary는 서로 다른 외란을 만든다. 공통 외란 비교 표에 섞지 않는다.
- 과거에는 evaluation mode 순서가 seed 배정에 영향을 주었다. 순서가 다른 초기 결과보다 paired 재평가를 사용한다.
- 여기의 `impulse` 설정은 확률적으로 반복되는 impulse일 수 있다. 단 한 번의 충격으로 부르지 않는다.
- random 학습은 adversary 학습의 pooled 평균 에너지만 대략 맞췄다. 시간 상관·상태 의존성·진폭 분포까지 동일하지 않다.
- 3개 학습 seed의 360 episodes는 독립적으로 학습한 정책 360개가 아니다. 통계 반복 단위는 기본적으로 학습 seed이다.
- scale을 섞어 평균한 gain은 기술통계이며 최악 외란에 대한 supremum이 아니다.

## 5. 기존 실험에서 확인한 결과

### 5.1 초기 CartPole

초기 연구에서 외란 민감도, H∞ reward 부호와 동작, Bellman 위반율 변화를 점검했다. 대화에서 강조된 결과는 barrier 적용 후 Bellman 위반율 감소였다. 그러나 이를 reward 증가나 H∞+barrier의 일반적 우월성으로 연결할 근거는 확보되지 않았다.

본 보고서에서는 초기 CartPole의 개별 CSV를 새로 재집계하지 않았으므로 정량 성능 주장을 하지 않는다. 필요하면 `runs/cartpole_sensitivity`, `runs/cartpole_pretrain_10k` 및 실제 설정부터 다시 확인한다.

### 5.2 Walker2d: 1M steps, 3개 학습 seed의 paired stress

아래는 각 seed 안에서 조건·episode를 평균한 후 세 seed를 같은 비중으로 집계한 값이다.

| 알고리즘 | Benchmark return ↑ | Task return ↑ | 평균 empirical gain ↓ | 실패율 ↓ |
| --- | ---: | ---: | ---: | ---: |
| Barrier only | 2231.20 | -116.27 | 2.341 | 8.33% |
| H∞ + barrier | 2356.87 | -90.09 | 1.999 | 4.44% |
| Random disturbance + barrier | 2379.68 | -65.92 | 1.785 | 2.50% |

해석: H∞+barrier가 barrier only보다 좋은 평균을 보였다. 그러나 random 외란 학습도 그 성능을 재현하거나 더 좋은 값을 보였다. H∞ 최적 adversary의 고유한 추가 이점이나 인과적 원인을 확정할 수 없다. random과 H∞의 동등성 또는 모든 조건에서의 우열을 증명한 것도 아니다.

출처: `docs/random_stress_comparison.md`, `tools/compare_random_stress.py`. 실제 paired 평가 위치는 12절에 기재했다. 초기 failure 처리가 다른 표를 이 표와 섞지 않는다.

### 5.3 Hopper: 안정화 시도와 한계

주로 seed 0, 200k-step의 탐색·진단이다. 아래 서로 다른 행은 모든 요소가 동일한 독립 반복이 아니므로 전체를 하나의 공정한 ranking으로 읽어서는 안 된다.

| 실험 | 관찰 | 해석 |
| --- | --- | --- |
| 최초 H∞+barrier 200k | Stress task 약 -780.24, gain 5.864, 실패 100%; zero-force 평균 생존 42 steps | 외란 이전에 기본 정책 자체도 좋지 않음 |
| adversary LR 감소 | 시험한 일부 정책이 제어 [1,1,1]로 포화, actor parameter gradient 0 | 해당 정책의 포화 확인; 모든 붕괴의 원인이라는 증거는 아님 |
| 외란 projection 정합화 | 해당 조건에서 task -123.24, gain 2.262, zero 생존 286.8; 실패 여전히 100% | 표현 불일치 개선이 일부 도움이 됐지만 성공은 아님 |
| user LR .0003 | 해당 projected 기준보다 악화 | 학습률 감소 자체가 해법은 아니었음 |
| critic clip 100, 100k checkpoint | 외부 stress 120/120 episodes 생존, task -85.32, gain 1.9502 | 일시적인 좋은 외부 평가 결과 |
| 같은 clip run, 200k | task -250.95, gain 3.4283, 실패 100% | 더 오래 학습했는데 성능 붕괴 |

중요한 반례: 위 100k 정책도 자신의 학습 adversary를 적용한 진단에서는 평균 약 60 steps만 생존했다. 외부 stress에서 100% 생존했다는 사실만으로 전반적 강인성을 주장할 수 없다.

100k checkpoint에서의 paired restart 추가 진단:

| 재시작 방식 | Stress task return ↑ | Gain ↓ | 실패율 ↓ |
| --- | ---: | ---: | ---: |
| adversary 계속 업데이트 | -692.807 | 5.397 | 100% |
| adversary 고정 | -576.719 | 4.667 | 95% |
| 고정 adversary + TD-MSE 보조항 .001 | -249.438 | 3.087 | 100% |

freeze는 비교 restart보다 일부 개선했지만 성능을 보존하지 못했다. TD-MSE 보조항은 return/gain을 개선했지만 실패율·nominal 생존은 개선하지 못했다. “MSE를 조금 추가하면 해결된다”는 결론은 없다.

이 100k periodic checkpoint에는 replay가 없었다. 양쪽 restart 모두 empty replay와 같은 초기 simulator reset에서 시작했다. 저장된 network/optimizer/RNG를 복원해도 원래 uninterrupted run의 정확한 연속 재개와 같지 않다. 이 점을 인과 해석에서 반드시 밝혀야 한다.

### 5.4 고정 정책·고정 데이터 critic 진단

Hopper의 특정 100k user/adversary를 고정하고 critic만 학습했다. 동일 초기 critic, 새 Adam, 동일 minibatch 순서, 별도 train/test reset seeds를 사용했다. 목적은 critic loss 자체의 예측 능력을 살펴보는 것이며 새로운 정책을 학습한 것이 아니다.

30k critic updates 후 결과:

| Critic loss | 실제 완결 return 대비 MC RMSE ↓ | TD-MSE ↓ |
| --- | ---: | ---: |
| Barrier | 32.723 | 24.280 |
| MSE | 6.955 | 46.674 |
| Barrier + .001 MSE | 37.140 | 29.590 |

이 데이터에서는 MSE가 실제 return 예측에 더 정확했다. 반면 TD-MSE는 MSE 모델이 더 컸다. 즉 **작은 bootstrap residual과 정확한 가치 예측은 같은 것이 아니다.**

한계: 하나의 고정 정책쌍, 좁은 on-policy 데이터, observation에 포함되지 않은 시간·reset reference의 영향 등이 있다. 종료하지 않은 truncated episode는 완결 MC 정확도 평가에서 제외했다. 이 표만으로 전역 Q 정확도나 policy performance 순위를 주장하지 않는다.

### 5.5 행동 방향·국소 action coverage 진단

critic gradient 방향으로 작은 행동 변화를 주고, 이후는 원래 정책으로 진행해 실제 return 변화를 비교했다. 최초 30개 상태는 10개 reset episode에서 추출되어 서로 독립적인 30개 학습 정책이 아니다. 전체 actor parameter update가 아니라 action-space의 국소 변화이다.

후속 실험에서는 action perturbation으로 데이터를 보강하고 random 방향 비교도 추가했다. 같은 anchor에서의 MC RMSE는 다음과 같았다.

| Critic | 기존 데이터로 학습 | 국소 행동 데이터를 포함해 학습 |
| --- | ---: | ---: |
| Barrier | 38.344 | 45.546 |
| MSE | 7.172 | 12.484 |
| Hybrid | 43.243 | 41.645 |

barrier의 일관된 우위는 확인되지 않았다. 다만 데이터 크기·reset seeds도 달라져 action coverage만의 순수한 인과 검증은 아니다. 전체 continuation에서 균일 sampling했으므로 실제 perturbation anchor가 작은 비중을 차지한다. 모든 coverage 가설이 배제된 것은 아니다.

## 6. 선형 시스템으로 내려와 확인한 사항

### 6.1 정확한 reward game 기준해

\[
x_{t+1}=1.05x_t+u_t+0.2w_t,\quad
r_{\rm task}=-x_t^2-0.1u_t^2,\quad\gamma=.99.
\]

포화·실패·시간 제한이 없는 스칼라 모델이며 상태·동역학을 정확히 안다. Riccati fixed point로 discounted reward game의 saddle를 계산하고 Bellman identity와 행동 gradient를 검사했다.

\(u=Kx\), \(x_0=0\), \(y=[x,\sqrt{.1}u]\)의 정확한 discounted induced gain은

\[
g(K)=\frac{\sqrt\gamma |d|\sqrt{1+RK^2}}
{1-\sqrt\gamma |a+bK|},\qquad
\sqrt\gamma |a+bK|<1.
\]

| \(\kappa\) | Nominal 정책 gain | H∞ game 정책 gain |
| --- | ---: | ---: |
| .3 | .228016 | .219026 |
| .5 | .228016 | .224772 |
| 1 | .228016 | .227204 |
| 2 | .228016 | .227813 |

H∞ game 정책이 이 예제의 gain을 조금 낮췄다. 하지만 이 네 \(\kappa\)는 nominal 정책도 이미 만족하므로 “nominal은 불가능했던 기준을 H∞만 만족했다”는 주장은 틀리다.

고정된 정확한 target \(T\)에 unrestricted scalar \(Q\)로 \(Q-\tau\log(Q-T)\)를 최소화하면 \(Q=T+\tau\)이다. 단순 상수 이동은 행동 gradient를 바꾸지 않는다. 이 계산은 neural Bellman 학습의 일반 정리가 아니라 극히 제한된 sanity check다.

### 6.2 Noisy-Q 회귀: 초기 개선과 재현 실패

정확한 Q에 잡음을 더한 고정 target을 회귀했다. Full quadratic basis와 \(u w\) 항을 뺀 basis를 사용했다. 이것은 bootstrapped Bellman LP나 actor-critic 학습 자체가 아니다.

초기 5개 데이터 seed, `omit_uw`, n=64, noise SD=.1 조건의 gain 평균:

- MSE: .244012
- Strict upper barrier: .233052
- Barrier + MSE: .227054

당시에는 가능성이 보였지만 조건 의존적이었다. 이후 새 데이터 seeds 100..119, noise 0/.025/.05/.1/.2, basis 2종, 목적식 3종으로 총 600 fits를 검증했다. \(\kappa=.5,\tau=.01\), hybrid MSE weight=1을 유지하고 검증 seed로 튜닝하지 않았다.

초기 유망 조건을 그대로 재검증한 결과:

| 방법 | MSE 대비 gain 차이, 95% paired bootstrap CI | Nominal 음의 return 절댓값 증가율 | Gain 승리 seed |
| --- | --- | ---: | ---: |
| Barrier | +.06222 [.01825, .11572] | 14.84% | 8/20 |
| Hybrid | +.05511 [.01515, .10848] | 12.76% | 6/20 |

gain 차이가 양수이므로 더 나쁘다. **초기 개선은 재현되지 않았다.** 이 조건에서는 세 방법 모두 20개 usable fit을 가졌다. 전체 600 fits의 solver 보고상 실패는 0이었으나 더 큰 noise 조건에는 invalid/unstable 정책이 있었다. 이를 제외한 평균은 조건부 평균이며 제외 수를 반드시 함께 보고해야 한다.

95% CI는 데이터 seed 단위 10,000회 paired bootstrap이다. 여러 noise/basis 조건 전체의 다중 비교 보정은 하지 않았다. hybrid weight=1은 앞의 MuJoCo .001과 다르다.

## 7. 새 방향: 외란 억제 조건을 직접 관리

### 7.1 왜 방향을 바꾸었는가?

기존 가설은 “Bellman 상한을 잘 지키도록 critic을 학습하면, H∞ 정책 성능도 좋아질 것”이었다. 하지만 그 연결을 안정적으로 확인하지 못했다.

새 후보는 “정상 상황의 reward를 높이되, 외란이 오차를 얼마나 증폭시켜도 되는지를 직접 제한하자”이다. 기존 minimax robust reward 최대화와, nominal reward 최대화 subject to attenuation constraint는 **서로 다른 최적화 문제**다. 목적식이 바뀐 사실을 숨기지 않는다.

장기적인 역할 분리 후보:

- Task critic: reward가 높은 행동을 평가.
- 외란 억제 평가/storage 함수: 허용한 에너지 관계를 만족하는지 평가.
- Barrier 또는 다른 제약 처리 방법: 제약을 고려해 정책을 갱신.

현재 신경망 구조·학습 절차는 확정하거나 구현하지 않았다. 아래에서는 정확한 모델의 작은 문제만 구현했다.

### 7.2 Reward 기준의 에너지 부등식

\(S\ge0\)를 storage function으로 두고

\[
\sigma=r_\kappa+S(s)-\gamma S(s')\ge0
\]

를 요구한다. 길이 \(T\)에 대해 합하면

\[
\sum_{t=0}^{T-1}\gamma^t\|y_t\|^2
\le\kappa^2\sum_{t=0}^{T-1}\gamma^t\|w_t\|^2
+S(s_0)-\gamma^TS(s_T).
\]

핵심 조건:

- 순수 gain bound로 연결하려면 이 예제에서는 \(x_0=0,S(0)=0\)을 사용한다. 초기 오차의 영향을 생략하지 않는다.
- 결정론적 보장을 위해서는 관련 모든 상태·허용 외란에서 제약이 성립해야 한다. 학습 adversary의 행동에 대해서만 확인해서는 부족하다.
- 확률적 환경에서 기대값 제약으로 확인했다면 대응하는 기대값 결론만 얻는다.
- \(\gamma<1\)인 discounted attenuation과 일반적인 undiscounted H∞를 구분한다.
- 전 영역에서 \(\sigma\ge-\epsilon\)이라는 오차 상한을 실제로 확보했다면 우변에 \(\epsilon(1-\gamma^T)/(1-\gamma)\)를 추가할 수 있다. 일부 표본의 residual만으로 전 영역의 \(\epsilon\)을 알 수는 없다.

### 7.3 정확한 선형 모델의 log-determinant barrier

\(u=Kx,S=Px^2,A_K=a+bK,c_K=1+RK^2\)로 두면

\[
\sigma=\begin{bmatrix}x&w\end{bmatrix}M
\begin{bmatrix}x\\w\end{bmatrix},\quad
M=\begin{bmatrix}
P-c_K-\gamma PA_K^2&-\gamma PA_Kd\\
-\gamma PA_Kd&\kappa^2-\gamma Pd^2
\end{bmatrix}.
\]

\(M\succeq0\)이면 비엄격한 제약, \(M\succ0\)이면 원점을 제외한 엄격한 slack을 얻는다. 원점 \(x=w=0\)에서는 slack이 반드시 0이므로 모든 점에서 무조건 \(\log\sigma\)를 쓰면 정의 문제가 생긴다. 따라서 이번 선형 검증에서는 **행렬의 log-determinant barrier**를 썼다.

\[
\max_{K,P}\;J_{\rm nominal}(K)+\tau\log\det(DMD),
\quad D=\operatorname{diag}(1,1/\kappa),\quad M\succ0.
\]

Nominal reward와 gain의 초기 조건은 명시적으로 다르다.

\[
J_{\rm nominal}(K)=-\frac{1+RK^2}{1-\gamma(a+bK)^2}
\quad (x_0=1,w=0),
\]

반면 gain은 \(x_0=0\)에서 계산한다. 두 지표는 다른 질문에 답한다.

고정 \(K\)에서 determinant를 최대화하는 \(P\)는

\[
P^*(K)=\frac{\kappa^2(1-\gamma A_K^2)+\gamma d^2c_K}{2\gamma d^2}
\]

로 분석적으로 제거했다. \(P>0\)와 matrix eigenvalue를 함께 검사한다. determinant 양수만으로 positive definiteness를 판단하지 않는다.

특히 **정확한 feasible K 구간을 solver에 제공했다.** 따라서 제약 만족 결과를 “barrier 혼자 학습 중 안전을 유지했다”는 증거로 사용할 수 없다. 이 검증은 의도적으로 쉬운 exact-model 기준선이다.

### 7.4 최근 완료한 32개 설정의 결과

미리 정한 grid:

- \(\kappa\): .215, .22, .23, .30.
- Barrier \(\tau\): .01, .0001, .000001.
- Squared penalty 가중치: 1, 100, 10000.
- 비교: unconstrained nominal, constrained oracle, barrier 세 설정, penalty 세 설정.
- Penalty의 violation: \(\max((g/\kappa)^2-1,0)\)를 제곱. 동일한 gain 제약을 사용.

대표적으로 \(\kappa=.22\)의 전체 결과:

| 방법 | 가중치 | Nominal task return ↑ | 정확한 discounted gain ↓ |
| --- | ---: | ---: | ---: |
| 무제약 nominal 최적해 | — | -1.100985101 | .228016118 |
| 제약을 만족하는 oracle 최적해 | — | -1.102575748 | .220000000 |
| Logdet barrier | .01 | -1.106480189 | .213594992 |
| Logdet barrier | .0001 | -1.102673141 | .219767702 |
| Logdet barrier | .000001 | -1.102576748 | .219997578 |
| Squared penalty | 1 | -1.101910654 | .221845987 |
| Squared penalty | 100 | -1.102565507 | .220024868 |
| Squared penalty | 10000 | -1.102575645 | .220000250 |

가장 작은 \(\tau\)의 nominal 성능 손실은 무제약 최적해 대비 음의 return 절댓값 증가율 약 .144566%이다. 제약 oracle 자체도 .144475%를 양보해야 한다. barrier와 oracle의 절대 reward 차이는 약 \(10^{-6}\)이다.

따라서 확인한 것은 **외란 기준을 만족하면서 nominal reward를 거의 제약 최적 수준까지 유지하는 수식·구현의 일관성**이다. barrier가 oracle보다 좋은 것이 아니다. 큰 \(\tau\)는 더 낮은 gain을 얻는 대신 reward를 더 양보한다. Penalty도 가중치를 높이면 작은 위반을 남기며 oracle에 가까워진다. 이 결과로 barrier의 실제 학습 우월성을 주장할 수 없다.

검증 결과:

- 32개 설정 계산 완료, 모든 solver가 success 보고.
- 모든 barrier 설정의 storage certificate 엄격 양수.
- 모든 constrained oracle의 gain 기준 충족.
- \(\tau=10^{-6}\)에서 oracle 대비 reward gap이 \(10^{-4}\) 미만.
- 제약이 활성인 .215/.22와 nominal도 만족하는 .23/.30을 모두 확인.
- 신규 테스트 6개와 기존 linear 관련 테스트를 합쳐 10개 통과.

이 실험에는 데이터 sampling, 학습 seed, 신경망, adversary 학습이 없다. 따라서 seed CI나 RL 성능 개선 주장을 붙이지 않는다. Solver success는 일반적인 전역 수렴 증명이 아니다. 이 결과는 앞선 MuJoCo·회귀의 부정적 결과를 뒤집는 실험도 아니다.

## 8. 신규성 검토: 무엇이 이미 존재하는가?

아래는 2026-09-16의 1차 primary-source overlap 점검이다. 포괄적 문헌조사나 해당 방법의 재현을 완료했다는 뜻은 아니다.

| 선행연구 | 이미 다룬 부분 | 우리에게 주는 제약 |
| --- | --- | --- |
| [Analysis of approximate linear programming solution to Markov decision problem with log barrier function](https://arxiv.org/abs/2509.19800) | Bellman LP의 log-barrier 근사 | 교수님 연구실의 출발 논문; 새 제약 설계와 차이를 밝힐 것 |
| [Robust Deterministic Policy Gradient for Disturbance Attenuation and Its Application to Quadrotor Control](https://arxiv.org/abs/2502.21057) | H∞ reward/cost game과 robust DPG | H∞ adversary 추가 자체를 신규성으로 주장하지 않을 것 |
| [Robust Adversarial Reinforcement Learning with Dissipation Inequation Constraint, AAAI 2022](https://ojs.aaai.org/index.php/AAAI/article/view/20481) | H∞ dissipation 제약을 활용한 adversarial RL | “외란 억제 제약을 직접 넣었다”는 것만으로 새롭지 않음 |
| [Policy Optimization for H2 Linear Control with H∞ Robustness Guarantee, L4DC 2020](https://proceedings.mlr.press/v120/zhang20a.html) | H∞ 제약을 보존하는 policy optimization | 정확한 선형 제약 보존만으로 기여가 되지 않음 |
| [IPO](https://arxiv.org/abs/1910.09615) | Log-barrier constrained policy optimization | Actor 제약에 log-barrier 사용 자체는 기존 아이디어 |
| [Lyapunov Barrier Policy Optimization](https://arxiv.org/abs/2103.09230) | Lyapunov barrier 정책 갱신, backtracking의 역할 | Barrier와 업데이트 거부·line search 효과를 분리해야 함 |
| [CSAC-LB](https://arxiv.org/abs/2403.14508) | Safety critic과 smoothed log-barrier | 별도 critic 두 개를 두는 것만으로 신규성이 확보되지 않음 |

다음 신규성 후보는 아직 **가설**이다.

> 유한 데이터로 인해 외란 억제 평가에 오차가 있을 때, 그 오차를 고려한 정책 업데이트가 같은 정보를 쓰는 기존 방법보다 nominal reward–attenuation 절충을 더 잘 유지하는가?

“불확실성 margin을 추가한다”는 것 자체도 널리 사용되는 생각이다. 이 후보가 가까운 선행연구와 정확히 어떻게 다른지 추가 점검해야 한다. 신규성은 현재 미확정이며, 게재를 약속할 수 없다.

## 9. “모델을 모르고 제한된 데이터로도 기준을 지킨다”의 의미

여기서 모델은 neural network 자체가 아니라 **환경 동역학**, 즉 상태와 힘이 다음 상태를 어떻게 결정하는지를 뜻한다.

현재 작은 검증에서는 \(x'=1.05x+u+.2w\)를 알고 gain과 certificate를 정확히 계산한다. 실제 model-free RL에서는 환경의 내부 식을 에이전트에게 직접 알려주지 않고 관측한 transition으로 학습한다. 환경에는 식이 존재하지만 알고리즘이 그 식을 알고 계산하는 것은 아니다.

제한된 데이터에서는 학습된 평가가 “gain .21이라 기준 .22를 만족한다”고 판단해도 실제 gain은 .25일 수 있다. 앞으로 확인할 것은 이런 오차를 고려한 방법이 **보지 않은 데이터·외란에서 실제 기준 위반을 줄이면서 reward를 유지하는지**다.

서로 다른 네 수준을 구분해야 한다.

1. 학습 표본에서 부등식을 만족.
2. 새로운 시험 데이터에서 부등식·gain 기준을 만족.
3. 명시적 가정 아래 확률적으로 기준을 만족한다는 보장.
4. 관련 전 영역·모든 허용 외란에 대한 결정론적 보장.

앞 단계의 성공만으로 뒤 단계의 보장을 주장할 수 없다. 추후 선형 모델을 데이터로 추정하는 실험은 model-based finite-data 검증이며, 그 자체로 model-free deep RL 결과가 아니다.

## 10. 다음 연구 순서와 진행/중단 기준

### 단계 A — 가까운 방법과 오차 모델 구체화

- AAAI 2022 dissipation-constrained RARL, robust policy optimization, IPO/LBPO/CSAC-LB 및 uncertainty-aware 변형을 상세 비교한다.
- 무엇을 데이터로 추정할지 정한다: 동역학, storage, constraint value 중 무엇인가?
- 어떤 오차를 가정하고 어떤 범위에서 보장하는지 정한다. 전 영역 오차 상한을 표본 residual로 대신하지 않는다.
- 기존 방법에 이미 같은 규칙이 있으면 새로운 알고리즘이라고 부르지 않고 가설을 수정한다.

### 단계 B — 제한된 데이터의 선형 pilot

- 동일 데이터·동일 추정 정보로 point-estimate 제약과 error-aware 제약을 비교한다.
- Barrier / penalty / Lagrangian / projection 등 제약 처리 방법에도 **동일한 uncertainty 정보**를 제공한다.
- Barrier만 정확한 feasible interval이나 추가 oracle 정보를 쓰게 하지 않는다.
- Ground-truth 모델은 평가에만 사용한다. 데이터 크기·noise·허용 \(\kappa\)·튜닝 예산을 결과 확인 전에 기록한다.
- 성공 지표: 실제 gain 기준 위반, nominal return, 불안정·solver 실패, 데이터/계산 비용. 실패한 run을 평균에서 조용히 제외하지 않는다.

### 단계 C — 별도 seed 검증

- 개발 seed에서 설정을 결정한 뒤 새 평가 seed에서 고정한다.
- 평가 seed를 보며 수정하면 그 seed는 더 이상 확증용 held-out이 아니다.
- 성능 이점이 재현되지 않거나 margin/line search만으로 설명되면 barrier 고유 기여를 주장하지 않는다.
- 단순한 평균뿐 아니라 paired seed 차이와 불확실성을 보고한다. 유리한 \(\kappa\) 하나만 뽑기보다 nominal–robust tradeoff를 본다.

### 단계 D — 제어 환경 및 최종 RL 실험

- 앞 단계에서 의미 있는 차별성과 재현 가능한 개선이 있어야 확장한다.
- 우선 안정화·추종처럼 외란과 출력 오차를 명확히 정의할 수 있는 과제를 사용한다.
- 동일 외란, fixed horizon, 초기 상태 영향, 실패 accounting을 유지한다.
- TD3/SAC 등 강한 task baseline과 관련 robust/constrained baseline을 문제에 맞게 선정한다.
- 이후에만 다환경·다seed·장기 학습으로 논문 수준의 검증을 수행한다.

현재 중단한 것은 연구 전체가 아니라 근거 없는 대규모 재학습이다. 다음 합리적인 작업은 단계 A와 B의 사전 프로토콜 작성이며, 곧바로 새 Hopper 1M/2M 학습을 실행하는 것이 아니다.

## 11. 해석·구현에서 반복하지 말아야 할 오류

1. “지금까지 안 됨”을 “모든 H∞+barrier는 안 됨”으로 확대하지 않는다.
2. Bellman 위반율·TD-MSE·MC 정확도·정책 gradient·최종 return을 같은 것으로 취급하지 않는다.
3. 초기 5-seed의 좋은 회귀 결과만 제시하고 20-seed 재현 실패를 누락하지 않는다.
4. Strict scalar barrier, practical paper barrier, C1 smoothing, logdet barrier를 동일한 알고리즘으로 부르지 않는다.
5. Exact constrained oracle, noisy-target 회귀, minimax game, deep actor-critic을 하나의 성능 표로 직접 순위화하지 않는다.
6. 외란 에너지가 달라 robust return이 바뀐 것을 user의 개선으로 해석하지 않는다.
7. 같은 작용력을 만드는 raw 외란과 projected 외란을 critic이 구별하는 문제를 다시 만들지 않는다. scale을 두 번 곱하지 않는다.
8. Restart에서 replay/환경 상태 복원이 빠졌는데 uninterrupted training과 동일하다고 말하지 않는다.
9. run 경로의 `50k`, `1m`만으로 실제 진행 상태·설정을 판단하지 않는다. manifest·resolved config·checkpoint step을 확인한다.
10. `docs/review_actions.md`나 `docs/research_progress.md`의 오래된 문장·진행 중 표시를 최신 최종 판단으로 복사하지 않는다. 이 보고서는 기록들을 종합한 날짜별 snapshot이다.
11. CPU/GPU 선택은 실제 업데이트·환경 병목을 측정하고 결정한다. 최신 scalar 검증은 CPU만으로 충분하다.
12. 신경망 sampled feasibility, 학습 adversary의 발견 실패, 수치 solver success를 전역 H∞ 증명으로 바꾸지 않는다.

## 12. 코드·결과 파일 지도

모든 경로는 프로젝트 루트 기준 상대 경로다. 원본 Windows 사용자명·절대 경로에 의존하지 않는다.

### 12.1 주요 문서·구현

| 파일 | 용도 |
| --- | --- |
| `docs/research_handoff_report_2026-09-16.md` | 이 독립 인계 보고서 |
| `docs/attenuation_constraint_research.md` | 최신 직접 외란 제약 트랙의 상세 수식·gate·oracle 결과 |
| `docs/linear_reference.md` | 정확한 선형 기준해·회귀 pilot·재현 실패 |
| `docs/random_stress_comparison.md` | Walker2d 3-seed paired 집계와 출처 |
| `docs/research_progress.md` | 과거 실행·진단 누적 기록; 상단 날짜와 과거 상태가 최신이 아닐 수 있음 |
| `docs/experiments.md`, `docs/theory.md` | 기존 실험 절차·Bellman LP 이론; 시기별 설정 주의 |
| `docs/review_actions.md` | 이전 검토 의견; 권고와 사실을 구분하고 후속 결과로 갱신해 읽을 것 |
| `src/sc_hlb_rdpg/agent.py`, `barrier.py` | 알고리즘 분기와 critic/actor loss |
| `src/sc_hlb_rdpg/envs/`, `evaluation.py` | 외란 주입, reward, failure, fixed-horizon 평가 |
| `configs/`, 각 run의 `resolved_config.yaml` | 템플릿과 실제 실행 설정 |

### 12.2 최신 linear 재현에 필요한 최소 파일

```text
pyproject.toml
uv.lock
tools/run_linear_hinf_reference.py
tools/run_linear_approximation.py
tools/run_linear_replication.py
tools/run_dissipation_oracle.py
tests/test_linear_hinf_reference.py
tests/test_linear_approximation.py
tests/test_linear_replication.py
tests/test_dissipation_oracle.py
runs/linear_reference/exact_scalar_v1/results.json
runs/linear_reference/approximation_v2/results.json
runs/linear_reference/replication_20seed_v1/results.json
runs/linear_reference/dissipation_oracle_v1/results.json
docs/research_handoff_report_2026-09-16.md
docs/attenuation_constraint_research.md
```

`run_dissipation_oracle.py`는 다른 linear 도구를 import하므로 파일 하나만 가져오면 안 된다. 정확한 재현을 원하면 최소 복사보다 프로젝트 소스·설정·tests·lockfile 전체를 옮기는 편이 안전하다. `approximation_v1` 등의 이전 시도도 provenance를 위해 보존한다.

### 12.3 주요 과거 결과 위치

| 경로 | 내용 |
| --- | --- |
| `runs/paper_comparison/walker2d_1m_failure_paired/stress_test` | Walker2d seed 0 paired baseline 평가 |
| 같은 부모의 `stress_test_seed1`, `stress_test_seed2` | seed 1, 2 paired baseline 평가 |
| `runs/paper_comparison/walker2d_random_disturbance/paired_stress` | Random 학습 seed 0 paired 평가 |
| `runs/paper_comparison/walker2d_random_replication/seed_1/paired_stress` 및 `seed_2/paired_stress` | Random 학습 추가 seeds |
| `runs/paper_comparison/hopper_five_arm_pilot` | Hopper 초기 비교 |
| `runs/paper_comparison/hopper_adversary_lr_pilot` | Adversary LR 진단 |
| `runs/paper_comparison/hopper_projection_pilot` | 외란 표현 정합화 진단 |
| `runs/paper_comparison/hopper_user_lr_pilot` | User LR 진단 |
| `runs/paper_comparison/hopper_critic_clip_pilot` | Critic clipping과 100k/200k 비교 |
| `runs/paper_comparison/hopper_frozen_adversary_pilot` | Adaptive/frozen paired restart |
| `runs/paper_comparison/hopper_frozen_td_aux_pilot` | TD-MSE auxiliary restart |
| `runs/paper_comparison/fixed_policy_critic_30k/results.json` | 고정 정책 critic 최종 진단 |
| `runs/paper_comparison/local_action_coverage_pilot/anchor_scores.json` | 국소 coverage anchor 비교 |
| 같은 부모의 `critics/results.json`, `directions_local/results.json`, `directions_original/results.json` | Critic 학습과 행동 방향 진단 |

과거 MuJoCo 학습을 재개하려면 해당 run의 checkpoint뿐 아니라 저장된 replay 유무, optimizer/RNG, 설정, 코드 버전도 확인한다. 평가만 다시 할 때와 정확한 학습 재개에 필요한 파일은 다르다. `.pt`, `.npz`, 전체 runs는 클 수 있으므로 필요한 범위를 정해 복사한다.

주 참고 PDF의 현재 상대 경로:

- `references/01_adversary_RL_Hinf/Robust Deterministic Policy Gradient for Disturbance Attenuation and Its Application to Quadrotor Control.pdf`
- `references/02_logbarrier/Analysis of approximate linear programming solution to markov decision problem with log barrier function.pdf`

## 13. 다른 컴퓨터에서의 재현 절차

프로젝트는 Python `>=3.11,<3.13`을 사용한다. dependency 정의는 `pyproject.toml`, 잠금 파일은 `uv.lock`이다. 기존 `.venv`를 운영체제가 다른 컴퓨터로 복사하지 말고 새로 만든다. 아래 명령은 프로젝트 루트에서 실행한다. `uv`가 설치되어 있다는 전제다.

최신 linear 검증만 할 경우:

```powershell
uv sync --locked --extra test
.venv/Scripts/python.exe -m pytest tests/test_dissipation_oracle.py tests/test_linear_hinf_reference.py tests/test_linear_approximation.py tests/test_linear_replication.py
.venv/Scripts/python.exe tools/run_dissipation_oracle.py --output runs/linear_reference/dissipation_oracle_recheck_01
```

Linux/macOS에서는 executable을 `.venv/bin/python`으로 바꾼다. 지정 output 경로는 새 경로여야 한다. 실행 도구가 기존 디렉터리 덮어쓰기를 거부하는 것은 정상이며 기존 결과를 삭제해서 해결하지 않는다.

MuJoCo·Classic 환경까지 준비할 경우 추가 dependencies를 설치한다.

```powershell
uv sync --locked --extra test --extra classic --extra mujoco
$env:PYTHONPATH = "$PWD\src"
```

Linux/macOS의 대응 설정은 `export PYTHONPATH="$PWD/src"`이다. 현재 프로젝트는 `uv`에서 editable package 설치를 하지 않도록 설정되어 있다. Windows 한글 경로의 `.pth` decoding 문제를 피하기 위해 `PYTHONPATH`를 사용하는 구성이다. Pytest는 `pyproject.toml`의 `pythonpath` 설정을 사용한다.

위 설치 명령은 재현 안내이며 이 보고서 작성 중 새로운 컴퓨터에서 실행·검증한 명령은 아니다. OS·torch·MuJoCo 차이에 따라 RL의 수치적 동일성은 보장하지 않는다. 현재 targeted test 10개 통과를 전체 test suite 및 모든 환경의 검증으로 확대하지 않는다.

최신 oracle 결과 파일에는 설정, 모든 32개 결과, solver 진단, 다섯 checks, 실행 당시 script SHA256이 들어 있다. 이전 JSON과 비교할 때 formatting뿐 아니라 dynamics·reward·constraint·tau·tolerance 정의를 함께 확인한다.

## 14. 새 Codex 대화에 붙여 넣을 시작 요청

다음 문장과 이 보고서 파일을 함께 제공하면 된다.

```text
이 보고서를 연구 인계의 기준 문서로 읽어줘.
목적은 H∞와 log-barrier를 활용해 RL 관련 저널/학회에 투고 가능한
재현 가능한 기여를 만드는 것이며, 기존 목적식 유지가 필수는 아니야.

현재 기존 MuJoCo 결합의 고유한 개선은 확증되지 않았고,
noisy-Q 회귀 초기 개선은 새 20-seed에서 재현되지 않았어.
최신 직접 외란 제약의 exact-model oracle 32개 설정은 통과했지만,
새로운 RL 학습 결과나 신규성 증거는 아니야.

우선 실제 파일과 결과가 있는지 확인하고,
직접 dissipation 제약 관련 선행연구와 차별성을 점검한 뒤,
유한 데이터의 certificate/model 오차를 다룰 작은 비교 실험을 설계해줘.
동일 데이터·불확실성 정보·튜닝 예산에서 barrier와 대안을 비교하고,
개발 seed와 확증 seed를 분리해줘.
기존 결과를 덮어쓰거나 곧바로 MuJoCo 장기 학습부터 시작하지 마.
확인된 사실, 가설, 미실행 작업을 분리해 설명해줘.
```

파일이 없는 새 환경에서는 없는 실행 결과를 직접 확인했다고 말하지 않는다. 이 보고서는 맥락과 판단을 인계하는 자료이며, raw evidence가 필요한 주장은 결과 파일을 함께 옮겨 확인해야 한다.

## 15. 자료 확인 범위와 최종 판단

본 보고서는 기존 진행 문서, 실제 reward/barrier/평가 코드, 저장 설정, 최신 oracle JSON, 선형 20-seed summary, 고정 critic 최종 JSON, 국소 coverage anchor JSON을 확인해 작성했다. 모든 과거 simulator rollout과 모든 raw CSV를 이번에 다시 계산한 것은 아니다. Walker2d 수치는 기존 paired 집계 문서와 그 출처를 명시해 인용했다.

현재 판단은 다음 한 문장으로 요약할 수 있다.

> **H∞+barrier의 연구 가치는 아직 열려 있지만, 기존 결합을 반복 튜닝해 얻은 성능 개선은 확증되지 않았다. 정확한 모델의 직접 외란 제약은 정상 작동했으며, 이제 신규성과 유한 데이터 오차에서의 실제 이점을 공정하게 검증해야 한다.**
