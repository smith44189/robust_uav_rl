# 정량적 분리 결과의 선행 비교와 원고 범위 결정

2026-10-19 · 기존 5작업일 기여 판단의 연속 작업

**이번 결과는 짧은 이론 원고의 중심으로 유지하고, 상위 학회 본 트랙을 위한 추가 확장은 현재 근거로 채택하지 않는다.** 수학적으로 유의미한 결론은 “같은 보상 모형과 안전 예산에서도 robust-value regret의 좋은 근사해라는 보장이 common-reward regret의 좋은 근사해라는 보장으로 이전되지 않는다”는 것이다. 계산 원리의 신규 발명이나 일반 MDP의 효율적 학습을 중심 기여로 삼지 않는다.

## 이번에 추가된 정확한 결론

기존 `a→0` 분리 계열에서 `𝓡* = a/(2√2)`다. 정책에 `𝓡≤k𝓡*`를 허용했을 때 얻을 수 있는 최선의 `G`를 정확히 계산했다. `k_c=2(P_a−a)/(P_a+a)`까지는 `Ψ_a(k)=P_a(1−k/2)/√2`, 이후에는 원래 `G` 최적값이다. 따라서 **고정된 모든 `1≤k<2`에서, 그 보장을 만족하는 모든 정책의 `G` 비율이 무한히 커진다.** 최선의 eligible 정책에서도 절대 초과 손실은 `12(2−k)/(25√2)>0`으로 수렴한다.

`a=.01`, `η=.01`에서는 다음과 같다.

| 정책 선택 기준 | 가장 작은 G | G 최적값에 대한 비율 |
|---|---:|---:|
| 𝓡 정확 최적 | .340384233 | 24.3188 |
| 𝓡가 최적의 1.5배 이하 | .170192117 | 12.1594 |
| G 정확 최적 | .013996753 | 1 |

MDP·raw proxy·기준 분포·양의 η는 고정돼 있다. 줄어드는 것은 상관 구간이며, `G*`와 높은 상관의 robust benchmark도 0으로 간다. 절대 손실이 무한히 증가하는 정리가 아니다. 고정 절대 최적화 허용오차 δ에서는 결국 G 최적해도 허용되므로 “모든 수치 근사해가 나쁘다”는 확대도 금한다.

## 가장 가까운 선행과 남는 차이

| 선행의 정확한 위치 | 이미 있는 내용 | 이번 원고에 남기는 내용과 판단 |
|---|---|---|
| [Regan–Boutilier UAI 2009 §§2.2–3](https://www.cs.toronto.edu/~cebly/Papers/Regan_Boutilier_uai09.pdf) | 같은 실현 보상의 minimax regret, maximin과의 구분, 정책·보상 cut | G 자체는 신규가 아니다. `𝓡`는 correlation별 benchmark가 변하므로 단순 union maximin과 동일시하지 않는다. |
| [Liu–Sun–Zheng Appendix I](https://arxiv.org/html/2604.12086v1#A9) | `min_π max_r[max_π* J_r(π*)−J_r(π)]` 제안 | 이 목적을 재제안하지 않는다. 고정된 raw 모형 안에서 G에 대한 정량적 근사 이전 실패와 정확한 k-frontier를 제시한다. 선행의 오류를 지적한 것이 아니다. |
| [Chassein–Goerigk §3.2, Theorems 3, 11, 12](https://eprints.lancs.ac.uk/id/eprint/82586/1/source.pdf) | ellipsoid 평가 hardness, SOC cut, 선형 중심 목적 해의 G 2-근사 | 평가 복잡도·cone 계산은 특수화다. 이번 `k<2`는 R 근사 보장이므로 선행의 midpoint G 보장과 충돌하지 않는다. |
| [Regan–Boutilier AAAI 2010 Theorem 2](https://www.cs.toronto.edu/~cebly/Papers/Regan_Boutilier_aaai10.pdf), [IJCAI 2011 Theorem 1](https://www.cs.toronto.edu/~cebly/Papers/ReganBoutilier_onlineMDP_ijcai11.pdf) | 누락 value representation 오차를 통한 regret 근사 인증 | 덮개·하한·상한 원리는 기존 기법. raw moment, 전체 비교자, 상관 내부 안전, 같은 η 복원을 결합한 보장으로 한정한다. |
| [STARC Proposition 10](https://proceedings.iclr.cc/paper_files/paper/2024/file/20bd42d82998bc61732c00452228e814-Paper-Conference.pdf), [Goodhart Proposition 4](https://proceedings.iclr.cc/paper_files/paper/2024/file/6ad68a54eaa8f9bf6ac698b02ec05048-Paper-Conference.pdf) | 보상 동치 투영, 가중 기하, projected angle 기반 분석 | 투영을 새 방법으로 세지 않는다. raw Pearson promise를 유지했을 때 정확히 어떤 불확실성이 유도되는지 보조 설명한다. |

이번에 확인한 원전들에서 같은 raw-Pearson 계열의 `모든 k<2 근사해` 정리를 직접 찾지는 못했다. 이것만으로 우선권을 확정하지 않는다. 정리의 의사결정 부분은 `[-a,P_a]` 스칼라 보상에서 두 선형식을 교차시키는 표준 계산이다. 원고의 독립적인 내용 후보는 **그 계산을 동일한 raw Pearson 모델·고정 안전 예산에 실현하고, 근사해 전체의 정량적 분리와 오차 한계를 명시한 것**이다. 이 범위를 넘어 새 일반 minimax 이론으로 설명하면 과장이다.

## 작업 종료점과 검토 상태

[8쪽 통합 원고](manuscript.md)와 [전체 증명](approximation_frontier.md), [수치 교차 검산](frontier_results.json)을 갖췄다. 새 환경 관측은 0개이며, 기존 실험을 새 G 학습 증거로 재분류하지 않았다. 원고는 교수·공저자의 기여 판단에 바로 사용할 수 있는 연구 초안이다.

이번 증명 검토는 동일 에이전트의 재유도와 별도 구현 검산이다. 새로운 독립 검토자가 확인했다는 기록은 없다. 남은 외부 검토 질문은 하나다. **이 제한된 클래스의 근사 보장 이전 실패가, 알려진 결정기준 차이의 예시를 넘어 출판할 독립적인 메시지인가?** 이 질문을 이유로 작은 모델·seed·예산 확장을 계속 추가하지 않는다. 본 트랙 주력 확장은 보류하고, 현재 결과를 짧은 이론 원고로 평가하는 결정을 채택한다. 기존 5작업일 상한은 다시 시작하지 않는다.
