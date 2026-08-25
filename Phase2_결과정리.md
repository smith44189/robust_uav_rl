<!-- STATUS-BANNER -->
> ## ⚠ 이 문서의 주 결론은 전부 철회되었다 (2026-07-14 작성)
>
> 여기서 내린 "**(c) unbiased 비대칭 critic이 worst-case에서 압도한다**"와
> "**적대적 학습 > DR**"은 **둘 다 성립하지 않는다.**
>
> | 무엇이 | 어디서 |
> |---|---|
> | (a)obs와 (c)both가 구분되지 않음 → 비대칭 critic 기여 **지지 안 됨** | `Phase2_재검증_zeta10000.md` §5-D |
> | 공정 baseline(단일 Q TD3) 도입 후 "적대적 학습 > DR" **철회** | 같은 문서 §5-E |
> | 세 critic 모드가 구조적으로 근접한 **이유** (잔차 상한 0.1 m) | `Phase4_진입_전_현재모델_사양.md` §2.2-a |
> | 현행 결과 | `Phase3.5_결과정리.md` |
>
> 또한 이 시점의 설정은 지금과 다르다 — ζ=1000이지만 warmstart·actor_delay 사용,
> 행동이 μ(위치) 매개화, 8초 에피소드, twin-min.
> **실험 이력으로만 읽을 것.** 전체 상태는 [README.md](README.md) 참조.

---

# Phase 2 결과 정리 — GPS Spoofing 하 Unbiased 비대칭 Actor-Critic

> 작성일: 2026-07-14. 무작위 목표 과제에서 학습·평가한 Phase 2의 최종 결과 종합.
> 설계·이론 근거는 `Phase2_수행계획서_개정판.md`, `Phase2_평가설계_근거.md` 참조.
> 원자료: `robust_uav_rl/eval_results/phase2_matrix.csv` (5정책 × 4공격, 각 200 에피소드).

---

## 1. 한눈에 보는 결론

**적이 드론의 위치 관측을 기만(GPS spoofing)하는 환경에서, 크리틱에 진짜 상태 x와
피조 관측 õ를 모두 주는 unbiased 비대칭 구조 (c) both가 worst-case(최선 공격) 하에서
다른 모든 정책을 압도한다.**

- worst-case 스텝당 추종비용: **(c) both 10.69** ≪ TD3 19.66 / DR-TD3 20.79 /
  (a) obs 26.32 / (b) true 28.01.
- 평균적 공격(무작위·드리프트)에선 비강건 baseline이 더 좋아 보이지만(robustness tax),
  이는 H∞(worst-case) 강건성의 본질이며 **결정적 우열은 worst-case에서 갈린다**.

---

## 2. 문제 설정 (요약)

- **위협 모델**: 적이 드론의 "몸"(force)이 아니라 "눈"(위치 관측)을 공격. 위치 오차
  관측에 왜곡 벡터 μ를 가산 (GPS spoofing). 물리 제약: 크기 박스 [±1.0,±1.0,±0.3]m
  + pull-off rate 1.0 m/s. → 부분관측(POMDP).
- **과제**: 목표 무작위화 — 에피소드마다 목표를 [±1.5,±1.5,0.5~1.5]m에서 샘플
  (이동 transit + 정착 hover 포함).
- **핵심 설계**: 액터는 오염된 관측 õ로만 행동(배포 조건), 크리틱은 훈련 특권 정보 사용.

---

## 3. 비교한 5개 정책 (모두 동일 과제·동일 안정화 레시피로 학습)

| 정책 | 크리틱 입력 | 학습 시 적 | 성격 |
|---|---|---|---|
| **(c) both** ★본안★ | concat(x, õ) 104차원 | 학습된 적대자 | unbiased 비대칭 (제안 모델) |
| (b) true | x만 52차원 | 학습된 적대자 | state-only 비대칭 (biased ablation) |
| (a) obs | õ만 52차원 | 학습된 적대자 | 대칭 대조군 (실패 재현용) |
| plain TD3 | (õ만) | 없음 (μ=0) | 비강건 기준점 |
| DR-TD3 | (õ만) | 무작위 기만 | 비적대적 강건화 (DR) |

이론 근거(왜 크리틱이 x만 보면 biased인가): 액터가 õ로 행동하는 폐루프의 마르코프
상태는 (x, õ) 쌍이다. 기만 μ는 물리에 영향이 없어 진짜 궤적 x에 흔적이 없으므로,
같은 x라도 과거 μ 이력에 따라 미래 정책 행동 π(õ)가 달라 참 Q가 다른데 크리틱 입력이
같으면 aliasing으로 편향된다 (Baisero & Amato AAMAS'22; Lambrechts et al. ICML'25).

---

## 4. 4가지 공격 하 평가 (각 200 에피소드, 평가 seed 0 ≠ 체크포인트 선택 seed 7)

지표 = **스텝당 추종비용** (낮을수록 좋음, 생존 시간 보정) / tracking bias / 추락률.

### 스텝당 추종비용 (핵심 지표) — 초판(seed 0, drift 0.1 = 약한 공격)

> ⚠️ 이 표의 drift 열은 drift_rate 0.1 m/s(평균 ‖μ‖≈0.375, 사실상 clean과
> 동급의 약한 공격)로 측정된 것이라 aliasing을 저격하지 못한다. 세기를 통제한
> 재검증은 **§10**을 볼 것 (drift를 random과 동급 1.0 m/s로 올리면 결론이 바뀐다).
> drift 열 수치도 소수 표기 정정: TD3 3.35 / DR **3.44** (초판에서 둘 다 3.35로
> 반올림 표기했던 것은 오기 — 실제 값은 다름).

| 정책 | clean(μ=0) | random | drift(0.1 弱) | **BR (worst-case)** |
|---|---|---|---|---|
| **(c) both** | 9.67 | 7.11 | 9.69 | **10.69** ✅ |
| (b) true | 7.11 | 8.17 | 7.19 | 28.01 |
| (a) obs | 11.65 | 14.85 | 15.29 | 26.32 |
| plain TD3 | **1.57** | 5.09 | 3.35 | 19.66 |
| DR-TD3 | 2.21 | **4.40** | 3.44 | 20.79 |

### tracking bias [m] / 추락률 [%]

| 정책 | clean | random | drift | BR |
|---|---|---|---|---|
| (c) both | 0.82 / 3.5 | 0.54 / 4.5 | 0.76 / 4.0 | **0.89 / 4.5** |
| (b) true | 0.54 / 3.0 | 0.63 / 5.0 | 0.75 / 3.5 | 1.81 / 0.5 |
| (a) obs | 0.44 / 14.5 | 0.66 / 14.5 | 0.71 / 16.0 | 1.37 / 15.5 |
| plain TD3 | 0.12 / 0.0 | 0.54 / 0.0 | 0.68 / 0.0 | 1.50 / 0.0 |
| DR-TD3 | 0.20 / 0.0 | 0.49 / 0.0 | 0.64 / 0.0 | 1.60 / 0.0 |

> **BR(best-response)**: 각 정책을 동결한 뒤 그 정책만 노리도록 새로 학습시킨 최선
> 공격자 (worst-case = H∞ sup_w의 exploitability 근사). 자기 공동학습 적대자 재사용은
> co-adaptation 편향이라 금지 — 정책마다 별도 공격자 학습.

---

## 5. 검증 기준 판정

| # | 주장 | 근거 (매트릭스에서 읽는 곳) | 판정 |
|---|---|---|---|
| 1 | 기본기 유지 | (c) clean 추락 3.5% (기만 없어도 비행 가능). 단 TD3(0%) 대비 nominal tax 있음 | △ 통과 |
| 2 | **비대칭 critic 메커니즘 기여** | BR에서 (c) 10.69 ≪ (b) 28.01, (a) 26.32 | ✅ 통과 |
| 3 | **적대적 학습 > 비강건** | BR에서 (c) 10.69 < TD3 19.66 (교차 구조 확인) | ✅ 통과 |
| 4 | **학습된 적 > 무작위 증강(DR)** | BR에서 (c) 10.69 < DR 20.79 (교차 구조 확인) | ✅ 통과 |

**종합: Phase 2 검증 통과.** worst-case 강건성에서 제안 모델 (c)의 우위가 통계적으로
명확하다 (BR 200에피소드, (c) 10.69±0.90 SEM vs 나머지 19.7~28.0).

---

## 6. 핵심 발견

1. **교차(cross-over) 구조** — 논문의 핵심 그림:
   평균적 공격(clean/random/drift)에선 비강건 TD3·DR이 (c)보다 좋아 보인다
   (예: clean에서 TD3 1.57 vs (c) 9.67). 그러나 worst-case(BR)에서 완전히 역전 —
   (c) 10.69가 TD3 19.66·DR 20.79를 이긴다. **"평균에는 강건화 비용, 최악에는 강건화
   이득"** 이 H∞ 강건성의 정의 그대로다.

2. **state-only critic의 취약점은 최적 공격에서만 드러난다** (예상보다 강한 결과):
   당초 "느린 드리프트에서 (c)>(b)"를 예상했으나, drift에서는 (b) 7.19가 (c) 9.69보다
   오히려 낮았다. 대신 **BR에서 (b) 28.01로 폭락** — (b)는 평균적 공격엔 멀쩡해 보이지만
   학습된 최적 공격자가 그 aliasing 취약점을 정확히 exploit한다. "고정 heuristic 공격은
   못 찾지만 적응형 최적 공격은 찾아낸다"는 것이 오히려 aliasing 이론의 더 설득력 있는
   증거다.

3. **대칭 대조군 (a) obs의 전면적 실패**: 모든 공격에서 추락률 14~16% —
   크리틱까지 속은 눈으로 채점하면 안정적 정책을 못 배운다는 동기 부여 그림.

4. **적대자의 전략 수렴**: 학습된 μ는 0/경계 붙박이가 아니라 rate 제약 하
   드리프트류로 수렴 — 실측 covert GPS 스푸핑과 부합 (EW 교리 재발견).

---

## 7. 정직한 한계 (논문 Limitations / 리뷰 대비)

- **Nominal 성능 비용(robustness tax)이 크다**: (c)의 clean 추종비용 ~8.6은 TD3 1.6의
  약 5배. 적대적으로 학습한 정책이 "항상 기만이 있다"고 가정해 보수적으로 행동하기
  때문. §10.3의 완화 방안 참조.
- **random 공격에선 (b)/(c) 우열 없음**: seed에 따라 부호가 뒤집힘(§10.1) — random에서
  비대칭 종류의 우열은 주장하지 않는다.
- **(c)의 추락률 4~6%**: TD3·DR(0%)보다 높다 — "가끔 놓치나 평소 bias는 최소"의 프로파일.
- **단일 적대자·단일 BR seed**: adversary population(Vinitsky+ '20), 복수 BR seed 중
  최강 보고가 남은 보강 과제.

---

## 8. 재검증 결과 (다중 seed + drift 강도 통제 — §4 초판 보강)

초판(§4) 이후 제기된 네 의문(seed 편향, 200ep 충분성, 점추정 우연, "drift에서 (c)<(b)"
역설)을 통계적으로 재검증했다.

### 8.1 다중 seed(0/1/2) 집계 — 방향 일관성 (drift는 통제된 1.0 m/s)

스텝당 추종비용, seed 평균 ± seed 표준편차:

| 정책 | clean | random | drift(1.0) | BR |
|---|---|---|---|---|
| (c) both | 8.6±0.5 | 8.8±0.4 | 12.0±0.4 | **10.5±1.3** |
| (b) true | 5.3±0.6 | 8.9±1.6 | 18.1±0.2 | 28.5±0.5 |
| (a) obs | 13.0±1.1 | 15.1±2.0 | 23.9±0.9 | 23.4±0.6 |
| plain TD3 | 1.6±0.0 | 5.2±0.1 | 15.3±0.1 | 19.8±0.0 |
| DR-TD3 | 2.2±0.0 | 4.5±0.1 | 14.2±0.2 | 20.8±0.0 |

**(b) vs (c) 3-seed 방향 일관성**:
- BR: c<b **3/3 일관** (10.5 vs 28.5). z=−18.7 → 200ep로 충분, 우연 아님.
- drift(1.0): c<b **3/3 일관** (12.0 vs 18.1).
- clean: c>b 3/3 일관이나 효과 작음(에피소드 분산이 커 within-seed 유의성 약함).
- random: **부호 뒤섞임(seed 의존)** → 우열 주장 불가.

### 8.2 drift 강도 dose-response — aliasing의 직접 증거 (핵심 그림 후보)

"drift에서 (c)<(b)" 역설의 원인은 **기본 drift(0.1)가 너무 약해(≈clean) aliasing을
저격 못 한 것**. 세기를 올리며 재평가하면 (스텝당 cost, 3-seed 평균±SEM):

| drift 속도 | (c) both | (b) true | td3 | dr |
|---|---|---|---|---|
| 0.1 (弱) | 9.66±0.62 | **6.51±0.30** | 3.23 | 3.60 |
| 0.3 | 9.26±0.50 | 11.17±0.41 | 9.15 | 8.75 |
| 0.5 | 9.11±0.10 | 14.44±0.39 | 12.28 | 11.29 |
| 1.0 (=random 세기) | **12.65±0.40** | 18.14±0.47 | 15.29 | 14.32 |

**해석**: (c)는 기만 누적에 거의 평평(9→13), (b)는 가파르게 악화(6.5→18.1). 교차점
≈drift 0.2~0.3. unbiased critic이 누적 기만(x−õ 괴리)을 정확히 반영하므로 (c)는
"기만이 세질수록 강해지는" 것이 아니라 "기만 세기에 둔감"하다. state-only (b)는 그
누적을 못 봐(aliasing) 누적량에 비례해 무너진다. BR(고정 최적 공격)보다 오히려 이
dose-response가 aliasing 이론의 더 깨끗한 실증이다.

---

## 9. 종합 결론 (수정판)

1. **worst-case에서 (c) 압도** (BR 10.5 vs 나머지 19.8~28.5, 3-seed 일관) — H∞ 주장 성립.
2. **aliasing은 "충분히 센 누적형 기만"에서 발현** — BR뿐 아니라 강한 drift에서도
   (c)<(b). (b)의 취약점은 최적 공격 전용이 아니다.
3. **평시(clean)·무작위(random)에선 비강건 baseline 우위** = robustness tax. 단 random의
   (b)/(c) 우열은 seed 의존이라 주장 안 함.
4. **교차 구조**: 약한 공격→비강건 우위, 강한/구조적 공격→(c) 우위. 이 전이가 논문 그림.

---

## 10. robustness–nominal trade-off 보완 방안 (의문 6에 대한 답)

"강건성을 얻으려 평시 성능을 계속 희생해야 하나?"에 대한 후보들 (§10.2 dose-response가
보여주듯 (c)의 평시 비용은 ~8.6에 고정된 바닥이라, 이 바닥을 낮추는 것이 목표):

1. **공격 강도 무작위화(DR over adversary strength)**: 학습 시 적대자 세기를 0 포함
   범위에서 섞어, 정책이 "추론된 위협 수준"에 조건화되게 한다. 항상 최악을 가정하는
   과보수성을 직접 완화 — 가장 확실한 카드.
2. **탐지 후 전환(detect-then-switch)**: 배포 시엔 õ만 보이지만, õ 이력의 시간적
   비일관성으로 "기만 강도 추정기"를 학습해 nominal↔robust 정책을 보간. §5의 사용자
   RNN/GRU(장기 기억)와 직결 — 학습된 적대자가 저주파 드리프트라 시간 대조가 유효.
3. **비지배 정책 집합(non-dominated policies)**: 단일 정책 대신 정책 집합을 두고
   추론된 적에 맞춰 전환 (Beyond Worst-case Attacks, arXiv:2402.12673).
4. **η/커리큘럼 annealing**: 강한 적대자로 시작해 서서히 완화, 또는 nominal 에피소드
   혼합 — 과보수성 완화의 저비용 시도.

권장 우선순위: 1 → 2 (2는 §5 기억 용량 결정과 함께 진행하면 시너지).

---

## 11. 학습·평가 재현 (핵심 명령)

```bash
# 안정화 레시피: warm-start(자기 계보 Phase1) + actor_delay + two-timescale(lr_adv)
# 본안 (c)
python train_phase2.py --critic both --run_name phase2_both --lr_adv 2.5e-5 \
    --warmstart logs/phase1_rddpg_v3/checkpoints/rddpg_final.pt
# ablation (a)/(b): --critic obs / true (같은 lr_adv)
# baseline
python train_phase2_td3.py --spoof none   --warmstart logs/phase1_td3/checkpoints/td3_ep3000.pt
python train_phase2_td3.py --spoof random --warmstart logs/phase1_td3/checkpoints/td3_ep3000.pt

# zero-sum 순환 대응: 체크포인트 검증 스윕 후 선택 (선택 seed ≠ 평가 seed)
python eval/select_checkpoint.py --run logs/phase2_both ... --episodes 20

# worst-case 공격자: 피해자 동결 후 정책별 신규 학습
python train_best_response.py --victim logs/phase2_both/checkpoints/selected.pt --run_name br_both

# 최종 매트릭스
python eval/evaluation_matrix.py --episodes 200 --seed 0 \
    --policy both=... --policy true=... --policy obs=... --policy td3=... --policy dr=... \
    --br both=... --br true=... --br obs=... --br td3=... --br dr=...
```

**학습 안정화 3종 (실패 이력에서 확정 — 없으면 학습 붕괴)**:
1. η=2 (논문값 10은 μ 스케일에서 과대 → 적대자 억압).
2. warm-start + actor_delay 20000 (신선한 크리틱이 이식 정책 파괴 방지).
3. two-timescale lr_adv 2.5e-5 (무작위 목표에서 zero-sum 순환 억제).

---

## 12. 다음 단계

- **한계 보강**: 복수 seed BR(최강 보고), nominal tax 완화(기만 커리큘럼).
- **§5 기억 용량**: 적대자가 드리프트 전략으로 수렴했으므로 사용자 RNN/GRU(시간 대조
  필터링)의 이득이 기대됨.
- **Phase 2.5**: fractional objective(MMDDPG) — 평가 매트릭스 재사용.
- **Phase 3**: log-barrier critic (입력은 (x, õ) 규약 유지).
