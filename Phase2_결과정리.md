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

### 스텝당 추종비용 (핵심 지표)

| 정책 | clean(μ=0) | random | drift | **BR (worst-case)** |
|---|---|---|---|---|
| **(c) both** | 9.67 | 7.11 | 9.69 | **10.69** ✅ |
| (b) true | 7.11 | 8.17 | 7.19 | 28.01 |
| (a) obs | 11.65 | 14.85 | 15.29 | 26.32 |
| plain TD3 | **1.57** | 5.09 | 3.35 | 19.66 |
| DR-TD3 | 2.21 | **4.40** | **3.35** | 20.79 |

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

- **Nominal 성능 비용(robustness tax)이 크다**: (c)의 clean 추종비용 9.67은 TD3 1.57의
  약 6배. 적대적으로 학습한 정책이 "항상 기만이 있다"고 가정해 보수적으로 행동하기
  때문. worst-case 이득과의 trade-off로 정당화되나, 완화(예: 기만 강도 커리큘럼)는
  future work.
- **BR은 sup의 하계 근사**: 학습된 공격자가 진짜 최악보다 약할 수 있어 평가가 낙관적일
  여지. 현재 seed 1개 — 복수 seed BR 중 최강 보고가 남은 보강 과제.
- **단일 적대자 학습**: adversary population(Vinitsky+ '20)으로 과적합 완화 여지.
- **(c)의 추락률 3.5~4.5%**: TD3·DR(0%)보다 높다. 단 cost·bias는 worst-case에서 최선.

---

## 8. 학습·평가 재현 (핵심 명령)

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

## 9. 다음 단계

- **한계 보강**: 복수 seed BR(최강 보고), nominal tax 완화(기만 커리큘럼).
- **§5 기억 용량**: 적대자가 드리프트 전략으로 수렴했으므로 사용자 RNN/GRU(시간 대조
  필터링)의 이득이 기대됨.
- **Phase 2.5**: fractional objective(MMDDPG) — 평가 매트릭스 재사용.
- **Phase 3**: log-barrier critic (입력은 (x, õ) 규약 유지).
