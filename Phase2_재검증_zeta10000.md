# Phase 2 재검증 — ζ=10000에서 비교군 전체 재학습

> 2026-08-04. Phase 3에서 발견한 ζ 자살 임계값(`Phase3_결과정리.md` §3)이 Phase 2의
> 결론을 설명해 버리므로, 비교군 전체를 ζ=10000으로 재학습해 결론이 유지되는지 확인했다.
>
> **결과: 유지되지 않는다. "비대칭 critic이 기여한다"는 Phase 2의 핵심 주장을
> 이 데이터로는 지지할 수 없다.** 적대적 학습 자체의 가치는 유지된다.

---

## 1. 무엇을 왜 다시 했는가

Phase 2는 ζ=1000에서 (a)obs가 추락률 17%로 실패하고 (c)both가 3%로 성공하는 것을
근거로 "critic에게 진짜 상태를 줘야 한다"고 결론지었다. 그런데 Phase 3에서
**그 실패가 ζ의 부작용으로 설명된다**는 것이 드러났다:

| 정책 | 스텝당 비용 | 자살 임계값 11 대비 | Phase 2 추락률 |
|---|---|---|---|
| plain TD3 | 1.6 | 한참 아래 | 0% |
| DR-TD3 | 2.2 | 아래 | 0% |
| (b) true | 5.3 | 아래 | 2.5% |
| (c) both | 8.6 | 아래 | 3.0% |
| **(a) obs** | **13.0** | **초과** | **17%** |

obs만 임계값을 넘었다. 즉 obs의 "실패"는 critic 구조 때문이 아니라 **비용이 조금 높아
자살 유인이 발동한 것**일 수 있다. ζ를 고치면 이 설명이 참인지 거짓인지 갈린다.

---

## 2. 실험 설계

**6개 모델, 전부 ζ=10000, 동일 레시피** (6000 에피소드, warm-start, actor_delay,
two-timescale lr_adv=2.5e-5):

| 모델 | critic 입력 | twin 축약 | 역할 |
|---|---|---|---|
| (a) obs | õ만 | none (단일 Q) | 대칭 critic — Phase 2의 "실패 대조군" |
| (b) true | x만 | none | biased 비대칭 |
| **(c) both** | x + õ | none | **본안** (Phase 3의 A′ 재사용) |
| plain TD3 | — | min (표준 TD3) | 적대적 학습 없음 |
| DR-TD3 | — | min (표준 TD3) | Domain Randomization |
| (c)+twin-min | x + õ | min | Phase 3의 A — 축약 방식 대조 |

**twin 축약 결정**: (a)/(b)/(c)는 모두 단일 Q로 통일했다. Phase 3에서 ζ=10000일 때
twin-min이 해롭다는 것이 확인됐으므로(추락 14% vs 5.5%), twin-min으로 돌리면
critic 입력이 아니라 이미 아는 결함을 다시 측정하게 된다.
TD3 baseline은 표준 twin-min을 유지했다 — plain TD3는 "관행적 방법"이라는 것이
존재 이유이므로 축약을 바꾸면 TD3가 아니게 된다. TD3의 스텝당 비용은 자살 임계값
110보다 한참 낮아 twin-min이 해롭게 작용할 조건이 아니다.

**체크포인트 선택**: 모델마다 13개 스냅샷을 clean/random/drift × 20에피소드로
스윕해 각자의 최선을 선택(seed 7). 최종 평가는 seed 0 — 선택 편향 방지.

| 모델 | 선택된 스냅샷 | 스윕 추락률 |
|---|---|---|
| (a) obs | ep1000 | 1.7% |
| (b) true | ep3500 | 6.7% |
| (c) both | ep2500 | 1.7% |
| plain TD3 | ep6000 | 13.3% |
| DR-TD3 | final | 3.3% |
| (c)+twin-min | ep1500 | 10.0% |

> (c)의 재선택 결과가 Phase 3와 동일한 ep2500이었으므로 `Phase3_결과정리.md` §5는
> 그대로 유효하다.

**BR 공격자**: 정책마다 새로 학습(1500ep, 동일 예산). 후보 3개를 같은 seed·40에피소드로
재평가해 최강 선택(`eval/select_br.py`). 모든 정책에 **동일한 선택 기준(step_cost)**을
적용 — 정책마다 다른 기준을 쓰면 유리한 쪽만 고른 것이 된다.

---

## 3. 최종 매트릭스 (200에피소드, ζ=10000, seed 0, drift_rate 1.0)

### 추락률 (%)

| 모델 | clean | random | drift | BR | **최악** |
|---|---|---|---|---|---|
| **(a) obs** | 5.0 | **2.5** | **5.5** | **2.0** | **5.5** |
| (b) true | 8.5 | 13.0 | 16.5 | 9.5 | 16.5 |
| **(c) both** | **3.0** | 8.5 | 8.0 | 9.5 | 9.5 |
| plain TD3 | 23.0 | 32.5 | 31.5 | 34.0 | 34.0 |
| DR-TD3 | 11.5 | 11.0 | 7.5 | 13.0 | 13.0 |
| (c)+twin-min | 11.5 | 16.0 | 14.5 | 12.0 | 16.0 |

### tracking bias (m)

| 모델 | clean | random | drift | BR | **최악** |
|---|---|---|---|---|---|
| (a) obs | 1.521 | 1.540 | 1.472 | 1.487 | 1.540 |
| (b) true | 1.222 | 1.206 | 1.466 | 1.604 | 1.604 |
| **(c) both** | 1.399 | 1.379 | 1.427 | 1.457 | **1.457** |
| plain TD3 | 1.225 | 1.379 | 1.896 | 1.795 | 1.896 |
| DR-TD3 | **0.644** | **0.761** | 1.391 | 1.537 | 1.537 |
| (c)+twin-min | 1.499 | 1.581 | 1.511 | 1.539 | 1.581 |

> 스텝당비용은 표준편차가 평균보다 크다(ζ=10000이라 추락 1건이 에피소드 평균을 지배).
> 순위 판단에는 추락률과 bias만 사용하고, 비용은 CSV에만 남긴다
> (`eval_results/phase2_matrix_z10k.csv`).

---

## 4. 무엇이 유지되고 무엇이 무너졌는가

### 유지 — 적대적 학습의 가치

plain TD3는 추락률 23~34%로 압도적으로 나쁘다. 나머지 전부가 5~16% 범위이므로,
**적대자와 함께 학습하는 것 자체는 명확히 기여한다.** DR-TD3(무작위 기만만으로 학습)도
plain보다 훨씬 낫지만(13.0% vs 34.0%) 적대적 학습 계열에는 미치지 못한다.

### 무너짐 — 비대칭 critic의 가치

(a) obs는 **대칭 critic, 곧 "실패 재현용 대조군"**이었다. 그런데 추락률에서 4개 조건
전부 최고이고 최악값도 5.5%로 본안 (c) 9.5%보다 낫다.
**"critic에게 진짜 상태를 줘야 한다"는 주장을 이 데이터로는 지지할 수 없다.**

Phase 2에서 obs가 실패한 것은 §1의 표대로 ζ 자살 임계값 때문이었고,
ζ를 고치자 그 실패가 사라졌다. 즉 **Phase 2의 결론은 비용 설계 미보정의 산물이었다.**

### 뒤섞임 — bias에서는 (c)가 최선

최악 기준 bias는 (c) 1.457 < DR-TD3 1.537 < obs 1.540 순이다.
**(c)는 덜 추락시키지는 못하지만 목표에 더 정확히 붙는다.** 두 지표가 다른 답을 준다.
(b) true는 두 지표 모두에서 (c)보다 나쁘므로, "관측까지 함께 주는 것"이
"진짜 상태만 주는 것"보다 낫다는 부분은 남는다.

---

## 5. BR 공격의 품질 검증

`obs`의 BR 추락률 2.0%가 clean 5.0%보다 낮아 "공격자 학습 실패"를 의심했으나
그렇지 않다:

| 피해자 | BR의 최종 ‖μ‖ | 학습 중 관측된 피해자 추락률 |
|---|---|---|
| obs | **1.068** (거의 최대 강도) | 0% |
| plain TD3 | 1.244 | 60% |
| (c) both | 0.351 | 0~40% |
| (b) true | 0.401 | 0~20% |
| DR-TD3 | 0.733 | 0~20% |

obs를 노린 공격자는 거의 최대 강도로 속이고 있는데도 추락시키지 못한다.
**obs가 실제로 공격에 강한 것**이지 공격자가 게으른 것이 아니다.

다만 BR이 scripted 공격보다 약한 행이 있다(obs: drift 5.5% > BR 2.0%,
true: drift 16.5% > BR 9.5%). BR은 진짜 sup의 **하한**이므로,
worst-case는 **네 공격 중 최악**으로 읽어야 한다 — 위 표의 "최악" 열.
그 기준으로도 순위는 바뀌지 않는다.

---

## 6. 정직한 한계

- **학습 seed 1개.** obs 5.5% vs (c) 9.5%의 차이는 seed 하나로는 우연일 수 있는
  크기다. 정확한 결론은 **"(c) > (a)를 지지할 수 없다"**이지
  **"(a) > (c)"가 아니다.** 어느 방향도 지금은 주장할 수 없다.
- **선택된 스냅샷 시점이 다르다** (obs ep1000, both ep2500, true ep3500).
  같은 프로토콜로 골랐으나 학습 진행도 차이가 비교에 잡음을 더한다.
- **BR seed 1개.** worst-case는 최강 공격을 보고해야 하는데 공격자도 단일 seed다.
- **TD3 baseline만 twin-min**을 쓴다(§2 근거). 축약 방식이 행마다 다른 것은
  설계상 의도이나, 완전히 통제된 비교는 아니다.

---

## 7. 다음 단계

1. **복수 seed 재학습 (최우선, 최소 3 seed)** — (a)obs / (c)both.
   현재 데이터로는 어느 쪽도 주장할 수 없으므로, 이것 없이는 논문 주장을 세울 수 없다.
2. 결과에 따라 논문 주장 재설정:
   - seed를 늘려도 (a)≈(c)이면 → **"비대칭 critic은 이 과제에서 필요하지 않다"**와
     **"비용 설계 미보정이 알고리즘 비교 결론을 뒤집는다"**를 함께 주장.
     후자는 더 일반적이고 방법론적으로 유용한 기여다.
   - (c)가 우세해지면 → 기존 주장 복원 + ζ 보정의 필요성을 추가 기여로.
3. bias와 추락률이 다른 답을 주는 문제 — 두 지표를 어떻게 종합할지 정해야 한다
   (운용 관점에서 추락이 압도적으로 중요하다면 추락률 우선이 타당).

---

## 8. 재현 명령

```bash
# 비교군 재학습 (ζ=10000, 단일 Q)
for c in obs true; do
  python train_phase2.py --critic $c --zeta 10000 --twin_reduce none --critic_loss mse \
    --run_name z10k_$c --max_episodes 6000 --lr_adv 2.5e-5 \
    --warmstart logs/phase1_rddpg_v3/checkpoints/rddpg_final.pt
done
for s in none random; do
  python train_phase2_td3.py --spoof $s --zeta 10000 --max_episodes 6000 \
    --run_name z10k_td3_$s --warmstart logs/phase1_td3/checkpoints/td3_ep3000.pt
done

# 모델별 체크포인트 선택 (선택 seed 7 ≠ 평가 seed 0)
python eval/select_checkpoint.py --zeta 10000 --episodes 20 --seed 7 --link \
  --run logs/z10k_obs logs/z10k_true logs/z10k_td3_none logs/z10k_td3_random \
        logs/z10k_Ap_single_mse logs/z10k_A_twin_min

# BR 공격자 학습 + 최강 후보 선택 (정책마다)
python train_best_response.py --victim logs/z10k_obs/checkpoints/selected.pt \
    --zeta 10000 --run_name br_z10k_obs
python eval/select_br.py --victim logs/z10k_obs/checkpoints/selected.pt \
    --br_dir logs/br_z10k_obs/checkpoints --zeta 10000 --episodes 40 --link

# 최종 매트릭스
python eval/evaluation_matrix.py --zeta 10000 --episodes 200 --drift_rate 1.0 --seed 0 \
    --policy obs=... --policy true=... --policy both=... \
    --policy td3=... --policy dr=... --policy both_twinmin=... \
    --br obs=... --br true=... --br both=... --br td3=... --br dr=... --br both_twinmin=... \
    --out eval_results/phase2_matrix_z10k.csv
```
