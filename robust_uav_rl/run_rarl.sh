#!/bin/bash
# η 소거실험 (RDDPG−H∞) — 적대자는 학습하되 H∞ 페널티(−η²‖μ‖²)만 없는 조건. 2026-08-25.
#
# ★★ 이름 주의 — 이것은 "RARL"이 아니다 ★★
#   원 RARL(Pinto et al. ICML 2017) Algorithm 1 은 "Input: Environment E;
#   Stochastic policies µ and ν" 이고 TRPO 로 학습한다. 논문에 deterministic 이라는
#   단어는 나오지 않는다. 갱신도 교대식이다(N_µ 회 주인공 → 적대자 고정 → 교대).
#   우리 적대자는 결정론적이고 동시 GDA 이므로 충실한 재현이 아니다.
#
#   충실한 RARL 기준선을 만들려면 셋이 필요하다:
#     ① 확률적 적대자 정책   ② 교대 갱신(--actor_update alternating, 미검증)
#     ③ H∞ 페널티 없음 (η=0) ← 이 스크립트가 만족하는 유일한 항목
#   ①을 구현하면 ②③과 합쳐 충실한 RARL 이 되고, ①+η=2 가 본안이 된다.
#
#   따라서 이 실행의 결과는 논문에서 "RARL" 이 아니라
#   "H∞ 항 소거(η=0)" 로 표기해야 한다. run_name 의 rarl_ 접두사는 실행 중
#   이름을 바꾸면 아래 선택 단계가 깨지므로 그대로 두되, 보고 라벨은 분리한다.
#
# ■ 무엇을 가르는 실험인가
#   지금까지 "적대자만" 쓴 RDDPG는 baseline보다 나빴고(worst_corner 24.97 vs 22.47),
#   그 원인은 학습된 적대자가 에피소드마다 한 방향만 파고들어(30ep 중 29회 같은 모서리)
#   나머지 7방향이 무방비로 남는 것이었다. 모서리 DR이 이를 교정한다.
#
#   그렇다면 방향 편식의 원인은 무엇인가? 후보가 둘이다:
#     (A) H∞ 페널티 — η가 적대자를 박스 내부해로 물러나게 만들고, 그 내부해가
#         방향 특정적이다 (Phase4_사양 §5.3: "피해자가 거부하면 적대자가 스스로 물러난다")
#     (B) 결정론적 정책 — 제로섬 게임은 일반적으로 순수전략 균형이 없는데
#         DDPG/TD3 계열 적대자는 혼합전략을 표현할 수 없어 한 점으로 붕괴한다
#
#   η=0 이 둘을 가른다:
#     RARL 이 방향을 고루 훑으면      → (A). H∞ 페널티가 편식을 유발했다는 뜻
#     RARL 도 한 방향으로 붕괴하면    → (B). 확률적 적대자로의 재정식화가 진짜 처방
#
# ■ 비교 상대 (전부 --dr_corner_prob 없음 = DR 없는 층위, 기존 런 재사용)
#     f_td3_s1~5    적대자 없음, H∞ 없음
#     f_rddpg_s1~5  적대자 있음, H∞ 있음 (η=2)
#     rarl_s1~5     적대자 있음, H∞ 없음 (η=0)   ← 이 스크립트
#     dr_rddpg_s1~8 적대자 + 모서리 DR (참고)
#
# ■ 지표 비교 가능성: 평가 지표는 전부 η와 무관하다.
#   env 의 _last_c_user 는 cp+cv+cro+ctr 이고 η²‖μ‖² 를 포함하지 않는다(코드 179행).
#   따라서 추종비용·총비용·추락률 모두 기존 표에 그대로 넣을 수 있다.
#
# ■ 주의: η=0 에서 박스를 함께 빼면 안 된다. 둘 다 없으면 최대화 문제가 유계가
#   아니어서 게임이 성립하지 않는다. 박스·rate 제약은 그대로 유지한다.

# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUTF8=1

log(){ echo "[rarl] $1 $(date +'%m-%d %H:%M')"; }

# 확정 레시피와 동일. 다른 것은 --eta 0 하나뿐이다.
RC="--critic true --adv_action_mode velocity --eta 0 --zeta 1000 --twin_reduce none \
--critic_loss mse --lr_adv 1e-4 --episode_len 20 --max_steps 2000000 \
--max_episodes 300000 --save_freq 50000 --warmup_steps 25000 --actor_delay 0"

log "RARL(η=0) seed 1~5 학습 시작 — 5런 동시, 약 8~9시간 예상"
for S in 1 2 3 4 5; do
  nohup python -u train_phase2.py $RC --seed $S --run_name rarl_s$S \
    > logs_rarl_s$S.out 2>&1 &
done
wait
log "학습 완료 — 체크포인트 선택 (블록 7, 이륙 필터 필수)"

python -u eval/select_checkpoint.py \
  --run logs/rarl_s1 logs/rarl_s2 logs/rarl_s3 logs/rarl_s4 logs/rarl_s5 \
  --zeta 1000 --episode_len 20 --episodes 30 --seed 7 --link --min_alt_ratio 0.5 \
  > sel_rarl.out 2>&1
sed -n '/모델별 최선/,$p' sel_rarl.out
log "스윕 완료"
