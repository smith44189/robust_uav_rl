#!/bin/bash
# ════════════════════════════════════════════════════════════════════════════
# 갈래 C — 적대자 배리어 실험 (2026-08-19 야간)
#
# ★★ 격리 원칙 — 기존 결과에 절대 영향을 주지 않는다 ★★
#   1. 새 런은 전부 `logs/bar_*` — 기존 logs/{dr_,f_}* 를 건드리지 않는다
#   2. select_checkpoint 는 --run 에 bar_* 만 넘긴다 → 기존 selected.pt 무보존
#   3. 환경 인자 mu_barrier 기본값 0 → 배리어 OFF면 기존 동작과 바이트 동일
#   4. 배리어 항은 _last_c_bar 에만 담고 _last_c_user 에는 넣지 않는다
#      → evaluation_matrix 의 ep_cost·track_cost 가 배리어와 무관하게 유지되어
#        기존 매트릭스 수치와 같은 자로 비교 가능
#   5. Phase3.5_결과정리.md 는 수정하지 않는다 (논의 후 결정)
#   6. 500ep 매트릭스는 돌리지 않는다 — 헤드라인 결과에 닿는 작업이므로 보류
#
# ■ 가설
#   현재 비용 c_user − η²‖μ‖² 은 naive 피해자 상대로 J(m)=(α−η²)m² 이라
#   m에 대해 단조 → 내부해가 없다 → 적대자 최적이 경계(박스). 그 결과:
#     (i)  η가 연속 조절자가 아니라 임계 스위치로 퇴화 (TD3 상대 η=0.5~3.0에서 최적 고정)
#     (ii) μ가 clip 경계에 앉으면 ∂clip(μ_prev+μ̇Δt)/∂μ̇ = 0 → 적대자 그래디언트 소멸
#     (iii) 로짓이 신호 없이 표류 → tanh 포화 → 실효 lr이 사용자의 1/13 (500k~1M 실측)
#   배리어 +η_b·log(1−‖μ‖²/R²)가 최적해를 내부로 옮겨 셋을 함께 해소하는가?
#
# ■ 예측 (α=10, η=2, R=1.2×박스대각=1.735)
#     m* = √(R² − η_b/(α−η²))
#     η_b=8 → 1.295 | η_b=14 → 0.822 | η_b=17 → 0.420      (박스대각 1.446)
#   현재 배리어 없는 적대자 실측: s1=1.098, s3=0.479
#
# ■ 판정 관문 (셋 다 봐야 한다)
#   ① 포화가 풀리는가       — logit_drift.py: 적대자 >2 비율이 48~53% → 크게 감소?
#   ② m*를 따라가는가       — adv_J.py: 측정 ‖μ‖ ≈ 예측 m* ?  η_b가 dial인가?
#   ③ 피해자가 망가지지 않는가 — 이륙/수렴 실패율, bias 기울기(거부 능력)
#   ★①이 되고 ③이 깨지면 "적대자는 고쳤지만 대가가 크다"가 결론이다.
# ════════════════════════════════════════════════════════════════════════════
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3          # 24코어 / 8병렬
log(){ echo "[bar] $1 $(date +'%m-%d %H:%M')"; }

# 기존 최선 설정과 배리어만 다르게 (--mu_barrier 외 전부 동일)
BASE="--critic true --adv_action_mode velocity --eta 2 --zeta 1000 \
--twin_reduce none --critic_loss mse --lr_adv 1e-4 --episode_len 20 \
--max_steps 2000000 --max_episodes 300000 --save_freq 50000 \
--warmup_steps 25000 --actor_delay 0 --mu_barrier_radius 1.2"

log "════ 학습 8런 시작 (2M 스텝, 8병렬) ════"
# ── A군: DR 없음 — 배리어가 적대자에 미치는 영향만 분리. 대조군 = f_rddpg_s1,s2
for CFG in "8 1" "8 2" "14 1" "14 2" "17 1"; do
  set -- $CFG; EB=$1; S=$2
  nohup python -u train_phase2.py $BASE --mu_barrier $EB --seed $S \
    --run_name bar_e${EB}_s${S} > logs_bar_e${EB}_s${S}.out 2>&1 &
done
# ── B군: DR 포함 — 실전 설정. 대조군 = dr_rddpg_s1,s2
for CFG in "14 1" "14 2" "8 1"; do
  set -- $CFG; EB=$1; S=$2
  nohup python -u train_phase2.py $BASE --mu_barrier $EB --dr_corner_prob 0.3 --seed $S \
    --run_name bar_e${EB}_dr_s${S} > logs_bar_e${EB}_dr_s${S}.out 2>&1 &
done
wait
log "════ 학습 완료 ════"

RUNS="bar_e8_s1 bar_e8_s2 bar_e14_s1 bar_e14_s2 bar_e17_s1 \
bar_e14_dr_s1 bar_e14_dr_s2 bar_e8_dr_s1"

# ── 관문 ① 포화·그래디언트 배율 ────────────────────────────────────────────
log "관문 ① 포화/그래디언트 (logit_drift)"
: > bar_gate1_logit.out
for R in $RUNS; do
  echo "######## $R ########" >> bar_gate1_logit.out
  python -u eval/logit_drift.py --run logs/$R --episodes 8 2>&1 \
    | sed -n '/스텝/,/W노름/p' >> bar_gate1_logit.out
done
# 대조군(배리어 없음)도 같은 형식으로 다시 찍어 나란히 비교
for R in f_rddpg_s1 f_rddpg_s2 dr_rddpg_s1 dr_rddpg_s2; do
  echo "######## [대조] $R ########" >> bar_gate1_logit.out
  python -u eval/logit_drift.py --run logs/$R --episodes 8 2>&1 \
    | sed -n '/스텝/,/W노름/p' >> bar_gate1_logit.out
done
log "관문 ① 완료"

# ── 관문 ③-a 이륙/수렴 + 체크포인트 선택 (bar_* 만!) ──────────────────────
log "관문 ③-a 이륙/수렴 (select_checkpoint — bar_* 만)"
python -u eval/select_checkpoint.py \
  --run $(for R in $RUNS; do printf 'logs/%s ' $R; done) \
  --zeta 1000 --episode_len 20 --episodes 25 --seed 7 --link \
  --min_alt_ratio 0.5 > bar_gate3_select.out 2>&1
sed -n '/모델별 최선/,$p' bar_gate3_select.out
log "관문 ③-a 완료"

# ── 관문 ② 학습된 적대자의 ‖μ‖ 와 J ──────────────────────────────────────
log "관문 ② 적대자 ‖μ‖ vs 예측 m* (adv_J)"
python -u eval/adv_J.py --zeta 1000 --episode_len 20 --episodes 40 --seed 9 --eta 2.0 \
  $(for R in $RUNS; do printf -- '--policy %s=logs/%s/checkpoints/selected.pt ' $R $R; done) \
  $(for R in f_rddpg_s1 f_rddpg_s2 dr_rddpg_s1 dr_rddpg_s2; do \
      printf -- '--policy 대조_%s=logs/%s/checkpoints/selected.pt ' $R $R; done) \
  > bar_gate2_advJ.out 2>&1
log "관문 ② 완료"

# ── 관문 ③-b 피해자의 거부 능력이 유지되는가 ──────────────────────────────
log "관문 ③-b 거부 능력 (mu_sweep, 배리어 없는 표준 환경에서)"
python -u eval/mu_sweep.py --corner 1 1 -1 --scales 0.0 0.25 0.5 0.75 1.0 \
  --episodes 40 --zeta 1000 --episode_len 20 --ramp_rate 1.0 --eta 2.0 \
  --eta_sweep 0.5 1.0 2.0 3.0 \
  $(for R in $RUNS; do printf -- '--policy %s=logs/%s/checkpoints/selected.pt ' $R $R; done) \
  $(for R in f_rddpg_s1 dr_rddpg_s1 dr_rddpg_s3; do \
      printf -- '--policy 대조_%s=logs/%s/checkpoints/selected.pt ' $R $R; done) \
  > bar_gate3_sweep.out 2>&1
log "관문 ③-b 완료"

log "════ 전체 종료 ════"
echo
echo "결과 파일:"
echo "  bar_gate1_logit.out   관문① 포화/그래디언트 배율 (배리어 vs 대조)"
echo "  bar_gate2_advJ.out    관문② 적대자 ‖μ‖ 와 J"
echo "  bar_gate3_select.out  관문③-a 이륙/수렴 실패율"
echo "  bar_gate3_sweep.out   관문③-b 거부 능력(bias 기울기)"
echo "  logs_bar_*.out        학습 로그 8개"
echo
echo "★기존 결과 무영향 확인: logs/{dr_,f_}*/checkpoints/selected.pt 미변경,"
echo "  eval_results/*.csv 미변경, Phase3.5_결과정리.md 미변경"
