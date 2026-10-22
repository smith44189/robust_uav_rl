#!/usr/bin/env bash
# 추정기 없는 대조군 — Phase 7 의 핵심 질문에 답하기 위한 팔.  2026-09-09
#
# ══ 왜 필요한가 ═══════════════════════════════════════════════════════════
#   run_boxfree.sh 의 세 팔(td3 / rddpg / dru)은 **전부 추정기가 켜져 있다.**
#   그 세 팔은 "적대적 학습이 도움이 되는가"(Phase 6 의 질문)에 답하지만,
#   "추정기가 도움이 되는가"(Phase 7 의 질문)에는 답할 수 없다 — 대조군이 없다.
#
#   ★이미 학습된 정책에 estimator=none 을 걸어 재평가하는 것으로는 안 된다.
#     그것은 "추정기가 고장나면 어떻게 되는가"(강건성)를 재는 것이고,
#     "추정기를 넣은 것이 이득이었나"(설계)가 아니다.  정책이 μ̂ 를 쓰도록
#     학습됐으므로 μ̂ 를 0 으로 만들면 불공정하다.
#
# ══ 왜 깨끗한 비교가 되는가 (실측 확인) ═══════════════════════════════════
#   estimator=none 도 관측 차원을 유지한다:
#       estimator=rhofree   STATE_DIM=17  관측=68  최대|μ̂|=1.0433
#       estimator=none      STATE_DIM=17  관측=68  최대|μ̂|=0.0000
#   → 같은 68차원, 같은 과제, **추정기만 다르다.**  μ̂ 3칸이 상수 0 이 될 뿐이다.
#
# ══ 설계 ══════════════════════════════════════════════════════════════════
#   run_boxfree.sh 와 **--estimator 만 다르다.**  나머지 인자는 한 글자도 바꾸지 않는다
#   (상자 제거, σ_b=0.002, ε_ω=0.051, spoof_velocity random, 과제 규모, 예산).
#   그래야 2×2 설계가 성립한다:
#
#                       추정기 rhofree        추정기 none
#       적대적 학습 O    boxfree_dru_s*      boxfree_noest_dru_s*
#       적대적 학습 X    boxfree_td3_s*      boxfree_noest_td3_s*
#
#   ★kf_q_mudot / q_nu_ddot / no_estimator_box 는 estimator=none 에서 무시되지만
#     **그대로 넘긴다** — 인자 목록이 달라지면 나중에 "무엇이 달랐나" 를 추적할 때
#     혼동이 생긴다.  환경이 무시하는 것이 명시적으로 안전하다.
#
# ══ 사용 ══════════════════════════════════════════════════════════════════
#   bash run_boxfree_noest.sh both   # dru + td3, 10런  (2×2 완성 — 권장)
#   bash run_boxfree_noest.sh dru    # dru 만, 5런     (1×2)
cd "$(cd "$(dirname "$0")" && pwd)"

WHICH="${1:-both}"
case "$WHICH" in both|dru|td3) ;; *)
  echo "사용법: bash run_boxfree_noest.sh [both|dru|td3]"; exit 2;; esac

export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

log(){ echo "[noest] $1  $(date +'%m-%d %H:%M:%S')"; }
PY=python
if ! $PY -c "import torch" >/dev/null 2>&1; then
  for C in "/c/Users/user/anaconda3/etc/profile.d/conda.sh" \
           "$HOME/miniconda3/etc/profile.d/conda.sh" \
           "$HOME/anaconda3/etc/profile.d/conda.sh"; do
    [ -f "$C" ] && . "$C" && conda activate uav && break
  done
fi
$PY -c "import torch" || { echo "[noest] torch 없음"; exit 1; }

# ── 관문: 회귀 + 인자 표류 (run_boxfree.sh 와 같은 규약) ────────────────────
log "회귀 검사 …"
$PY tools/regression.py > logs_noest_regression.out 2>&1 || {
  echo "[noest] ☠ 회귀 실패 — logs_noest_regression.out 확인"; exit 1; }
grep -E "^(OK|DIFF|★|☠)" logs_noest_regression.out
log "인자 표류 검사 …"
$PY tools/argdrift.py > logs_noest_argdrift.out 2>&1 || {
  echo "[noest] ☠ 인자 표류 — logs_noest_argdrift.out 확인"; exit 1; }
grep -E "표류|키워드" logs_noest_argdrift.out
log "두 관문 통과"

# ★run_boxfree.sh 와 --estimator 한 곳만 다르다
TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
SENS="--sensor_noise_p 1.0 --spoof_velocity random --estimator none \
--kf_q_mudot 1e-4 --q_nu_ddot 1e-4 --imu_bias_sd 0.002 \
--no_estimator_box --no_mu_clip --eps_yaw_rate 0.051"
COMMON="--zeta 28000 --episode_len 20 --max_steps 2000000 --max_episodes 300000 \
--save_freq 100000 --warmup_steps 25000 --twin_reduce none --actor_delay 0 \
--mu_max_xy 1.0 --mu_max_z 0.3 $TASK $SENS"
RD="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 \
--critic_loss mse --lr_adv 1e-4"

n=0
for S in 1 2 3 4 5; do
  if [ "$WHICH" = "both" ] || [ "$WHICH" = "dru" ]; then
    nohup $PY -u train_phase2.py $COMMON $RD --dr_corner_prob 0.3 --dr_uniform \
      --seed $S --run_name boxfree_noest_dru_s$S \
      > logs_boxfree_noest_dru_s$S.out 2>&1 &
    n=$((n+1))
  fi
  if [ "$WHICH" = "both" ] || [ "$WHICH" = "td3" ]; then
    nohup $PY -u train_phase2_td3.py $COMMON --spoof none \
      --seed $S --run_name boxfree_noest_td3_s$S \
      > logs_boxfree_noest_td3_s$S.out 2>&1 &
    n=$((n+1))
  fi
done
log "$n 런 기동 완료 ($WHICH) — 대기"
wait
log "★대조군 학습 완료★"
