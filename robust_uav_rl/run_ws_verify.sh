#!/usr/bin/env bash
# warmstart 검증 — 이륙 실패가 해결되는가.  2026-09-09
#
# ■ 배경
#   run_boxfree.sh 15런이 완주했으나 dru·td3 가 **이륙하지 않았다**
#   (고도비 0.02~0.21, 목표 2.18 m 에 실제 0.04~0.45 m).
#   추락률이 좋아 보인 것은 "날지 않으면 추락도 안 하기" 때문이다.
#   td3 는 학습 중 기만이 아예 없는데도(--spoof none) 실패했으므로
#   원인은 상자 제거나 σ_b 가 아니라 **from-scratch 호버 습득 실패**다.
#
# ■ warmstart 원본을 바꿨다
#   저장소 기본 원본 phase1_rddpg 는 **쓸모없다** — 제로샷으로 자기 과제에서도
#   2초 만에 추락한다(고도비 0.07, 추락 100%).  그 사이 과제 규모가
#   1.5 m → 6 m, 실패반경 5 → 14 m 로 커진 탓으로 보인다.
#
#   제로샷 측정(현재 환경: 상자 제거 + 센서 68차원, 학습 0 스텝):
#     long5_druni_s4  고도비 1.06  위치오차 0.71 m  추락  0%  602스텝  ★최선
#     yaw_druni_s2    고도비 1.06  위치오차 0.76 m  추락 12%  565스텝
#     yaw_td3_s1      고도비 0.85  위치오차 1.23 m  추락 25%  544스텝  (TD3 키)
#     phase1_rddpg    고도비 0.08  위치오차 5.94 m  추락100%  132스텝  ☠
#
#   → RDDPG 계열은 long5_druni_s4, TD3 계열은 yaw_td3_s1 에서 출발한다
#     (각 계보의 정책에서 출발해야 초기화 이점이 공정하다 — 저장소 규약).
#
# ■ 차원 확장
#   두 원본 모두 52차원(센서 없음)이고 현재는 68차원이다.
#   프레임 단위 0 채움으로 확장한다 (float64 에서 오차 정확히 0 검증).
#
# ■ 판정
#   300k 스텝 후 고도비 ≥ 0.5 를 유지하면 성공 → 전체 재실행
#   지면으로 내려앉으면 실패 → 다른 대책 필요
cd "$(cd "$(dirname "$0")" && pwd)"

export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
log(){ echo "[wsv] $1  $(date +'%m-%d %H:%M:%S')"; }
PY=python
if ! $PY -c "import torch" >/dev/null 2>&1; then
  for C in "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    [ -f "$C" ] && . "$C" && conda activate uav && break; done
fi
$PY -c "import torch" || { echo "[wsv] torch 없음"; exit 1; }

WS_RDDPG="logs/long5_druni_s4/checkpoints/selected.pt"
WS_TD3="logs/yaw_td3_s1/checkpoints/td3_final.pt"
for f in "$WS_RDDPG" "$WS_TD3"; do
  [ -f "$f" ] || { echo "[wsv] ☠ warmstart 원본 없음: $f"; exit 1; }
done

log "회귀 검사 …"
$PY tools/regression.py > logs_wsv_regression.out 2>&1 || {
  echo "[wsv] ☠ 회귀 실패"; exit 1; }
grep -E "^(OK|★|☠)" logs_wsv_regression.out
log "관문 통과"

TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
SENS="--sensor_noise_p 1.0 --spoof_velocity random --estimator rhofree \
--kf_q_mudot 1e-4 --q_nu_ddot 1e-4 --imu_bias_sd 0.002 \
--no_estimator_box --no_mu_clip --eps_yaw_rate 0.051"
COMMON="--zeta 28000 --episode_len 20 --max_steps 300000 --max_episodes 300000 \
--save_freq 50000 --warmup_steps 25000 --twin_reduce none --actor_delay 0 \
--mu_max_xy 1.0 --mu_max_z 0.3 $TASK $SENS"
RD="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 \
--critic_loss mse --lr_adv 1e-4"

log "4런 (dru·td3 × 시드 1,2), 300k 스텝, 약 50분 예상"
for S in 1 2; do
  nohup $PY -u train_phase2.py $COMMON $RD --dr_corner_prob 0.3 --dr_uniform \
    --warmstart "$WS_RDDPG" --seed $S --run_name wsv_dru_s$S \
    > logs_wsv_dru_s$S.out 2>&1 &
  nohup $PY -u train_phase2_td3.py $COMMON --spoof none \
    --warmstart "$WS_TD3" --seed $S --run_name wsv_td3_s$S \
    > logs_wsv_td3_s$S.out 2>&1 &
done
log "4런 기동 완료 — 대기"
wait
log "★검증 학습 완료★"
