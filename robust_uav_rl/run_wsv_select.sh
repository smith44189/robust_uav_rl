#!/usr/bin/env bash
# warmstart 검증 판정 — run_ws_verify.sh 가 정한 "고도비 >= 0.5" 를 실제로 잰다.  2026-09-09
#
#   run_ws_verify.sh 는 4런을 300k 스텝까지 완주시켰으나(09-09 16:37) 판정을
#   내리지 않았다.  학습 로그에는 고도가 없으므로 select_checkpoint.py 로 잰다.
#   인자는 run_ws_verify.sh 의 TASK/SENS/COMMON 과 문자 단위로 일치해야 한다 —
#   다르면 68차원 정책을 다른 과제에서 채점하게 된다(전례 2회).
cd "$(cd "$(dirname "$0")" && pwd)"

export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
PY=python
if ! $PY -c "import torch" >/dev/null 2>&1; then
  for C in "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    [ -f "$C" ] && . "$C" && conda activate uav && break; done
fi
$PY -c "import torch" || { echo "[sel] torch 없음"; exit 1; }

TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
SENS="--sensor_noise_p 1.0 --spoof_velocity random --estimator rhofree \
--kf_q_mudot 1e-4 --q_nu_ddot 1e-4 --imu_bias_sd 0.002 \
--no_estimator_box --no_mu_clip --eps_yaw_rate 0.051"
COMMON="--zeta 28000 --episode_len 20 --mu_max_xy 1.0 --mu_max_z 0.3 $TASK $SENS"

# ★ --link 없음 — 이번 실행의 목적은 이륙 여부 판정이지 대표 정책 선정이 아니다.
#   seed 7 은 스크립트 기본값(최종 evaluation_matrix 와 반드시 다른 값을 쓸 것).
for R in wsv_dru_s1 wsv_dru_s2 wsv_td3_s1 wsv_td3_s2; do
  nohup $PY -u eval/select_checkpoint.py --run logs/$R \
    $COMMON --episodes 10 --seed 7 --min_alt_ratio 0.5 \
    > logs_sel_$R.out 2>&1 &
done
echo "[sel] 4개 기동 — $(date +'%m-%d %H:%M:%S')"
wait
echo "[sel] ★판정 완료★ — $(date +'%m-%d %H:%M:%S')"
