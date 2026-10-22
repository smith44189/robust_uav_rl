#!/usr/bin/env bash
# 남은 10 피해자에 대한 BR — 기존 8개와 ★완전히 같은 예산★ (600k, seed 0)
cd "$(cd "$(dirname "$0")" && pwd)"
export PYTHONUTF8=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/c/Users/user/anaconda3/envs/uav/python.exe
log(){ echo "[br2] $1 $(date +'%m-%d %H:%M')"; }
BRC="--objective track --zeta 28000 --episode_len 20 --max_steps 600000 \
--max_episodes 300000 --save_freq 100000 --warmup_steps 25000 --adv_action_mode velocity \
--eta 2 --mu_max_xy 1.0 --mu_max_z 0.3 \
--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
run(){ $PY -u train_best_response.py --victim "logs/$1/checkpoints/selected.pt" \
        $BRC --seed 0 --run_name "brf_$2" > "logs_brf_$2.out" 2>&1 & }

log "1회차 (5개)"
run long5_td3_s3        td3_s3
run long5_td3_s4        td3_s4
run long5_td3_s5        td3_s5
run long5_rarl_s3       rarl_s3
run long5_rarl_s4       rarl_s4
wait; log "1회차 완료"

log "2회차 (5개)"
run long5_rarl_s5       rarl_s5
run long5_box_rddpg_s3  rddpg_s3
run long5_druni_s1      dr_s1
run long5_druni_s2      dr_s2
run long5_druni_s3      dr_s3
wait; log "2회차 완료"

log "BR 평가 — 18 피해자 전부"
export OMP_NUM_THREADS=2
L=logs
ev(){ $PY -u eval/br_eval.py --name "$1" --victim "$L/$2/checkpoints/selected.pt" \
       --br_dir "$L/brf_$3/checkpoints" --n_sel 15 --n_eval 40 > "bre_$1.out" 2>&1 & }
ev TD3_s3   long5_td3_s3        td3_s3
ev TD3_s4   long5_td3_s4        td3_s4
ev TD3_s5   long5_td3_s5        td3_s5
ev RARL_s3  long5_rarl_s3       rarl_s3
ev RARL_s4  long5_rarl_s4       rarl_s4
ev RARL_s5  long5_rarl_s5       rarl_s5
ev RDDPG_s3 long5_box_rddpg_s3  rddpg_s3
ev DR_s1    long5_druni_s1      dr_s1
ev DR_s2    long5_druni_s2      dr_s2
ev DR_s3    long5_druni_s3      dr_s3
wait
log "전체 완료"
