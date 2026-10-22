#!/usr/bin/env bash
# 최악 스크립트 공격 확정 측정 — 선택 40 seed / 평가 40 seed(분리), 후보 108개
cd "$(cd "$(dirname "$0")" && pwd)"
export PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SP="/c/Users/user/AppData/Local/Temp/claude/c--Minsuk/8abe6ee5-ccd3-4459-ac2c-2966a6de3e7b/scratchpad"
PY=/c/Users/user/anaconda3/envs/uav/python.exe; L=logs
log(){ echo "[w2] $1 $(date +'%m-%d %H:%M')"; }
run(){ $PY -u "$SP/worst_v2.py" --name "$1" --victim "$L/$2/checkpoints/selected.pt" > "w2_$1.out" 2>&1 & }
log "1회차 (9 정책)"
run TD3_s1 long5_td3;        run TD3_s2 long5_td3_s2;    run TD3_s3 long5_td3_s3
run TD3_s4 long5_td3_s4;     run TD3_s5 long5_td3_s5
run RARL_s1 long5_rarl_s1;   run RARL_s2 long5_rarl_s2;  run RARL_s3 long5_rarl_s3
run RARL_s4 long5_rarl_s4
wait; log "1회차 완료"
log "2회차 (9 정책)"
run RARL_s5 long5_rarl_s5
run RDDPG_s1 long5_box_rddpg; run RDDPG_s3 long5_box_rddpg_s3; run RDDPG_s5 long5_box_rddpg_s5
run DR_s1 long5_druni_s1;    run DR_s2 long5_druni_s2;   run DR_s3 long5_druni_s3
run DR_s4 long5_druni_s4;    run DR_s5 long5_druni_s5
wait; log "2회차 완료 — 18/18"
