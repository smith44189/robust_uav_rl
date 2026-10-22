#!/usr/bin/env bash
cd "$(cd "$(dirname "$0")" && pwd)"
export PYTHONUTF8=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=/c/Users/user/anaconda3/envs/uav/python.exe
L=logs
run(){ $PY -u eval/br_eval.py --name "$1" --victim "$L/$2/checkpoints/selected.pt" \
        --br_dir "$L/brf_$3/checkpoints" --n_sel 15 --n_eval 40 > "bre_$1.out" 2>&1 & }
run TD3_s1    long5_td3           td3_s1
run TD3_s2    long5_td3_s2        td3_s2
run RARL_s1   long5_rarl_s1       rarl_s1
run RARL_s2   long5_rarl_s2       rarl_s2
run RDDPG_s1  long5_box_rddpg     rddpg_s1
run RDDPG_s5  long5_box_rddpg_s5  rddpg_s5
run DR_s4     long5_druni_s4      dr_s4
run DR_s5     long5_druni_s5      dr_s5
wait
echo "[bre] 완료 $(date +'%m-%d %H:%M')"
