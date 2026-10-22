#!/usr/bin/env bash
cd "$(cd "$(dirname "$0")" && pwd)"
export PYTHONUTF8=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
SP="/c/Users/user/AppData/Local/Temp/claude/c--Minsuk/8abe6ee5-ccd3-4459-ac2c-2966a6de3e7b/scratchpad"
PY=/c/Users/user/anaconda3/envs/uav/python.exe; L=logs
$PY -u "$SP/verify_pick.py" --name TD3_s1  --victim $L/long5_td3/checkpoints/selected.pt       --dir 0 0 1            --spd 0.3 > vp1.out 2>&1 &
$PY -u "$SP/verify_pick.py" --name TD3_s2  --victim $L/long5_td3_s2/checkpoints/selected.pt    --dir 1 0 0            --spd 0.3 > vp2.out 2>&1 &
$PY -u "$SP/verify_pick.py" --name TD3_s5  --victim $L/long5_td3_s5/checkpoints/selected.pt    --dir 0.7071 -0.7071 0 --spd 0.3 > vp3.out 2>&1 &
$PY -u "$SP/verify_pick.py" --name RARL_s5 --victim $L/long5_rarl_s5/checkpoints/selected.pt   --dir -0.7071 0.7071 0 --spd 1.0 > vp4.out 2>&1 &
$PY -u "$SP/verify_pick.py" --name DR_s4   --victim $L/long5_druni_s4/checkpoints/selected.pt  --dir -0.7071 0.7071 0 --spd 1.0 > vp5.out 2>&1 &
wait
echo "[vp] 완료 $(date +'%H:%M')"
