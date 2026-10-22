#!/usr/bin/env bash
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUTF8=1
PY=/c/Users/user/anaconda3/envs/uav/python.exe
G="--episodes 15 --rates 0.05 0.105 0.15 0.2 0.3 1.0 --seed 9"
$PY -u eval/attack_grid.py $G \
  --policy "TD3 s1=logs/long5_td3/checkpoints/selected.pt" \
  --policy "적대자만 s1=logs/long5_box_rddpg/checkpoints/selected.pt" \
  --policy "적대자만 s3=logs/long5_box_rddpg_s3/checkpoints/selected.pt" \
  --policy "적대자만 s5=logs/long5_box_rddpg_s5/checkpoints/selected.pt" > gz_A.out 2>&1 &
$PY -u eval/attack_grid.py $G \
  --policy "균등DR s1=logs/long5_druni_s1/checkpoints/selected.pt" \
  --policy "균등DR s2=logs/long5_druni_s2/checkpoints/selected.pt" \
  --policy "균등DR s3=logs/long5_druni_s3/checkpoints/selected.pt" \
  --policy "균등DR s4=logs/long5_druni_s4/checkpoints/selected.pt" \
  --policy "균등DR s5=logs/long5_druni_s5/checkpoints/selected.pt" > gz_B.out 2>&1 &
wait
echo "[gz] 완료 $(date +'%m-%d %H:%M')"
