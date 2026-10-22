#!/usr/bin/env bash
# ALL4 를 2×2 로 재생성 — 패널을 크게
cd "$(cd "$(dirname "$0")" && pwd)"
export PYTHONUTF8=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
PY=/c/Users/user/anaconda3/envs/uav/python.exe
L=logs; O=eval_results/anim_final
$PY -u eval/plot_traj3d.py \
  --zeta 28000 --episode_len 20 --mu_max_xy 1.0 --mu_max_z 0.3 \
  --target_xy_range 6 --target_z_range 1 3 --fail_radius 14 \
  --pick_episodes 1 --seed 4000 --stride 2 --fps 15 \
  --attacks clean corner --corner -1 -1 1 --gif_attack corner \
  --rad 3.05 --gif_cols 2 \
  --policy "TD3=$L/long5_td3/checkpoints/selected.pt" \
  --policy "RARL=$L/long5_rarl_s4/checkpoints/selected.pt" \
  --policy "RDDPG=$L/long5_box_rddpg/checkpoints/selected.pt" \
  --policy "RDDPG+DR=$L/long5_druni_s4/checkpoints/selected.pt" \
  --out_png "$O/ALL4_2x2.png" --out_gif "$O/ALL4_2x2.gif" > "$O/ALL4_2x2.log" 2>&1
echo "[2x2] 완료 $(date +'%H:%M')"
grep -h "사용 반경\|저장 →\|⚠" "$O/ALL4_2x2.log" | sed 's/^/  /'
ls -la $O/ALL4_2x2.* | awk '{printf "  %-42s %10sB\n",$9,$5}'
