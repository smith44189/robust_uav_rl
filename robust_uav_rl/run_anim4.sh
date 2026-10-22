#!/usr/bin/env bash
# 4조건 대표 정책 1개씩 — BR 이 고른 최악 모서리로 GIF
cd "$(cd "$(dirname "$0")" && pwd)"
export PYTHONUTF8=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=/c/Users/user/anaconda3/envs/uav/python.exe
L=logs; O=eval_results/anim
mkdir -p $O
T="--zeta 28000 --episode_len 20 --mu_max_xy 1.0 --mu_max_z 0.3 \
--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
# BR 이 실제로 고른 최빈 모서리를 --corner 로 지정한다 (br_eval 표 D)
one(){ # $1=이름 $2=런 $3..$5=모서리 부호
  $PY -u eval/plot_traj3d.py $T --attacks clean corner \
    --corner $3 $4 $5 --gif_attack corner \
    --policy "$1=$L/$2/checkpoints/selected.pt" \
    --out_png "$O/$1.png" --out_gif "$O/$1.gif" \
    --pick_episodes 12 --stride 2 --fps 15 > "$O/$1.log" 2>&1 &
}
one TD3        long5_td3           -1 -1 -1     # TD3 s1  최빈 (−1,−1,−1) 50%
one RARL       long5_rarl_s4       -1 -1 -1     # RARL s4 최빈 (−1,−1,−1) 98%
one RDDPG      long5_box_rddpg      1  1  1     # RDDPG s1 최빈 (+1,+1,+1) 98%
one RDDPG_DR   long5_druni_s4       1 -1  1     # DR s4   최빈 (+1,−1,+1) 98%
wait
echo "[anim] 완료 $(date +'%H:%M')"
ls -la $O/*.gif $O/*.png 2>/dev/null | awk '{printf "  %-46s %s\n",$9,$5"B"}'
