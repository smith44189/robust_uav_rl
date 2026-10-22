#!/usr/bin/env bash
# 최악 스크립트 공격 애니메이션 — 범례 수정판
#   (A) 네 정책 한 그림  : 직접 비교용. 공격 모서리를 공통으로 고정해야 3D 길이
#                          비교가 성립한다(코드 주석 참조) → (-1,-1,+1) 사용
#                          (표5 에서 RDDPG s1·DR s2·DR s4 의 1위, 최다 선택)
#   (B) 정책별 개별 그림 : 각자의 표5 1위 조합. 범례 2열로 잘리지 않는다.
cd "$(cd "$(dirname "$0")" && pwd)"
export PYTHONUTF8=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=/c/Users/user/anaconda3/envs/uav/python.exe
L=logs; O=eval_results/anim_worst; mkdir -p $O
T="--zeta 28000 --episode_len 20 --mu_max_xy 1.0 --mu_max_z 0.3 \
--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"

# ── (A) 4정책 한 그림, 공통 모서리, seed 고정 ──
$PY -u eval/plot_traj3d.py $T --attacks clean corner \
  --corner -1 -1 1 --gif_attack corner --pick_episodes 1 --seed 4000 \
  --policy "TD3=$L/long5_td3/checkpoints/selected.pt" \
  --policy "RARL=$L/long5_rarl_s4/checkpoints/selected.pt" \
  --policy "RDDPG=$L/long5_box_rddpg/checkpoints/selected.pt" \
  --policy "RDDPG+DR=$L/long5_druni_s4/checkpoints/selected.pt" \
  --out_png "$O/ALL4.png" --out_gif "$O/ALL4.gif" --stride 2 --fps 15 \
  > "$O/ALL4.log" 2>&1 &

# ── (B) 정책별 개별 (표5 의 각자 1위 조합) ──
one(){ $PY -u eval/plot_traj3d.py $T --attacks clean corner \
    --corner $3 $4 $5 --gif_attack corner --pick_episodes 1 --seed 4000 \
    --policy "$1=$L/$2/checkpoints/selected.pt" \
    --out_png "$O/$1.png" --out_gif "$O/$1.gif" --stride 2 --fps 15 \
    > "$O/$1.log" 2>&1 & }
one TD3       long5_td3         1  1  1
one RARL      long5_rarl_s4    -1 -1 -1
one RDDPG     long5_box_rddpg  -1 -1  1
one RDDPG_DR  long5_druni_s4   -1 -1  1
wait
echo "[animW2] 완료 $(date +'%H:%M')"
ls -la $O/*.gif $O/*.png 2>/dev/null | awk '{printf "  %-44s %9sB\n",$9,$5}'
