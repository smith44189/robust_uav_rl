#!/usr/bin/env bash
# 각 조건 대표 정책 — ★자기 최악 스크립트 공격★ 으로 애니메이션
#   표 5 에서 확정된 조합을 그대로 쓴다 (선택 40 seed / 평가 40 seed 분리).
#   ★비교 가능하도록 seed 를 고정한다 (--pick_episodes 1 --seed 4000)
#     → 네 정책이 같은 목표·같은 초기조건을 받는다.
cd "$(cd "$(dirname "$0")" && pwd)"
export PYTHONUTF8=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=/c/Users/user/anaconda3/envs/uav/python.exe
L=logs; O=eval_results/anim_worst; mkdir -p $O
T="--zeta 28000 --episode_len 20 --mu_max_xy 1.0 --mu_max_z 0.3 \
--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
# $1=이름 $2=런 $3..$5=꼭짓점 부호 (표 5 의 1위 조합)
one(){ $PY -u eval/plot_traj3d.py $T --attacks clean corner \
    --corner $3 $4 $5 --gif_attack corner \
    --policy "$1=$L/$2/checkpoints/selected.pt" \
    --out_png "$O/$1.png" --out_gif "$O/$1.gif" \
    --pick_episodes 1 --seed 4000 --stride 2 --fps 15 > "$O/$1.log" 2>&1 & }
one TD3        long5_td3            1  1  1     # 표5: 꼭짓점(+1,+1,+1) @1.0
one RARL       long5_rarl_s4       -1 -1 -1     # 표5: 꼭짓점(-1,-1,-1) @1.0
one RDDPG      long5_box_rddpg     -1 -1  1     # 표5: 꼭짓점(-1,-1,+1) @1.0
one RDDPG_DR   long5_druni_s4      -1 -1  1     # 표5: 꼭짓점(-1,-1,+1) @1.0
wait
echo "[animW] 완료 $(date +'%H:%M')"
ls -la $O/*.gif $O/*.png 2>/dev/null | awk '{printf "  %-44s %9sB\n",$9,$5}'
