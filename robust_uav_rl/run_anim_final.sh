#!/usr/bin/env bash
# 최악 스크립트 공격 애니메이션 — 축척·범례 확정판
#
# ■ 축척 통일 (2026-09-04)
#   필요 반경 실측: TD3 3.02 / RARL 2.26 / RDDPG 1.29 / DR 1.51 m  → 2.3배 차이.
#   파일을 따로 만들면 각자 자기 반경으로 축을 잡아 **RDDPG 의 1 m 가 TD3 의
#   1 m 보다 2.3배 길어 보인다.** --rad 로 전 파일 공통 고정한다.
#     개별 GIF : 3.30 m  (최대 필요 3.02 × 1.09)
#     ALL4     : 3.05 m  (공통 모서리에서 최대 2.82 × 1.08)
cd "$(cd "$(dirname "$0")" && pwd)"
export PYTHONUTF8=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=/c/Users/user/anaconda3/envs/uav/python.exe
L=logs; O=eval_results/anim_final; mkdir -p $O
T="--zeta 28000 --episode_len 20 --mu_max_xy 1.0 --mu_max_z 0.3 \
--target_xy_range 6 --target_z_range 1 3 --fail_radius 14 \
--pick_episodes 1 --seed 4000 --stride 2 --fps 15"

# ── (A) 네 정책 한 그림 · 공통 모서리 (-1,-1,+1) · 반경 3.05 ──
$PY -u eval/plot_traj3d.py $T --attacks clean corner \
  --corner -1 -1 1 --gif_attack corner --rad 3.05 \
  --policy "TD3=$L/long5_td3/checkpoints/selected.pt" \
  --policy "RARL=$L/long5_rarl_s4/checkpoints/selected.pt" \
  --policy "RDDPG=$L/long5_box_rddpg/checkpoints/selected.pt" \
  --policy "RDDPG+DR=$L/long5_druni_s4/checkpoints/selected.pt" \
  --out_png "$O/ALL4.png" --out_gif "$O/ALL4.gif" > "$O/ALL4.log" 2>&1 &

# ── (B) 정책별 개별 · 각자의 표5 1위 모서리 · 반경 3.30 공통 ──
one(){ $PY -u eval/plot_traj3d.py $T --attacks clean corner \
    --corner $3 $4 $5 --gif_attack corner --rad 3.30 \
    --policy "$1=$L/$2/checkpoints/selected.pt" \
    --out_png "$O/$1.png" --out_gif "$O/$1.gif" > "$O/$1.log" 2>&1 & }
one TD3       long5_td3         1  1  1
one RARL      long5_rarl_s4    -1 -1 -1
one RDDPG     long5_box_rddpg  -1 -1  1
one RDDPG_DR  long5_druni_s4   -1 -1  1
wait
echo "[animF] 완료 $(date +'%H:%M')"
grep -h "사용 반경" $O/*.log | sed 's/^/  /'
ls -la $O/*.gif $O/*.png 2>/dev/null | awk '{printf "  %-46s %9sB\n",$9,$5}'
