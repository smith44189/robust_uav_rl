#!/bin/bash
# 1단계: RDDPG+DR 8 seed 전부 + 나머지 3그룹은 seed 3만 (11정책).
# ★비교군을 s3으로 고정한 이유: 기존 측정이 전부 s3 기반이라 교차 확인이 된다
#   (f_td3_s3 = 거부율 궤적·μ스윕의 대조군, dr_td3_s3 = §15의 DR 대조군,
#    f_rddpg_s3 = §15·μ스윕의 DR-없음 대조군).
# 2단계(나머지 seed 10개)는 이 결과를 보고 결정한다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=6
log(){ echo "[m11] $1 $(date +'%m-%d %H:%M')"; }
P=""
for i in 1 2 3 4 5 6 7 8; do P="$P --policy RDDPG+DR_s$i=logs/dr_rddpg_s$i/checkpoints/selected.pt"; done
P="$P --policy TD3+DR_s3=logs/dr_td3_s3/checkpoints/selected.pt"
P="$P --policy RDDPG_s3=logs/f_rddpg_s3/checkpoints/selected.pt"
P="$P --policy TD3_s3=logs/f_td3_s3/checkpoints/selected.pt"
log "11정책 × 5공격 × 500ep 시작"
python -u eval/evaluation_matrix.py --zeta 1000 --episode_len 20 \
  --episodes 500 --corner_episodes 30 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 $P \
  --out eval_results/m11.csv > eval_m11.out 2>&1
log "완료"
