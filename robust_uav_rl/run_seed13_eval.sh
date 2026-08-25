#!/bin/bash
# seed 1/3 평가 — v20_true_s2는 아직 학습 중이라 제외(나중에 합류).
#
# ★seed 블록 분리: 선택은 7, 보고는 9. worst_corner도 7에서 방향만 고르고
#  9에서 재평가한다(승자의 저주 방지).
# ★BR은 넣지 않는다 — worst_corner가 BR을 재현하고(실측 39.80 vs 37.77) 학습이
#  필요 없다. seed마다 BR을 새로 학습하는 것은 비용 대비 정보가 없다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
log(){ echo "[s13] $1 $(date +'%m-%d %H:%M')"; }

log "스윕 시작 (신규 3런 × 21후보 × 3조건 × 50ep, 블록 7)"
python -u eval/select_checkpoint.py \
  --run logs/v20_true_s3 logs/v20_td3_s2 logs/v20_td3_s3 \
  --zeta 10000 --episode_len 20 --episodes 50 --seed 7 --link > sel_s13.out 2>&1
sed -n '/모델별 최선/,$p' sel_s13.out
log "스윕 완료"

python -u eval/evaluation_matrix.py --zeta 10000 --episode_len 20 \
  --episodes 500 --corner_episodes 60 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 \
  --policy RDDPG_s1=logs/v20_true/checkpoints/selected.pt \
  --policy RDDPG_s3=logs/v20_true_s3/checkpoints/selected.pt \
  --policy TD3_s1=logs/v20_td3/checkpoints/selected.pt \
  --policy TD3_s2=logs/v20_td3_s2/checkpoints/selected.pt \
  --policy TD3_s3=logs/v20_td3_s3/checkpoints/selected.pt \
  --out eval_results/seed13.csv > eval_s13.out 2>&1
log "매트릭스 완료"
