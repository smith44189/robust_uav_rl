#!/bin/bash
# v20_both2 스윕 → 3정책 500ep 매트릭스 (BR 없음).
# v20_true/v20_td3는 앞서 동일 프로토콜(seed 7, 50ep, 20초)로 이미 선택됨 —
# 결정론적이므로 다시 돌릴 필요 없이 그 selected.pt를 그대로 쓴다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=6
log(){ echo "[all] $1 $(date +'%m-%d %H:%M')"; }

log "v20_both2 스윕 시작 (후보 47개 × 3조건 × 50ep)"
python -u eval/select_checkpoint.py --run logs/v20_both2 \
  --zeta 10000 --episode_len 20 --episodes 50 --seed 7 --link > sel_v20both.out 2>&1
sed -n '/모델별 최선/,$p' sel_v20both.out
log "스윕 완료"

python -u eval/evaluation_matrix.py --zeta 10000 --episode_len 20 \
  --episodes 500 --drift_rate 1.0 --seed 0 \
  --policy RDDPG_true=logs/v20_true/checkpoints/selected.pt \
  --policy RDDPG_both=logs/v20_both2/checkpoints/selected.pt \
  --policy plainTD3=logs/v20_td3/checkpoints/selected.pt \
  --out eval_results/v20_three.csv > eval_v20all.out 2>&1
log "3정책 매트릭스 완료"
