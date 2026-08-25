#!/bin/bash
# 20초 학습 완주분(v20_true, v20_td3) 평가 — BR 제외 (2026-08-13 방침).
#
# ★스윕 에피소드를 20 → 50으로 올렸다. 8초 평가에서 20에피소드 스윕이
#   "추락 0.0%"로 고른 체크포인트가 500에피소드에서 4.4~8.0%였다 —
#   추락률이 ~5%일 때 60에피소드 무추락은 우연히도 4.6% 확률로 일어나고,
#   거기에 후보 여럿 중 최소를 고르는 선택이 겹쳐 낙관 편향이 커진다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3
log(){ echo "[v20] $1 $(date +'%m-%d %H:%M')"; }

log "스윕 시작 (후보 22개 × 3조건 × 50ep, 20초 에피소드)"
python -u eval/select_checkpoint.py --run logs/v20_true logs/v20_td3 \
  --zeta 10000 --episode_len 20 --episodes 50 --seed 7 --link > sel_v20.out 2>&1
sed -n '/모델별 최선/,$p' sel_v20.out
log "스윕 완료"

# 공격 4종: clean / random / drift_covert(0.1) / drift(1.0). BR 없음.
python -u eval/evaluation_matrix.py --zeta 10000 --episode_len 20 \
  --episodes 500 --drift_rate 1.0 --seed 0 \
  --policy RDDPG_20s=logs/v20_true/checkpoints/selected.pt \
  --policy plainTD3_20s=logs/v20_td3/checkpoints/selected.pt \
  --out eval_results/v20_no_br.csv > eval_v20.out 2>&1
log "500ep 매트릭스 완료"
