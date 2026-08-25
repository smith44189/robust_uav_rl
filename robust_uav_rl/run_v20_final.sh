#!/bin/bash
# 최종 매트릭스 — 공격 6종: clean / random / drift_covert / drift / worst_corner / BR
# worst_corner: 8개 박스 모서리 각 100에피소드 → 최악을 보고 (기준 추종비용(생존)).
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=6
python -u eval/evaluation_matrix.py --zeta 10000 --episode_len 20 \
  --episodes 500 --corner_episodes 100 --worst_corner --drift_rate 1.0 --seed 0 \
  --policy RDDPG_true=logs/v20_true/checkpoints/selected.pt \
  --policy RDDPG_both=logs/v20_both2/checkpoints/selected.pt \
  --policy plainTD3=logs/v20_td3/checkpoints/selected.pt \
  --br RDDPG_true=logs/br20_v20_true/checkpoints/br_selected.pt \
  --br plainTD3=logs/br20_v20_td3/checkpoints/br_selected.pt \
  --out eval_results/v20_final.csv > eval_v20final.out 2>&1
echo "[final] 완료 $(date +'%m-%d %H:%M')"
