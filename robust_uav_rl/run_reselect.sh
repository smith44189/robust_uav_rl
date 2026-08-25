#!/bin/bash
# 선택 기준 수정 후 21런 재선택 → 매트릭스.
# ★변경점: 스윕 조건에 corner(무작위 모서리, 최대 속도, 방향 유지) 추가.
#   기존 3조건(clean/random/drift 0.1m/s)은 μ̇가 작거나 방향이 무작위라
#   거부 능력이 순위에 반영되지 않았다 (실측 3/8 vs 실제 7/8).
# ★stride 2: 후보 41 → 21개. 순환 주기가 200~400k라 100k 간격이면 위상을 놓치지 않고,
#   21런 × 4조건이면 전수는 3.6시간이라 절반으로 줄인다.
# ★★기존 결과와 비교하려면 모든 정책을 같은 기준으로 다시 뽑아야 한다 —
#   그래서 RDDPG+DR뿐 아니라 21런 전부를 재선택한다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=6
log(){ echo "[resel] $1 $(date +'%m-%d %H:%M')"; }
R=""
for i in 1 2 3 4 5 6 7 8; do R="$R logs/dr_rddpg_s$i"; done
for i in 1 2 3;             do R="$R logs/dr_td3_s$i"; done
for i in 1 2 3 4 5;         do R="$R logs/f_rddpg_s$i logs/f_td3_s$i"; done
log "21런 재선택 시작 (후보 21개씩 × 4조건 × 25ep)"
python -u eval/select_checkpoint.py --run $R --zeta 1000 --episode_len 20 \
  --episodes 25 --stride 2 --seed 7 --link --min_alt_ratio 0.5 > sel_v2.out 2>&1
sed -n '/모델별 최선/,$p' sel_v2.out
log "재선택 완료"
P=""
for i in 1 2 3 4 5 6 7 8; do P="$P --policy RDDPG+DR_s$i=logs/dr_rddpg_s$i/checkpoints/selected.pt"; done
for i in 1 2 3;             do P="$P --policy TD3+DR_s$i=logs/dr_td3_s$i/checkpoints/selected.pt"; done
for i in 1 2 3 4 5;         do P="$P --policy RDDPG_s$i=logs/f_rddpg_s$i/checkpoints/selected.pt"; done
for i in 1 2 3 4 5;         do P="$P --policy TD3_s$i=logs/f_td3_s$i/checkpoints/selected.pt"; done
python -u eval/evaluation_matrix.py --zeta 1000 --episode_len 20 \
  --episodes 500 --corner_episodes 30 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 $P --out eval_results/v2.csv > eval_v2.out 2>&1
log "매트릭스 완료 — 전체 종료"
