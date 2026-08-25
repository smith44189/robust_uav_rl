#!/bin/bash
# 21정책 × 5공격 통합 매트릭스 — 2×2 설계(적대적 학습 유무 × DR 유무).
#   RDDPG+DR  s1~s8   (적대자 O, 모서리 DR O)
#   TD3+DR    s1~s3   (적대자 X, 모서리 DR O)
#   RDDPG     s1~s5   (적대자 O, DR X)
#   TD3       s1~s5   (적대자 X, DR X)
# 전부 ζ=1000, 백지, warmup 25k, actor_delay 0, μ̇, 20초, 200만 스텝.
#
# ★체크포인트는 selected.pt (확립된 프로토콜)를 쓴다. 단 거부율 궤적 측정에서
#   현행 선택 기준이 이 방어 기제에 눈이 멀어 있음이 드러났으므로(진동 진폭 1.0,
#   TD3평균 대비 96.4%의 체크포인트가 우세), 이 표는 RDDPG+DR을 과소평가한다.
#   궤적 기반 전 구간 평균은 별도로 보고한다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=6
log(){ echo "[all21] $1 $(date +'%m-%d %H:%M')"; }
P=""
for i in 1 2 3 4 5 6 7 8; do P="$P --policy RDDPG+DR_s$i=logs/dr_rddpg_s$i/checkpoints/selected.pt"; done
for i in 1 2 3;             do P="$P --policy TD3+DR_s$i=logs/dr_td3_s$i/checkpoints/selected.pt"; done
for i in 1 2 3 4 5;         do P="$P --policy RDDPG_s$i=logs/f_rddpg_s$i/checkpoints/selected.pt"; done
for i in 1 2 3 4 5;         do P="$P --policy TD3_s$i=logs/f_td3_s$i/checkpoints/selected.pt"; done
log "21정책 × 5공격 × 500ep 시작"
python -u eval/evaluation_matrix.py --zeta 1000 --episode_len 20 \
  --episodes 500 --corner_episodes 30 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 $P \
  --out eval_results/all21.csv > eval_all21.out 2>&1
log "완료"
