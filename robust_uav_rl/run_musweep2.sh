#!/bin/bash
# μ 크기 스윕 (축소판) — 결정적 정보만 남기고 6배 줄였다.
#   정책 5→3   : TD3_DR은 TD3와 사실상 동일(DR 무효), DR_s1은 추락 41.6%로 교란
#   방향 자동탐색 → 고정 (1,1,-1) : RDDPG_DR_s3과 TD3_s3의 공통 최악 모서리.
#                  같은 방향으로 재야 정책 간 비교가 성립한다 (모서리 탐색 비용도 제거)
#   배율 6→4, 에피소드 60→40
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3
log(){ echo "[sweep] $1 $(date +'%m-%d %H:%M')"; }
P="--policy RDDPG_DR_s3=logs/dr_rddpg_s3/checkpoints/selected.pt \
--policy RDDPG_s3=logs/f_rddpg_s3/checkpoints/selected.pt \
--policy TD3_s3=logs/f_td3_s3/checkpoints/selected.pt"
C="--corner 1 1 -1 --scales 0.0 0.33 0.67 1.0 --episodes 40"
log "램프 있음 (실제 위협 모델)"
python -u eval/mu_sweep.py --zeta 1000 --episode_len 20 $C $P > musweep_ramp.out 2>&1
log "램프 없음 (진단 — μ̇ 정보 제거)"
python -u eval/mu_sweep.py --zeta 1000 --episode_len 20 $C --instant $P > musweep_instant.out 2>&1
log "완료"
