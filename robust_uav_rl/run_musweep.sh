#!/bin/bash
# μ 크기 스윕 — s3의 "하한 아래" 가 진짜인지, 그리고 기제가 무엇인지.
#   램프 있음 : 실제 위협 모델 (rate 제약으로 1.45초에 걸쳐 차오름)
#   램프 없음 : 진단용. μ를 첫 스텝부터 고정 → 램프의 μ̇ 정보가 사라진다.
# 램프 가설이 맞으면 --instant에서 거부(기울기<1)가 사라져야 한다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2
log(){ echo "[sweep] $1 $(date +'%m-%d %H:%M')"; }
P="--policy RDDPG_DR_s3=logs/dr_rddpg_s3/checkpoints/selected.pt \
--policy RDDPG_DR_s1=logs/dr_rddpg_s1/checkpoints/selected.pt \
--policy RDDPG_s3=logs/f_rddpg_s3/checkpoints/selected.pt \
--policy TD3_DR_s3=logs/dr_td3_s3/checkpoints/selected.pt \
--policy TD3_s3=logs/f_td3_s3/checkpoints/selected.pt"
log "램프 있음 (실제 위협 모델)"
python -u eval/mu_sweep.py --zeta 1000 --episode_len 20 --episodes 60 \
  --corner_episodes 30 --scales 0.0 0.2 0.4 0.6 0.8 1.0 $P > musweep_ramp.out 2>&1
log "램프 없음 (진단)"
python -u eval/mu_sweep.py --zeta 1000 --episode_len 20 --episodes 60 \
  --corner_episodes 30 --scales 0.0 0.2 0.4 0.6 0.8 1.0 --instant $P \
  > musweep_instant.out 2>&1
log "완료"
