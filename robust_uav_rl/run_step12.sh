#!/bin/bash
# Phase 4 착수 전 검증 1·2단계 — 재학습 없음.
#
# 1단계: 할인 목적함수 J(η)로 적대자 최적 μ를 다시 판정한다.
#   기존 r2_1.0.out과 동일 설정(4정책 × 5배율 × 40ep, 램프 1.0)이므로 직접 비교 가능.
#   ★고친 것: 정상상태(뒤쪽 50%)는 J의 4.6%만 본다 → J=Σγᵗc_user − η²Σγᵗ‖μ‖² 를 직접 누적.
#   ★부수: J가 두 η-무관 성분의 조합이라 η 스윕이 사후 계산으로 공짜.
#
# 2단계: 학습 초기 체크포인트에서 bias 응답이 선형인지 본다.
#   가설(외부 지적): "방어가 η를 의미 있게 만들었다"면 초기에는 bias가 선형이고
#   (=naive) η는 스위치였을 것. sub-linear가 되는 시점 = H∞가 작동하기 시작한 시점.
#   s3(성공)·s2(오학습) 두 런을 4개 시점에서 본다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3
log(){ echo "[step12] $1 $(date +'%m-%d %H:%M')"; }

C="--corner 1 1 -1 --scales 0.0 0.25 0.5 0.75 1.0 --episodes 40 \
--zeta 1000 --episode_len 20 --ramp_rate 1.0 --eta 2.0 \
--eta_sweep 0.5 1.0 1.5 2.0 3.0 4.0"

log "1단계 — J(η) 기준 적대자 최적 (r2_1.0.out과 같은 4정책)"
python -u eval/mu_sweep.py $C \
  --policy RDDPG_DR_s3=logs/dr_rddpg_s3/checkpoints/selected.pt \
  --policy RDDPG_DR_s1=logs/dr_rddpg_s1/checkpoints/selected.pt \
  --policy RDDPG_DR_s2=logs/dr_rddpg_s2/checkpoints/selected.pt \
  --policy TD3_s3=logs/f_td3_s3/checkpoints/selected.pt \
  > step1_J.out 2>&1
log "1단계 완료"

log "2단계 — 학습 시점별 bias 선형성 (s3 성공 / s2 오학습)"
python -u eval/mu_sweep.py $C \
  --policy s3_200k=logs/dr_rddpg_s3/checkpoints/rddpg_asym_s200k.pt \
  --policy s3_500k=logs/dr_rddpg_s3/checkpoints/rddpg_asym_s500k.pt \
  --policy s3_1000k=logs/dr_rddpg_s3/checkpoints/rddpg_asym_s1000k.pt \
  --policy s3_final=logs/dr_rddpg_s3/checkpoints/selected.pt \
  --policy s2_200k=logs/dr_rddpg_s2/checkpoints/rddpg_asym_s200k.pt \
  --policy s2_1000k=logs/dr_rddpg_s2/checkpoints/rddpg_asym_s1000k.pt \
  --policy s2_final=logs/dr_rddpg_s2/checkpoints/selected.pt \
  > step2_timeline.out 2>&1
log "2단계 완료 — 전체 종료"
