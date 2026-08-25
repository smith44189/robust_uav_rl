#!/bin/bash
# 앞선 평가 파이프라인이 끝나면 20초 조건을 재실행한다.
#
# 이전 20초 시도가 실패한 원인 (2026-08-12 진단):
#   ζ 자살 함정이 아니라 그래디언트 스텝 고갈이었다. 붕괴하면 에피소드가 7~8스텝이
#   되는데 예산이 "에피소드 수"로 묶여 있어, 회복 필요선 205K의 40%인 72~86K만
#   밟고 종료됐다. → --max_steps 로 예산을 스텝 기준으로 바꾼다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
log(){ echo "[20s] $1 $(date +'%m-%d %H:%M')"; }

while pgrep -f "run_v8_eval.sh" > /dev/null; do sleep 120; done
log "앞 평가 완료 — 20초 재실행 시작"

COMMON="--adv_action_mode velocity --eta 2 --zeta 10000 --twin_reduce none \
--critic_loss mse --lr_adv 1e-4 --seed 1 --episode_len 20 \
--max_steps 1000000 --max_episodes 20000"

nohup python -u train_phase2.py --critic true $COMMON --run_name v20_true \
  --warmstart logs/phase1_rddpg_v3/checkpoints/rddpg_final.pt > logs_v20_true.out 2>&1 &
nohup python -u train_phase2.py --critic both $COMMON --run_name v20_both \
  --warmstart logs/phase1_rddpg_v3/checkpoints/rddpg_final.pt > logs_v20_both.out 2>&1 &
# 같은 조건의 baseline — 20초에서도 비교가 가능해야 한다.
nohup python -u train_phase2_td3.py --spoof none --zeta 10000 --twin_reduce none \
  --seed 1 --episode_len 20 --max_steps 1000000 --max_episodes 20000 \
  --run_name v20_td3 \
  --warmstart logs/phase1_td3/checkpoints/td3_ep3000.pt > logs_v20_td3.out 2>&1 &
wait
log "20초 학습 3개 완료"
