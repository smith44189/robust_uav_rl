#!/bin/bash
# seed 확장 — 지금까지 모든 결론이 seed 1개(=n=1)에 서 있다.
# RDDPG_true(critic=true)와 plainTD3만 확장한다. RDDPG_both는 3정책 매트릭스에서
# 전 조건 최악으로 확정되어 seed를 더 써도 순위가 바뀔 여지가 없다.
#
# ★ seed는 numpy/torch/환경 셋 다 고정한다. 같은 seed 번호를 두 방법에 똑같이
#   주므로, 같은 replicate 안에서는 두 정책이 같은 과제 스트림을 받는다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3
log(){ echo "[seed] $1 $(date +'%m-%d %H:%M')"; }

COMMON="--adv_action_mode velocity --eta 2 --zeta 10000 --twin_reduce none \
--critic_loss mse --lr_adv 1e-4 --episode_len 20 \
--max_steps 1000000 --max_episodes 300000 --save_freq 50000"

log "seed 2,3 학습 시작 (4런 병렬, 각 100만 스텝)"
for S in 2 3; do
  nohup python -u train_phase2.py --critic true $COMMON --seed $S \
    --run_name v20_true_s$S \
    --warmstart logs/phase1_rddpg_v3/checkpoints/rddpg_final.pt \
    > logs_v20_true_s$S.out 2>&1 &
  nohup python -u train_phase2_td3.py --spoof none --zeta 10000 --twin_reduce none \
    --seed $S --episode_len 20 --max_steps 1000000 --max_episodes 300000 \
    --save_freq 50000 --run_name v20_td3_s$S \
    --warmstart logs/phase1_td3/checkpoints/td3_ep3000.pt \
    > logs_v20_td3_s$S.out 2>&1 &
done
wait
log "학습 완료"
