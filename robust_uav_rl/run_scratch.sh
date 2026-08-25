#!/bin/bash
# 백지 재학습 — Phase 2에 얹었던 보조 장치를 전부 제거하고 처음부터 학습.
#
# ■ 제거하는 것 (전부 twin-min 시절에 필요했던 장치)
#     warmstart      : Phase 1 가중치 물려받기 → 없음(무작위 초기화)
#     warmup_steps   : 0 (버퍼가 batch 미만이면 train()이 알아서 건너뜀)
#     actor_delay    : 0 (기본 20000 → 크리틱 선행 학습 없음)
#   Q는 이미 단일(twin_reduce none)이므로 이 장치들의 존재 이유가 사라졌다.
#
# ■ 논문 대비 유지하는 모델링 변경 3가지
#     ζ = 10000      : 총비용 5,000~23,000 규모에서 1000은 추락이 더 싸다(자살 유인)
#     외란 = 위치 기만 μ : 힘이 아니라 관측 공격
#     행동 = μ̇        : rate 제약이 있는 양은 rate 자체를 행동으로
#
# ■ 이 실험이 답하는 것
#   RDDPG의 초당 6~10회 자전이 (a) warmstart로 Phase 1에서 물려받은 것인지
#   (b) Phase 2가 스스로 만드는 것인지. yaw 페널티는 일부러 그대로 둔다 —
#   지금 고치면 두 원인이 섞여 구분이 안 된다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3
log(){ echo "[scratch] $1 $(date +'%m-%d %H:%M')"; }

BASE="--adv_action_mode velocity --zeta 10000 --twin_reduce none --critic_loss mse \
--episode_len 20 --max_steps 2000000 --max_episodes 300000 --save_freq 100000 \
--warmup_steps 0 --actor_delay 0"

log "백지 재학습 시작 (7런: RDDPG η=2 ×3, TD3 ×3, RDDPG η=10 ×1)"
for S in 1 2 3; do
  nohup python -u train_phase2.py --critic true $BASE --eta 2 --lr_adv 1e-4 \
    --seed $S --run_name sc_rddpg_s$S > logs_sc_rddpg_s$S.out 2>&1 &
  nohup python -u train_phase2_td3.py --spoof none --zeta 10000 --twin_reduce none \
    --episode_len 20 --max_steps 2000000 --max_episodes 300000 --save_freq 100000 \
    --warmup_steps 0 --actor_delay 0 --seed $S --run_name sc_td3_s$S \
    > logs_sc_td3_s$S.out 2>&1 &
done
# 논문값 η=10 탐침 1런 — "완전 최초 방식"에서 η만 논문값으로.
nohup python -u train_phase2.py --critic true $BASE --eta 10 --lr_adv 1e-4 \
  --seed 1 --run_name sc_rddpg_eta10 > logs_sc_rddpg_eta10.out 2>&1 &
wait
log "전체 완료"
