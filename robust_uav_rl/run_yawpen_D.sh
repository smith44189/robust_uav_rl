#!/usr/bin/env bash
# 실험 D — 요 각속도 벌점(ε_ω=0.051) 하에서 팔 순위가 뒤집히는지 소규모 확인
#
# ■ 배경
#   Phase3.5 §8 이 "RDDPG는 초당 6~10회 자전한다"를 식별하고, 비용의 자세 항
#   ε‖rpy‖² 이 yaw wrap 때문에 자전을 못 본다는 것을 규명한 뒤,
#   "yaw 각속도 페널티를 넣으면 성능이 어떻게 되는가"를 미해결로 남겼다(§861-5).
#   2026-09-07 재측정: long5_* 정책 14개 전부 1,900~5,300 °/s 자전.
#   사후 페널티로는 판정 불가 — 추가되는 공통항(0.05×130만≈65,000)이 두 팔의
#   차이(8,461)의 8배라 순위를 무작위화한다.  학습을 다시 걸어야 한다.
#
# ■ ε_ω = 0.051  근거
#   Crazyflie 최대 요 회전율 ≈800°/s=14 rad/s 를 위치오차 1 m(α=10) 와 같게 둠.
#
# ■ 판정
#   순위 유지 → Phase 6 결론이 자전과 무관.  한계만 명시하고 진행
#   순위 역전 → Phase 6 헤드라인 재수립 필요.  전체 재학습(2~3일) 근거 확보
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUTF8=1
log(){ echo "[yawD] $1 $(date +'%m-%d %H:%M')"; }
if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    [ -f "$C" ] && . "$C" && conda activate uav && break; done
fi
python -c "import torch" || { echo "[yawD] torch 없음"; exit 1; }
log "python = $(python -c 'import sys;print(sys.executable)')"

TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
COMMON="--zeta 28000 --episode_len 20 --max_steps 2000000 --max_episodes 300000 \
--save_freq 100000 --warmup_steps 25000 --twin_reduce none --actor_delay 0 \
--eps_yaw_rate 0.051 $TASK"
DRU="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 \
--critic_loss mse --lr_adv 1e-4 --mu_max_xy 1.0 --mu_max_z 0.3 \
--dr_corner_prob 0.3 --dr_uniform"

log "4런 동시 (uniformDR s1,s2 + TD3 s1,s2), 2M 스텝, 9~10시간 예상"
for S in 1 2; do
  nohup python -u train_phase2.py $COMMON $DRU --seed $S --run_name yaw_druni_s$S \
    > logs_yaw_druni_s$S.out 2>&1 &
  nohup python -u train_phase2_td3.py $COMMON --spoof none --seed $S --run_name yaw_td3_s$S \
    > logs_yaw_td3_s$S.out 2>&1 &
done
wait
log "학습 완료"
