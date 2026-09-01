#!/bin/bash
# 5차 결과 재현 확인 — box_rddpg 설정으로 seed 2~5. 2026-09-01.
#
# ■ 왜 필요한가
#   5차 파일럿(run_long5_pilot.sh)에서 목표 5 m 과제를 처음으로 학습시켰다:
#       long5_box_rddpg  고도비 1.27  위치오차 0.98 m  추락 0%
#       long5_td3        고도비 0.53  위치오차 1.31 m  추락 0%
#   그런데 **seed 1개씩**이다. 특히 "적대적 학습이 무공격 성능도 더 좋다"는
#   결과는 논문의 주요 주장이 될 만한 것이라, 우연이면 그 위에 쌓는 모든 것이
#   무너진다. seed 2~5 를 추가해 5 seed 로 확정한다.
#
# ■ 설정 — run_long5_pilot.sh 의 box_rddpg 와 seed 만 다르다
#   목표 ±6 m, z 1~3 m, 실패반경 14 m, ζ=28,000, γ=0.99, 2M 스텝
#   상자 [±1,±1,±0.3], rate 1.0 (기본값)
#
#   ※ rate 계열(상자 제거)은 재현하지 않는다 — 5차에서 결정론은 붕괴(고도비
#     1.08 → 0.20), 확률적은 NaN 발산으로 이미 기각됐다(Phase5 §5).
#
# ■ 자원
#   4런 동시, OMP 4스레드 → 16/24 코어. 2M 스텝 약 9시간.

cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUTF8=1

log(){ echo "[seeds] $1 $(date +'%m-%d %H:%M')"; }

# ── conda 환경 보장 ────────────────────────────────────────────────────
if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/$USERNAME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$C" ]; then . "$C" && conda activate uav && break; fi
  done
fi
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[seeds] ✘ torch 를 import 할 수 없다. conda activate uav 후 다시 실행할 것."
  exit 1
fi
log "python = $(python -c 'import sys;print(sys.executable)')"

TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
BOX="--mu_max_xy 1.0 --mu_max_z 0.3"
RC="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 --zeta 28000 \
--twin_reduce none --critic_loss mse --lr_adv 1e-4 --episode_len 20 \
--max_steps 2000000 --max_episodes 300000 --save_freq 100000 \
--warmup_steps 25000 --actor_delay 0 $TASK $BOX"

log "재현 확인 4런 (seed 2~5) 동시 — 2M 스텝, 약 9시간 예상"
for S in 2 3 4 5; do
  nohup python -u train_phase2.py $RC --seed $S --run_name long5_box_rddpg_s$S \
    > logs_long5_box_rddpg_s$S.out 2>&1 &
done
wait
log "완료 — 5 seed(기존 seed1 포함) 로 고도비·위치오차·추락률을 확정할 것"

# ※ 판정: 무공격 고도비 >= 0.50 이고 추락률 <= 30% 인 seed 가 몇 개인가.
#   그리고 TD3(고도비 0.53, 위치오차 1.31)와의 우열이 seed 전반에서 유지되는가.
