#!/usr/bin/env bash
# RARL (Pinto et al. 2017) — 적대적 학습은 하되 H∞ 항(η)이 없는 알고리즘.
#
# ■ 우리 코드에서 RARL = --eta 0
#     비용 c = c_user − η²‖μ‖²  에서 η=0 이면 순수 영합 게임이 된다.
#     RDDPG 는 여기에 η²‖μ‖² 를 더해 적대자의 왜곡 크기를 벌한다.
#
# ■ ★long5_box_rddpg 와 --eta 만 다르다★
#     lr_adv 도 1e-4 로 동일하게 둔다. 과거 run_eta0.sh 는 안정화를 위해
#     2.5e-5(two-timescale)를 썼지만, 그러면 두 인자가 동시에 달라져
#     "H∞ 의 기여" 를 분리할 수 없다.
#     과거 실측(1.5m 과제): η=0 은 **발산하지 않았다**(critic 32~884).
#     성능 기준으로 배제됐을 뿐이므로 학습이 낭비되지 않는다.
#
# ■ 4단 ablation 이 완성된다
#     TD3            적대자 ✘  H∞ ✘  DR ✘
#     RARL           적대자 ✔  H∞ ✘  DR ✘
#     RDDPG          적대자 ✔  H∞ ✔  DR ✘
#     RDDPG+균등DR   적대자 ✔  H∞ ✔  DR ✔
#
# ■ TD3 seed 2~5 학습이 끝난 뒤 시작한다 (24코어를 초과 구독하지 않기 위해).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUTF8=1
log(){ echo "[rarl] $1 $(date +'%m-%d %H:%M')"; }

log "TD3 seed 2~5 완료 대기 중…"
while ! grep -q "\[td3seeds\] 완료" td3seeds_master.out 2>/dev/null; do sleep 120; done
log "TD3 완료 확인 — RARL 시작"

if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/$USERNAME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$C" ]; then . "$C" && conda activate uav && break; fi
  done
fi
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[rarl] ✘ torch 를 import 할 수 없다."; exit 1
fi
log "python = $(python -c 'import sys;print(sys.executable)')"

TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
BOX="--mu_max_xy 1.0 --mu_max_z 0.3"
RC="--critic true --adv_action_mode velocity --eta 0 --gamma 0.99 --zeta 28000 \
--twin_reduce none --critic_loss mse --lr_adv 1e-4 --episode_len 20 \
--max_steps 2000000 --max_episodes 300000 --save_freq 100000 \
--warmup_steps 25000 --actor_delay 0 $TASK $BOX"

log "5 런 동시 (seed 1~5) — 2M 스텝, 약 9~11시간"
for S in 1 2 3 4 5; do
  nohup python -u train_phase2.py $RC --seed $S --run_name long5_rarl_s$S \
    > logs_long5_rarl_s$S.out 2>&1 &
done
wait
log "완료"
