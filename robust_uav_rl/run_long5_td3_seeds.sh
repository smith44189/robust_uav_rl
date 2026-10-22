#!/usr/bin/env bash
# TD3 기준선 seed 2~5 — 세 팔의 seed 를 일치시키기 위해.
# ★long5_td3(seed 1) 과 완전히 동일한 인자. seed 만 다르다.
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 PYTHONUTF8=1
log(){ echo "[td3seeds] $1 $(date +'%m-%d %H:%M')"; }
if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/$USERNAME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$C" ]; then . "$C" && conda activate uav && break; fi
  done
fi
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[td3seeds] ✘ torch 를 import 할 수 없다."; exit 1
fi
log "python = $(python -c 'import sys;print(sys.executable)')"
TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
log "TD3 4런 (seed 2~5) — 2M 스텝, 약 9시간"
for S in 2 3 4 5; do
  nohup python -u train_phase2_td3.py \
    --spoof none --zeta 28000 --episode_len 20 \
    --max_steps 2000000 --max_episodes 300000 --save_freq 100000 \
    --warmup_steps 25000 --twin_reduce none --actor_delay 0 \
    $TASK --seed $S --run_name long5_td3_s$S > logs_long5_td3_s$S.out 2>&1 &
done
wait
log "완료"
