#!/usr/bin/env bash
# 5 m 과제 · 적대자 + **구면 균등 DR** · 5 seed
#
# ■ 왜 균등인가 (2026-09-01)
#   모서리 DR 로 학습한 정책은 모서리로 평가하면 TD3 대비 4.11배 우세인데
#   구면 균등으로 평가하면 1.26배로 준다 — 학습 분포 = 평가 분포였다(순환).
#   균등 DR 은 모서리를 **버리는** 게 아니라 **포함하는** 더 넓은 분포다:
#     · 도착지는 동일(축별 clip 이 어느 방향이든 꼭짓점으로 보낸다)
#     · 도달 시각만 다르다 — 모서리 1.47초 고정 vs 균등 2.0~4.0초, 11% 미도달
#     · 평균 ‖μ̇‖ 0.072 → 0.079~0.089 (공격이 약해지지 않는다. 실측)
#   그리고 "왜 하필 그 8개인가" 라는 질문 자체가 사라진다.
#
# ■ 비교 대상 — 인자를 long5_box_rddpg(_s2..s5) 와 완전히 동일하게 두고
#   `--dr_corner_prob 0.3 --dr_uniform` 두 개만 더한다.
#   dr_corner_prob 0.3 은 1.5 m 과제에서 이겼던 dr_rddpg 레시피 그대로다.
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUTF8=1
log(){ echo "[druni] $1 $(date +'%m-%d %H:%M')"; }

# conda 가드 — Windows 의 `python` 은 torch 없는 base 를 가리킨다.
if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/$USERNAME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$C" ]; then . "$C" && conda activate uav && break; fi
  done
fi
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[druni] ✘ torch 를 import 할 수 없다. conda activate uav 후 다시 실행할 것."
  exit 1
fi
log "python = $(python -c 'import sys;print(sys.executable)')"

TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
BOX="--mu_max_xy 1.0 --mu_max_z 0.3"
DR="--dr_corner_prob 0.3 --dr_uniform"
RC="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 --zeta 28000 \
--twin_reduce none --critic_loss mse --lr_adv 1e-4 --episode_len 20 \
--max_steps 2000000 --max_episodes 300000 --save_freq 100000 \
--warmup_steps 25000 --actor_delay 0 $TASK $BOX $DR"

log "5 런 동시 (seed 1~5) — 2M 스텝, 약 9~11시간 예상"
for S in 1 2 3 4 5; do
  nohup python -u train_phase2.py $RC --seed $S --run_name long5_druni_s$S \
    > logs_long5_druni_s$S.out 2>&1 &
done
wait
log "학습 완료 — 다음: select_checkpoint(--min_alt_ratio 0.5) → attack_grid"
