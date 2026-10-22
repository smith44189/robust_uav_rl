#!/usr/bin/env bash
# η_d 파일럿 — μ̇ 벌점이 적대자에게 '내부 최적 속도' 를 학습시키는가
#
# ■ 기준선 (실측 2026-09-01, eval/mu_rate.py)
#     정책              v_ramp   접촉시각   평균‖μ‖/B
#     long5_box_rddpg    1.000    1.02초      0.86
#     _s3                1.000    1.07초      0.91
#     _s4                1.000    0.53초      0.96
#     long5_box_gauss    1.000    1.28초      0.84
#   → η 를 무엇으로 두든 **네 정책 모두 최대 속도**다. 이것이 고칠 대상이다.
#
# ■ 개루프 설계 지도 (고정 피해자 long5_box_rddpg, η=0 기준)
#     η_d :  6→v*0.85   8→0.50   10→0.30   20→0.25   25→0.15   40→0.10   60→포기
#   두 점(10, 25)을 잡아 **단조성**을 본다. 한 점만으로는 우연과 구별이 안 된다.
#
# ■ ★η 는 2 로 유지한다★
#   η=0 은 과거 5/5 규칙 B 배제가 났던 조건이다. 검증된 레시피
#   (long5_box_rddpg)에 **변경을 하나만** 더해 원인을 분리한다.
#   η_d 가 정규화 역할까지 대신하는지는 이 결과를 보고 따로 시험한다.
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUTF8=1
log(){ echo "[etadot] $1 $(date +'%m-%d %H:%M')"; }

if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/$USERNAME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$C" ]; then . "$C" && conda activate uav && break; fi
  done
fi
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[etadot] ✘ torch 를 import 할 수 없다. conda activate uav 후 다시 실행할 것."
  exit 1
fi
log "python = $(python -c 'import sys;print(sys.executable)')"

TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
BOX="--mu_max_xy 1.0 --mu_max_z 0.3"
# ★long5_box_rddpg 와 완전히 동일. 다른 것은 --eta_dot 뿐이다 (DR 없음).
RC="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 --zeta 28000 \
--twin_reduce none --critic_loss mse --lr_adv 1e-4 --episode_len 20 \
--max_steps 600000 --max_episodes 300000 --save_freq 100000 \
--warmup_steps 25000 --actor_delay 0 $TASK $BOX"

log "2 런 동시 — 600k 스텝, 약 4시간 예상 (본안 5런과 CPU 공유)"
for ED in 10 25; do
  nohup python -u train_phase2.py $RC --eta_dot $ED --seed 1 \
    --run_name etadot${ED}_s1 > logs_etadot${ED}_s1.out 2>&1 &
done
wait
log "완료 — 판정은 eval/mu_rate.py 의 v_ramp 로 한다"
log "  ★mean_mu_norm(학습 로그) 으로 판정하지 말 것★ — 램프-주차형에서"
log "   v 와 무관하게 B/T=0.072 로 수렴한다. 실측에서도 같은 정책군이"
log "   0.075~0.704 로 널뛰는데 v_ramp 는 전부 1.000 이었다."
