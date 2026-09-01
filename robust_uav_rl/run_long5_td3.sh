#!/bin/bash
# 5차 파일럿의 비적대 기준선 — TD3 (공격 없이 학습). 2026-08-31.
#
# ■ 두 가지 역할을 동시에 한다
#
#   (1) 논문의 대조군
#       최종 비교는 TD3 / RDDPG / RDDPG+gauss 세 계열이다. TD3 는 "적대적 학습을
#       하지 않은 표준 정책" 으로, 강건성 주장의 기준선이 된다. 과제 규모를
#       바꿨으므로 기준선도 새 과제에서 다시 학습해야 한다.
#
#   (2) ★더 급한 역할 — 과제 자체가 학습 가능한가
#       2·3·4·5차 파일럿에서 적대적 학습이 계속 미이륙에 머물렀다. 그런데
#       "적대자 때문에 못 배우는 것" 인지 "5 m 과제 자체가 이 예산으로 안 되는 것"
#       인지 아직 구분하지 못했다. TD3 는 공격이 아예 없으므로 **가장 쉬운 버전**이다.
#
#           TD3 가 난다   →  과제는 학습 가능. 적대자가 원인
#           TD3 도 못 난다 →  과제/예산/보상 설계가 원인. 적대자는 무관
#
#       이 구분이 앞으로의 방향을 결정하므로, 5차 본 실행과 병행해서 지금 돌린다.
#
# ■ 설정 — 5차(run_long5_pilot.sh)와 과제를 정확히 일치시킨다
#   목표 ±6 m, z 1~3 m, 실패반경 14 m, ζ=28,000, 20초, 2M 스텝
#   ★TD3 는 적대자가 없으므로 상자·rate 는 학습에 영향이 없다(μ≡0). 그래도
#     환경을 같게 만들기 위해 상자 기본값을 그대로 둔다.
#   --spoof none : 학습 중 기만 없음. 평가에서만 공격을 받는다(비적대 기준선의 정의).
#
# ■ 자원
#   5차 4런이 이미 돌고 있다(OMP 4 x 4런 = 16 스레드 / 24 코어). TD3 는 적대자
#   신경망이 없어 가볍다. 2 스레드만 준다.

cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUTF8=1

log(){ echo "[td3] $1 $(date +'%m-%d %H:%M')"; }

# ── conda 환경 보장 ────────────────────────────────────────────────────
if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/$USERNAME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$C" ]; then . "$C" && conda activate uav && break; fi
  done
fi
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[td3] ✘ torch 를 import 할 수 없다. conda activate uav 후 다시 실행할 것."
  exit 1
fi
log "python = $(python -c 'import sys;print(sys.executable)')"

TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"

log "TD3 기준선 1런 — 2M 스텝, 공격 없음"
nohup python -u train_phase2_td3.py \
  --spoof none --zeta 28000 --episode_len 20 \
  --max_steps 2000000 --max_episodes 300000 --save_freq 100000 \
  --warmup_steps 25000 --twin_reduce none --actor_delay 0 \
  $TASK --seed 1 --run_name long5_td3 > logs_long5_td3.out 2>&1 &
wait
log "완료 — 무공격 고도비(>=0.50)·추락률(<=30%) 로 '과제 학습 가능성' 을 먼저 판정할 것"
