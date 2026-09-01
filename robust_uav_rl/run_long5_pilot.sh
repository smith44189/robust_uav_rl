#!/bin/bash
# 1단계 파일럿 (5차) — 5 m 과제를 충분한 예산으로. 2×2 통제. 2026-08-31.
#
# ■ 왜 다시 도나 — 앞선 세 파일럿의 실패는 '설정'이 아니라 '예산' 문제였다
#   2·3·4차(각 8런, 300~500k)가 모두 최종 체크포인트에서 미이륙이었다. 그런데
#   중간 체크포인트 추세를 재보니 **붕괴가 아니라 학습 중**이었다:
#
#       box5_rddpg_z28000   고도비 0.06 → 0.04 → 0.10 → 0.19 → 0.77 (500k)
#                           추락률  88% →  62% →  50% →  62% →  50%
#       rate5_rddpg_z14000  고도비 0.14 → 0.17 → 0.09 → 0.12 → 0.50 (500k)
#                           추락률  88% → 100% →  88% →  75% →  25%
#
#   두 런 다 400k→500k 구간에서 **막 이륙을 배우기 시작한 시점에 학습이 끝났다.**
#   (2차에서 관측한 "0.63 → 0.03 붕괴" 도 8에피소드 표본의 요동이었을 가능성이
#    크다 — 상자 제거가 원인이라는 진단은 철회한다. 3차·4차 모두 같은 양상이다.)
#
#   참조군과 비교하면 규모 효과가 분명하다:
#       고도비 0.5 도달   기존 1.5 m 과제 ~150k   │   5 m 과제 ~450k   (3배)
#       고도비 0.96 도달  기존 1.5 m 과제  200k   │   5 m 과제 500k에 0.77 (미달)
#
#   ⇒ 5 m 과제에는 2M 스텝이 필요하다. 500k 는 "이제 막 이륙을 배운" 지점이다.
#
# ■ 두 번째 발견 — gauss 가 미이륙에 고착된다
#       rate5_gauss_z14000  고도비 0.03 → 0.01 → 0.01 → 0.01 → 0.01
#                           추락률  12% →   0% →   0% →   0% →   0%
#   200k 이후 완전 정체. 추락 0%·완주 100% 인데 지면에 누워 있다.
#   같은 조건의 rddpg 는 0.14 → 0.50 으로 올라간다.
#   기존 1.5 m 과제에서는 gauss 가 가장 잘 배웠는데(200k 에 0.96) 반대가 됐다.
#   → 이 2×2 가 그것도 함께 판정한다.
#
# ■ 설계 — 2×2 통제, ζ 는 유도값으로 통일
#       세로축  상자 유지 [±1,±1,±0.3] rate 1.0   vs   상자 제거 rate 0.105
#       가로축  결정론 RDDPG            vs   확률적 RDDPG+gauss
#
#   ★ζ 를 조건마다 다르게 두면 통제가 깨진다. 앞선 파일럿의 "500k 최선값"은
#     학습 도중 값이라 신뢰도가 낮으므로, 네 런 모두 유도값 ζ* = 27,896 ≈ 28,000
#     으로 통일한다 (envs/jamming_drone_env.py:derive_zeta —
#     α·d_rms²/(1−γ) = "추락 ≡ 포기" 가 되는 중립점. 논문 원과제에 적용하면 788,
#     논문값 1000 을 재현한다).
#
# ■ 환경 (앞선 파일럿과 동일)
#   목표 ±6 m, z 1~3 m → 중앙 5.20 m, RMS 5.29 m, 최대 8.88 m
#   실패 반경 14 m      → 최대 초기오차의 1.58배
#   γ 0.99 유지         → 비용이 거리에 조밀·단조라 근시안의 해가 작다
#
# ■ 자원 — 4런 동시 (8런보다 런당 약 2배 빠름)
#   실측 기준: 8런 동시에서 런당 약 1,887 스텝/분. 4런이면 약 3,800 스텝/분 예상.
#   2M 스텝 → 약 9시간.

cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUTF8=1

log(){ echo "[long5] $1 $(date +'%m-%d %H:%M')"; }

# ── conda 환경 보장 ────────────────────────────────────────────────────
if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/$USERNAME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$C" ]; then . "$C" && conda activate uav && break; fi
  done
fi
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[long5] ✘ torch 를 import 할 수 없다. conda activate uav 후 다시 실행할 것."
  echo "         현재 python: $(command -v python)"
  exit 1
fi
log "python = $(python -c 'import sys;print(sys.executable)')  \
torch = $(python -c 'import torch;print(torch.__version__, torch.cuda.is_available())')"

TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
BOX="--mu_max_xy 1.0 --mu_max_z 0.3"                  # 상자 유지, rate 는 기본 1.0
RATE="--mu_max_xy 25 --mu_max_z 25 --pull_rate 0.105" # 상자 제거, rate 를 탐지 하한으로

# ζ 는 네 런 통일. 그 외는 run_gauss.sh(기존 본안) 레시피와 동일.
RC="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 --zeta 28000 \
--twin_reduce none --critic_loss mse --lr_adv 1e-4 --episode_len 20 \
--max_steps 2000000 --max_episodes 300000 --save_freq 100000 \
--warmup_steps 25000 --actor_delay 0 $TASK"

log "2x2 파일럿 4런 동시 — 2M 스텝, 약 9시간 예상"
nohup python -u train_phase2.py $RC $BOX \
  --seed 1 --run_name long5_box_rddpg  > logs_long5_box_rddpg.out  2>&1 &
nohup python -u train_phase2.py $RC $BOX --adv_stochastic \
  --seed 1 --run_name long5_box_gauss  > logs_long5_box_gauss.out  2>&1 &
nohup python -u train_phase2.py $RC $RATE \
  --seed 1 --run_name long5_rate_rddpg > logs_long5_rate_rddpg.out 2>&1 &
nohup python -u train_phase2.py $RC $RATE --adv_stochastic \
  --seed 1 --run_name long5_rate_gauss > logs_long5_rate_gauss.out 2>&1 &
wait
log "학습 완료 — 무공격 고도비(>=0.50)·추락률(<=30%)부터 확인"

# 기만 크기 격자는 조건마다 도달한계가 다르므로 따로 준다.
#   상자 유지 : min(rate×T, 상자대각) = 1.446 m
#   rate 하향 : min(0.105×20, 상자대각 43.3) = 2.10 m
log "eta 스윕 2개 (조건별) 동시"
nohup python -u eval/eta_sweep.py --episodes 30 --episode_len 20 --zeta 28000 --seed 7 \
  $TASK $BOX --mags 0.1 0.2 0.35 0.5 0.7 0.9 1.2 1.44 --rates 0.1 0.3 1.0 \
  --policy box_rddpg=logs/long5_box_rddpg/checkpoints/rddpg_asym_final.pt \
  --policy box_gauss=logs/long5_box_gauss/checkpoints/rddpg_asym_final.pt \
  > eta_sweep_long5_box.out 2>&1 &
nohup python -u eval/eta_sweep.py --episodes 30 --episode_len 20 --zeta 28000 --seed 7 \
  $TASK $RATE --mags 0.15 0.3 0.5 0.8 1.1 1.4 1.7 2.1 --rates 0.02 0.05 0.105 \
  --policy rate_rddpg=logs/long5_rate_rddpg/checkpoints/rddpg_asym_final.pt \
  --policy rate_gauss=logs/long5_rate_gauss/checkpoints/rddpg_asym_final.pt \
  > eta_sweep_long5_rate.out 2>&1 &
wait
for F in box rate; do
  echo "──────── $F ────────"
  sed -n '/무공격 기준선/,$p' eta_sweep_long5_$F.out
done
log "완료"

# ※ 판정
#   1) 무공격 고도비 ≥ 0.50 이고 추락률 ≤ 30% 인 런만 유효하다.
#      ★고도비를 반드시 볼 것 — 실패반경 14 m 라 지면에 누워 있어도 종료되지 않아
#        "추락 0%·완주율 100%" 가 완벽해 보인다 (4차 gauss 가 정확히 그랬다).
#   2) 세로 대조(상자 vs rate): 경계를 어떻게 주는 것이 나은가
#   3) 가로 대조(rddpg vs gauss): 과제가 커져도 확률적 적대자가 유효한가
#   4) 유효한 런에서 'eta 판정' 표로 η 를 고른다
