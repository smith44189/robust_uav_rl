#!/bin/bash
# 1단계 파일럿 (4차) — 상자를 없애되 rate 를 실측 탐지 하한으로 내린다. 2026-08-30.
#
# ■ 발상 — 상자가 하던 일을 '탐지 하한'이 유도하게 한다
#   2차 파일럿(상자 제거 + rate 1.0)은 8런 전부 미이륙으로 붕괴했다. 원인은
#   적대자가 20초에 μ 를 약 20 m 까지 밀어 임무(5 m)를 압도했기 때문이다.
#
#   가속도 제약을 넣자는 안이 나왔으나 산수로 기각된다 — 적대자의 최적 전략이
#   "최대 가속으로 rate 한계까지 올린 뒤 유지" 라, 잃는 변위는 v²/(2a) 뿐이다:
#       a_max = 0.1 m/s² (극단적으로 강한 제약) 에서도 20초 μ 최대 15.0 m
#       a_max = 1.0                                          19.5 m
#   가속도는 '변화율의 변화율'만 묶고 **누적 변위를 못 묶는다.**
#
#   ★그런데 EKF innovation gate 가 실제로 검사하는 것은 가속도가 아니라
#     "관성 예측 대비 GPS 가 벌어지는 **속도**" — 즉 μ̇ 다. 그리고 rate 를 낮추면
#     μ 는 곧바로 묶인다:  μ_max = rate × T
#
#       pull_rate   탐지하한 대비   20초 μ 최대   임무 5.2 m 대비
#         1.000        9.5x         20.00 m         3.85     ← 2차: 붕괴
#         0.300        2.9x          6.00 m         1.15
#         0.105        1.0x          2.10 m         0.40     ← 이 실행
#
#     실측 탐지 하한 0.105 m/s (관측 스택만으로 μ̇ 를 추정하는 선형 프로브 R²=0.89,
#     2026-08-06) 로 두면 μ_max = 2.10 m 로, 현재 상자 대각 1.446 m 와 거의 같다.
#     **상자가 하던 일을 실측이 유도한다 — 가정이 아니다.**
#
#   그리고 이것은 이미 지적돼 있던 비현실성을 고치는 일이기도 하다
#   (26.8.21_논문미팅_자료.md:420 — "학습된 적대자가 스텝의 35%에서 rate 1.0 m/s 에
#    포화. 탐지 하한의 10배로, 실제 스푸퍼라면 innovation test 에 즉시 걸린다").
#   부록 B.5 우선순위 1 의 'rate 하향' 을 실행하는 것이기도 하다.
#
# ■ 부수 효과 — 모서리가 사라진다
#   상자는 정육면체라 8개 모서리가 있었고, 그것이 방향 붕괴(집중도 0.55~0.69)와
#   '모서리 DR' 의 임의성을 낳았다. rate 제약은 **구(球)** 라 특별한 방향이 없다.
#   교수님이 지적하신 임의성이 구조적으로 제거된다.
#
# ■ 남는 한계 (정직하게)
#   rate 를 낮춰도 J_adv = (α k² − η²)‖μ‖² 의 제곱 대칭은 그대로라 적대자는
#   여전히 경계(최대 rate)에서 최적이다. 바뀌는 것은 (1) 경계가 실측에서
#   유도된다는 것, (2) 경계가 임무보다 작아 피해자가 날 수 있다는 것이다.
#   내부 최적점을 구조적으로 만들려면 비용에 '탐지' 항이 필요하다 — 별도 과제.
#
# ■ 통제 — 3차(run_box5_pilot.sh)와 나란히 읽는다
#   과제 규모·ζ 격자·스텝·레시피 전부 동일. 다른 것은 상자와 rate 뿐이다.
#       2차  상자 [±25]        rate 1.0     μ_max 20.00 m   → 붕괴(미이륙)
#       3차  상자 [±1,±1,±0.3] rate 1.0     μ_max  1.446 m
#       4차  상자 [±25]        rate 0.105   μ_max  2.10 m   ← 이 실행

cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUTF8=1

log(){ echo "[rate5] $1 $(date +'%m-%d %H:%M')"; }

# ── conda 환경 보장 ────────────────────────────────────────────────────
if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/$USERNAME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$C" ]; then . "$C" && conda activate uav && break; fi
  done
fi
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[rate5] ✘ torch 를 import 할 수 없다. conda activate uav 후 다시 실행할 것."
  echo "         현재 python: $(command -v python)"
  exit 1
fi
log "python = $(python -c 'import sys;print(sys.executable)')  \
torch = $(python -c 'import torch;print(torch.__version__, torch.cuda.is_available())')"

ZETAS="14000 28000 56000 112000"

# ★3차와 다른 것은 mu_max(상자 제거)와 pull_rate 뿐이다.
SCALE="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14 --mu_max_xy 25 --mu_max_z 25"
RATE="--pull_rate 0.105"

RC="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 --twin_reduce none \
--critic_loss mse --lr_adv 1e-4 --episode_len 20 --max_steps 500000 \
--max_episodes 300000 --save_freq 100000 --warmup_steps 25000 --actor_delay 0 $SCALE $RATE"

log "파일럿 학습 8런 = {RDDPG, +gauss} x zeta{$ZETAS} 동시 (3차와 병행)"
for Z in $ZETAS; do
  nohup python -u train_phase2.py $RC --zeta $Z \
    --seed 1 --run_name rate5_rddpg_z$Z > logs_rate5_rddpg_z$Z.out 2>&1 &
  nohup python -u train_phase2.py $RC --zeta $Z --adv_stochastic \
    --seed 1 --run_name rate5_gauss_z$Z > logs_rate5_gauss_z$Z.out 2>&1 &
done
wait
log "학습 완료 — 무공격 고도비(>=0.50)·추락률(<=30%)부터 확인"

# 기만 크기 격자를 도달한계(0.105 × 20 = 2.10 m) 안으로 맞춘다.
# 램프 속도도 pull_rate 이하여야 한다.
log "eta 스윕 4개 (zeta 별) 동시 — 약 15분 예상"
for Z in $ZETAS; do
  nohup python -u eval/eta_sweep.py --episodes 30 --episode_len 20 --zeta $Z --seed 7 \
    $SCALE $RATE --mags 0.15 0.3 0.5 0.8 1.1 1.4 1.7 2.1 --rates 0.02 0.05 0.105 \
    --policy rddpg_z$Z=logs/rate5_rddpg_z$Z/checkpoints/rddpg_asym_final.pt \
    --policy gauss_z$Z=logs/rate5_gauss_z$Z/checkpoints/rddpg_asym_final.pt \
    > eta_sweep_rate5_z$Z.out 2>&1 &
done
wait
for Z in $ZETAS; do
  echo "──────── zeta=$Z ────────"
  sed -n '/무공격 기준선/,$p' eta_sweep_rate5_z$Z.out
done
log "완료 — eta_sweep_rate5_z*.out 의 'eta 판정' 표를 3차(box5)와 대조할 것"

# ※ eta_sweep 에도 $RATE 를 넘긴다. env 의 pull_rate 가 다르면 도달한계
#   min(rate×T, 상자대각) 이 어긋나 'M*/한계' 비율이 잘못 계산된다.
