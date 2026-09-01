#!/bin/bash
# 1단계 파일럿 (3차) — 기만 상자는 그대로 두고 임무만 5 m 로. 2026-08-30.
#
# ■ 이 파일럿의 존재 이유 — 직전 파일럿과 "상자 하나만" 다르다
#   2차 파일럿(run_far_pilot.sh, 목표 5 m + 상자 제거 [±25])은 8런 전부 미이륙으로
#   실패했다. 중간 체크포인트를 재보니 **스텝 부족이 아니라 학습 붕괴**였다:
#       pilot5_rddpg_z56000   고도비 0.63(100k) → 0.03 → 0.02 → 0.01 → 0.04
#       pilot5_gauss_z112000  고도비 0.15 → 0.72(200k) → 0.01 → 0.02 → 0.02
#   즉 정책이 비행을 배웠다가 **버렸다**.
#
#   원인: 상자를 없애니 적대자가 rate 한계(μ̇≈0.97 전 구간 실측)로 계속 밀어
#   20초에 μ 가 약 20 m 까지 자란다. 임무는 5 m 인데 기만이 20 m 다.
#   그 상황에서 이륙은 자살이고, 지면에 누워 있으면 롤·피치 0 이고 진짜 오차도
#   5 m < 실패반경 14 m 라 절대 죽지 않는다. **"누워 있기"가 진짜 최적 대응이다.**
#
#   ★그리고 이것은 튜닝 실패가 아니라 구조적이다:
#       c_user ≈ α k²‖μ‖²   (k = 드론이 기만을 따라가는 비율)
#       벌점    = η²‖μ‖²
#       J_adv  = (α k² − η²)‖μ‖²
#     둘 다 ‖μ‖ 의 제곱이라 계수의 부호만 남는다 — 무한대로 밀거나(αk²>η²)
#     아예 포기하거나(αk²<η²) 둘 중 하나이고 **중간이 없다.**
#     설계 지도에서 η=2.5↔3.0 사이가 "전부 아니면 전무"로 급변한 것이 이것이다.
#
#     ⇒ **η²‖μ‖² 페널티만으로는 외란 크기에 내부 최적점을 만들 수 없다.**
#        경계는 임의적 가정이 아니라 게임을 비퇴화로 만드는 구조다.
#        (로그 배리어도 대안이 아니다 — 26.8.21 미팅자료 §"시도했고 실패한 것":
#         8런×2M 으로 시험했고 적대자 병리는 고쳤지만 게임이 쉬워져 피해자가
#         거부를 배우지 못했다. 기울기 0.94~0.97 = naive.)
#
# ■ 그래서 이번 설계 — 경계는 유지하고 '상자/임무' 비율만 낮춘다
#       기존 설정   상자 대각 1.446 m / 임무 1.54 m = 0.94  ← 최대 외란이 늘 최적
#       이번 설정   상자 대각 1.446 m / 임무 5.20 m = 0.28
#   적대자가 임무 전체를 흔들 수는 없지만 경계는 살아 있으므로 게임이 비퇴화다.
#
# ■ 통제 — 2차 파일럿과 딱 하나만 다르게 한다
#   목표 규모·실패반경·ζ 격자·스텝·레시피 전부 동일. **--mu_max_xy/z 만 바뀐다.**
#       2차: --mu_max_xy 25   --mu_max_z 25     (비구속)
#       3차: --mu_max_xy 1.0  --mu_max_z 0.3    (기존 상자)
#   그래야 "경계가 게임을 비퇴화로 만드는가"에 통제된 답이 나온다.
#
# ■ 환경
#   목표 ±6 m, z 1~3 m  →  중앙 5.20 m, RMS 5.29 m, 최대 8.88 m
#   실패 반경 14 m       →  최대 초기오차의 1.58배 (시작 즉시 실패 없음)
#   기만 상자 [±1,±1,±0.3] (대각 1.446 m) — 기존 위협 모델 그대로
#   pull_rate 1.0 m/s, γ 0.99 — 둘 다 유지
#
# ■ ζ 격자 — 유도값 27,896 의 {0.5×, 1×, 2×, 4×}
#   ζ* = α·d_rms²/(1−γ) = "추락 ≡ 포기" 가 되는 중립점
#   (envs/jamming_drone_env.py:derive_zeta. 논문 원과제에 적용하면 788, 논문값 1000)
#   ★2차 파일럿에서 이 격자가 두 병리 사이의 전이를 그대로 보여줬다:
#       ζ=14k  추락 83% (자살 쪽)  →  ζ=112k  추락 0% · 고도비 0.01 (미이륙 쪽)
#     상자를 되살리면 그 전이가 어떻게 바뀌는지가 이 실험의 관전 포인트다.

cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUTF8=1

log(){ echo "[box5] $1 $(date +'%m-%d %H:%M')"; }

# ── conda 환경 보장 ────────────────────────────────────────────────────
# Windows 이관 후 `python` 은 base 를 가리키고 base 에는 torch 가 없다.
# 전례: run_rarl.sh 를 conda 활성화 없이 띄워 8런이 전부 ModuleNotFoundError 로 죽었다.
if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/$USERNAME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$C" ]; then . "$C" && conda activate uav && break; fi
  done
fi
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[box5] ✘ torch 를 import 할 수 없다. conda activate uav 후 다시 실행할 것."
  echo "        현재 python: $(command -v python)"
  exit 1
fi
log "python = $(python -c 'import sys;print(sys.executable)')  \
torch = $(python -c 'import torch;print(torch.__version__, torch.cuda.is_available())')"

ZETAS="14000 28000 56000 112000"

# ★2차 파일럿의 SCALE 과 mu_max 만 다르다.
SCALE="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14 --mu_max_xy 1.0 --mu_max_z 0.3"

# η=2 는 임시 자리표시자다 — 파일럿의 목적이 그 값을 정하는 것이다.
# (η는 사용자 손실의 그래디언트에 들어가지 않으므로 피해자 정책은 η에 거의 무관하다.)
RC="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 --twin_reduce none \
--critic_loss mse --lr_adv 1e-4 --episode_len 20 --max_steps 500000 \
--max_episodes 300000 --save_freq 100000 --warmup_steps 25000 --actor_delay 0 $SCALE"

log "파일럿 학습 8런 = {RDDPG, +gauss} x zeta{$ZETAS} 동시 — 약 4시간 예상"
for Z in $ZETAS; do
  nohup python -u train_phase2.py $RC --zeta $Z \
    --seed 1 --run_name box5_rddpg_z$Z > logs_box5_rddpg_z$Z.out 2>&1 &
  nohup python -u train_phase2.py $RC --zeta $Z --adv_stochastic \
    --seed 1 --run_name box5_gauss_z$Z > logs_box5_gauss_z$Z.out 2>&1 &
done
wait
log "학습 완료 — 무공격 고도비(>=0.50)·추락률(<=30%)부터 확인"

# 기만 크기 격자를 상자 대각(1.446 m) 안으로 맞춘다.
log "eta 스윕 4개 (zeta 별) 동시 — 약 15분 예상"
for Z in $ZETAS; do
  nohup python -u eval/eta_sweep.py --episodes 30 --episode_len 20 --zeta $Z --seed 7 \
    $SCALE --mags 0.1 0.2 0.35 0.5 0.7 0.9 1.2 1.44 --rates 0.1 0.3 1.0 \
    --policy rddpg_z$Z=logs/box5_rddpg_z$Z/checkpoints/rddpg_asym_final.pt \
    --policy gauss_z$Z=logs/box5_gauss_z$Z/checkpoints/rddpg_asym_final.pt \
    > eta_sweep_box5_z$Z.out 2>&1 &
done
wait
for Z in $ZETAS; do
  echo "──────── zeta=$Z ────────"
  sed -n '/무공격 기준선/,$p' eta_sweep_box5_z$Z.out
done
log "완료 — eta_sweep_box5_z*.out 의 'eta 판정' 표에서 합격 (zeta, eta) 조합을 고를 것"

# ※ 판정 순서
#   1) '무공격 기준선' 의 고도비(≥0.50)와 추락률(≤30%) — 미이륙/자살 병리 배제
#      ★고도비를 반드시 볼 것. 실패반경이 14 m 라 지면에 누워 있어도 종료되지 않아
#        "추락 0%·완주율 100%" 가 완벽해 보인다 (2차 파일럿 ζ=112k 가 정확히 그랬다).
#   2) 살아남은 ζ 에서 'eta 판정' 표의 합격 η 를 고른다.
#   3) 2차 파일럿(상자 제거)과 대조 — 상자가 붕괴를 막았는지가 이 실험의 결론이다.
