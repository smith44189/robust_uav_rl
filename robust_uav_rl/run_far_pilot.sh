#!/bin/bash
# 1단계 파일럿 (2차) — 목표 5 m · 기만 상자 제거 환경에서 (ζ, η) 결정. 2026-08-29.
#
# ■ 1차 파일럿(2026-08-28, 목표 9.9 m)이 왜 실패했나
#   8런 전부 미이륙(고도비 0.05, 3스텝 만에 추락). 로그에서 직접 확인한 원인:
#   **8개 ζ 전부 "3스텝 자살"이 "끝까지 비행"보다 쌌다.**
#       rddpg_z25000  자살 28,410  vs  602스텝 완주 82,716
#       gauss_z25000  자살 28,946  vs  602스텝 완주 152,514
#   정책은 최적으로 행동한 것이다 — 우리가 자살을 보상했다.
#
#   기제: 추락하면 done=1 이라 부트스트랩이 잘려(rddpg_asym.py:676) "추락 이후의
#   가치 = 0" 이 된다. 비용 합산 문제에서 미래비용 0 은 최고의 결과이므로,
#   ζ 가 충분히 크지 않으면 자살이 최적이다. (이 기제 자체는 2026-08-03 에 이미
#   진단돼 있었다 — jamming_drone_env.py 의 ZETA 주석.)
#
#   ★ζ 를 손으로 정하면 과제 규모가 바뀔 때마다 다시 튜닝해야 한다. 비행 비용은
#     거리의 **세제곱**으로 커지기 때문이다:
#         비행 비용 ≈ 30∫α(d−vt)²dt = 10·α·d³/v
#         d: 1.54 → 9.9 m 이면 266배.  ζ 는 상수 → 상대적으로 사라진다.
#     그래서 ζ 를 유도식으로 바꿨다 (envs/jamming_drone_env.py:derive_zeta).
#
# ■ ζ 유도식 — "추락 ≡ 포기" 가 되는 중립점
#       ζ* = α · d_rms² / (1 − γ)
#   추락한 드론은 실패 반경에 떠 있는 게 아니라 **떨어진 자리**(≈임무 거리)에
#   영원히 누워 있다. 그 할인 계속비용이 위 값이고, 이는 "이륙을 아예 안 한
#   정책"의 비용과 정확히 같다. 즉 추락에 상도 벌도 주지 않는 유일한 지점이다.
#
#       ζ ≪ ζ*  →  추락이 포기보다 싸다        →  자살          (1차 파일럿 8/8)
#       ζ  = ζ* →  추락 ≡ 포기                 →  중립
#       ζ ≫ ζ*  →  추락이 포기보다 훨씬 비싸다  →  미이륙        (과거 관측)
#
#   ★독립 검증: 이 식을 RDDPG 논문의 원래 과제(고정 목표 [0,0,1])에 적용하면
#     ζ* = 788 이 나오고 논문값은 ζ = 1000 이다. 논문의 ζ 를 제1원리에서 재현한다.
#     (기각한 대안: α·R²/(1−γ) 는 기존 과제에서 25,000 으로 25배 과대였다.)
#
# ■ 환경 — 목표 거리를 5 m 로 (10 m 에서 축소)
#   목표 ±6 m, z 1~3 m  →  중앙 5.20 m, RMS 5.29 m, 최대 8.88 m
#   실패 반경 14 m       →  최대 초기오차의 1.58배 (시작 즉시 실패 없음)
#   기만 상자 [±25]      →  20초 도달한계 20 m 초과 = 비구속. rate 1.0 m/s 만 남는다
#   기만한계/임무 = 20/5.2 = 3.9   (기존 설정은 1.446/1.54 = 0.94 로, 최대로
#                                   미는 것이 늘 최적이라 내부 최적점이 없었다)
#   γ = 0.99 유지        →  유효 지평 3.33초. 비용이 거리에 조밀·단조라 근시안의
#                           해가 작다(매 스텝 가까워지면 α‖e‖²가 즉시 준다).
#                           1차 실패의 원인도 γ 가 아니라 ζ 였다.
#
# ■ ζ 격자 — 유도값 27,896 주변 {0.5×, 1×, 2×, 4×}
#   유도식은 "떨어진 자리 ≈ 임무 거리" 라는 근사이므로 값 하나를 믿지 않고
#   두 병리(자살 / 미이륙) 사이의 창을 실측한다.
#
# ■ 자원 (RTX 3080 10 GB / 24 코어 / RAM 31.8 GB)
#   8런 동시. 버퍼 1e6 선할당 = 런당 약 0.8 GB → 6.5 GB. CUDA 컨텍스트 8개 ≈ 4 GB.

cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUTF8=1

log(){ echo "[far_pilot] $1 $(date +'%m-%d %H:%M')"; }

# ── conda 환경 보장 ────────────────────────────────────────────────────
# Windows 이관 후 `python` 은 base 를 가리키고 base 에는 torch 가 없다.
# 전례: run_rarl.sh 를 conda 활성화 없이 띄워 8런이 전부
# ModuleNotFoundError: torch 로 즉시 죽었다. 다시 당하지 않도록 여기서 막는다.
if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/$USERNAME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$C" ]; then . "$C" && conda activate uav && break; fi
  done
fi
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[far_pilot] ✘ torch 를 import 할 수 없다. conda activate uav 후 다시 실행할 것."
  echo "            현재 python: $(command -v python)"
  exit 1
fi
log "python = $(python -c 'import sys;print(sys.executable)')  \
torch = $(python -c 'import torch;print(torch.__version__, torch.cuda.is_available())')"

# 유도값 27,896 의 {0.5×, 1×, 2×, 4×}
ZETAS="14000 28000 56000 112000"

# 과제 규모 + 상자 비구속. 평가 스크립트에도 똑같이 넘겨야 한다.
SCALE="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14 --mu_max_xy 25 --mu_max_z 25"

# run_gauss.sh(기존 본안)와 인자를 대조해 과제 규모·ζ·스텝 외에는 전부 동일함을 확인했다.
# η=2 는 임시 자리표시자다 — 이 파일럿의 목적이 그 값을 정하는 것이다.
# (η는 사용자 손실의 그래디언트에 들어가지 않으므로 피해자 정책은 η에 거의 무관하다.)
# max_steps 500k: 1차에서 300k 는 부족했다 — 기존 과제 참조군도 300k 에서
# 에피길이 105~455 로 아직 학습 중이었다.
RC="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 --twin_reduce none \
--critic_loss mse --lr_adv 1e-4 --episode_len 20 --max_steps 500000 \
--max_episodes 300000 --save_freq 100000 --warmup_steps 25000 --actor_delay 0 $SCALE"

log "파일럿 학습 8런 = {RDDPG, +gauss} x zeta{$ZETAS} 동시 — 약 4시간 예상"
for Z in $ZETAS; do
  nohup python -u train_phase2.py $RC --zeta $Z \
    --seed 1 --run_name pilot5_rddpg_z$Z > logs_pilot5_rddpg_z$Z.out 2>&1 &
  nohup python -u train_phase2.py $RC --zeta $Z --adv_stochastic \
    --seed 1 --run_name pilot5_gauss_z$Z > logs_pilot5_gauss_z$Z.out 2>&1 &
done
wait
log "학습 완료 — 무공격 완주·고도비부터 확인 (미이륙이면 스윕이 무의미하다)"

# ζ 는 학습에 쓴 값과 같은 값으로 평가해야 비용 함수가 일치한다.
# 기만 크기 격자도 5 m 과제에 맞춘다 (도달한계 20 m).
log "eta 스윕 4개 (zeta 별) 동시 — 약 15분 예상"
for Z in $ZETAS; do
  nohup python -u eval/eta_sweep.py --episodes 30 --episode_len 20 --zeta $Z --seed 7 \
    $SCALE --mags 0.5 1 2 4 8 12 16 20 --rates 0.1 0.3 1.0 \
    --policy rddpg_z$Z=logs/pilot5_rddpg_z$Z/checkpoints/rddpg_asym_final.pt \
    --policy gauss_z$Z=logs/pilot5_gauss_z$Z/checkpoints/rddpg_asym_final.pt \
    > eta_sweep5_z$Z.out 2>&1 &
done
wait
for Z in $ZETAS; do
  echo "──────── zeta=$Z ────────"
  sed -n '/무공격 기준선/,$p' eta_sweep5_z$Z.out
done
log "완료 — eta_sweep5_z*.out 의 'eta 판정' 표에서 합격 (zeta, eta) 조합을 고를 것"

# ※ 판정 순서
#   1) 먼저 '무공격 기준선' 의 고도비(≥0.50)와 추락률(≤30%)을 본다.
#      미이륙이면 그 ζ 는 "너무 큰" 쪽 병리이고, 3스텝 자살이면 "너무 작은" 쪽이다.
#   2) 살아남은 ζ 중에서 'eta 판정' 표의 합격 η 를 고른다.
