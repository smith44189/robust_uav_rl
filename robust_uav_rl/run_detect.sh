#!/bin/bash
# Phase 5 본 학습 — 탐지 항 도입. 상자 제거. 2026-09-01.
#
# ■ 왜 이 설정인가 — 설계 지도(eval/pfa_map.py)가 정한 것
#   지금까지의 문제: 적대자가 크기를 전혀 조절하지 못한다. 5 seed 전부
#   요청 ‖μ̇‖ 중앙 1.73, **1.0 미만이 0%**. 원인은 구조적이다 —
#       J_adv = (α k² − η²)‖μ‖²   ← 피해와 벌점이 같은 차수라 계수 부호만 남는다
#   η 를 무엇으로 두든 argmax 는 0 아니면 경계다. H∞ 가 크기를 정하지 못한다.
#
#   탐지는 "크게 밀면 들켜서 공격이 끊긴다"로 **피해 쪽을 포화**시켜 이 대칭을 깬다.
#   설계 지도 실측 (3 정책 × 5 P_FA × 8 속도, 환경에 탐지를 실제로 켜서 측정):
#
#       상자 없음         최적 v*        J비율        합격
#       탐지 없음         1.000 (경계)   6.2~8.7      0/3   ← 추락 100%. 2·4차 붕괴의 원인
#       P_FA 10%         0.05~0.105     1.04~1.08    0/3   ← 공격이 너무 약함
#       P_FA  5%         0.105          1.05~1.16    0/3
#       P_FA  1%         0.105~0.150    1.10~1.29    1/3
#       P_FA 0.1%        0.150~0.200    1.25~1.54    **3/3 ✔**
#
#   ⇒ detect_pfa = 0.001. 최적 속도가 τ(0.105)의 1.4~1.9배로, 탐지 하한보다
#     확실히 위이면서 문턱(4.65τ = 0.488)보다 확실히 아래 — 봉우리가 격자 끝이 아니다.
#
# ■ 상자는 반드시 열어야 한다
#   상자를 두면 탐지와 겹쳐 적대자가 이중으로 묶인다 (같은 지도, 상자 있는 조건에서
#   P_FA 1% J비율이 1.29 → 1.12 로 떨어졌다). 탐지가 상자의 역할을 대신한다.
#   pull_rate 1.0 은 물리 한계(수신기 추적 루프)로만 남기고, 실효 한계는 탐지가
#   0.15 근처로 만든다 — "할 수 있지만 안 하는" 것이 학습으로 나와야 한다.
#
# ■ 2×3 설계 — 탐지가 크기를, gauss 가 방향을 맡는다
#   탐지 확률 h(v)=Q(c−v/τ) 는 ‖μ̇‖ 크기에만 의존한다(등방). 따라서 **방향 붕괴는
#   탐지가 고치지 못한다.** 방향은 확률적 정책이 맡는다 (실측: 집중도 0.690→0.550,
#   붕괴 seed 2/5→0/5). 두 기제가 다른 축이라 충돌하지 않는다.
#       세로  결정론 RDDPG  vs  확률적 RDDPG+gauss
#       가로  seed 1, 2, 3
#   ★seed 3개인 이유: 5 m 과제의 수렴 실패율이 40%(2/5) 였다. 조건당 1~2개는
#     살아남아야 비교가 가능하다.
#
# ■ 판정
#   ① 무공격 고도비 >= 0.50, 추락률 <= 30%  (미이륙 배제 — 반드시 먼저 볼 것)
#   ② **적대자 요청 ‖μ̇‖ 의 분포** — 이번 실험의 핵심.
#      지금까지 중앙 1.73 · <1.0 이 0% 였다. 탐지가 작동하면 0.15 근처로 내려와야 한다.
#   ③ 성능 매트릭스에서 TD3 대비 (새 평가 설계로)

cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export PYTHONUTF8=1

log(){ echo "[detect] $1 $(date +'%m-%d %H:%M')"; }

# ── conda 환경 보장 ────────────────────────────────────────────────────
if ! python -c "import torch" >/dev/null 2>&1; then
  for C in "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/$USERNAME/anaconda3/etc/profile.d/conda.sh" \
           "/c/Users/user/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$C" ]; then . "$C" && conda activate uav && break; fi
  done
fi
if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[detect] ✘ torch 를 import 할 수 없다. conda activate uav 후 다시 실행할 것."
  exit 1
fi
log "python = $(python -c 'import sys;print(sys.executable)')"

TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
OPEN="--mu_max_xy 25 --mu_max_z 25"      # 상자 제거 — 탐지가 대신 묶는다
DET="--detect_pfa 0.001"                 # 설계 지도가 정한 값 (3/3 합격)

RC="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 --zeta 28000 \
--twin_reduce none --critic_loss mse --lr_adv 1e-4 --episode_len 20 \
--max_steps 2000000 --max_episodes 300000 --save_freq 100000 \
--warmup_steps 25000 --actor_delay 0 $TASK $OPEN $DET"

log "본 학습 6런 = {RDDPG, +gauss} x seed{1,2,3} 동시 — 2M 스텝, 약 13시간 예상"
for S in 1 2 3; do
  nohup python -u train_phase2.py $RC --seed $S \
    --run_name det_rddpg_s$S > logs_det_rddpg_s$S.out 2>&1 &
  nohup python -u train_phase2.py $RC --adv_stochastic --seed $S \
    --run_name det_gauss_s$S > logs_det_gauss_s$S.out 2>&1 &
done
wait
log "학습 완료 — ①미이륙 배제 → ②적대자 요청 ‖μ̇‖ 분포 → ③성능 매트릭스 순으로 볼 것"
