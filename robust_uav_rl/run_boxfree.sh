#!/usr/bin/env bash
# 상자 제거(방안 B) — 3팔 × 5시드.  2026-09-08
#
# ══ 무엇이 바뀌었나 ═══════════════════════════════════════════════════════
#
# 1) 상자 제거    --no_mu_clip
#      μ 에 축별 크기 상한(±[1,1,0.3], 대각 1.446 m)을 걸지 않는다.
#      무제한이 아니다 — rate 한계(pull_rate 1.0 m/s)가 남아
#        도달 가능 최대 = 1.0 × 20 s = 20 m (실측 19.9999),
#      임무는 fail_radius 14 m 에서 먼저 끝난다.
#      ★--mu_max_xy/z 는 1.0/0.3 그대로 둔다: 그것은 DR·평가의 대본 공격자
#        진폭 단위(SlowDrift·Corner·Random·Intermittent)이자 추정기 clip
#        기준이다.  함께 키우면 "상자 제거"가 아니라 "공격 증폭"이 된다.
#      실측: 대본 공격자 진폭 변화 없음 (SlowDrift 1.4457 / Corner 1.4457 / P8 0.600)
#
# 2) ★σ_b = 0.002   --imu_bias_sd 0.002        ← 방안 B 의 핵심
#      방해항 ν = ∫drift dt = σ_b × 200 [m] (실측: 0.02→4.023, 0.002→0.449).
#      σ_b=0.02 (원시 바이어스) 에서는 방해항 4.0 m 가 신호 μ(0.1~1.4 m)를
#      압도해, 상자 clip 없이는 추정기가 폐기보다 나쁘다 (2.448 vs 1.414).
#      0.002 = GPS 보조로 온라인 추정·제거한 뒤의 잔여 바이어스.
#      실제 관성항법은 이 바이어스를 상시 추정하므로 이쪽이 물리적으로 옳다.
#      → 상자도 clip 도 없이 추정기가 성립한다 (in-env 실측 최악 0.299,
#        원래 조건(상자O clipO) 0.696 보다도 2.3배 좋다).
#
# 3) ρ 무관 추정기 재튜닝   --estimator rhofree --kf_q_mudot 1e-4 --q_nu_ddot 1e-4
#      w ≡ ∫r_v dt + Z = μ + ν + 잡음 (ρ 가 정확히 소거).
#      σ_b 를 낮췄으므로 옛 튜닝값 (1e0, 3e-1) 은 무효다.  격자를 넓혀
#      (1e-6~1e1) × (1e-6~1e0) 재탐색 → (1e-4, 1e-4) 내부 최적점.
#      ⚠ 근방 민감도가 날카롭다 (10배 벗어나면 최악오차 0.527 → 1.6~3.1).
#        학습이 끝나면 최종 정책으로 재검증할 것.
#
# 4) 추정기 clip 제거   --no_estimator_box
#      상자를 껐는데 μ̂ 를 상자로 clip 하면 μ 는 20 m 까지 가는데 μ̂ 이 1 m 에서
#      포화한다 → 환경이 assert 로 막는다.
#
# 5) 요 각속도 벌점   --eps_yaw_rate 0.051     (Phase3.5 §8 미해결 항목)
#      기존 정책 14개 전부 1,900~5,300 °/s 자전.  ω=44 rad/s 에서 IMU 1 cm
#      오프셋의 원심 비력이 19.4 m/s² = 모델 σ_b(0.002) 의 9,700배라
#      센서 모델과 양립하지 않는다.  실험 D: |ω_z| 35.9→2.0 rad/s, 손실 없음.
#
# ══ 팔 (같은 환경·같은 예산 — 비교의 전제) ════════════════════════════════
#     boxfree_td3_s*    TD3, 학습 중 기만 없음      (비강건 기준선)
#     boxfree_rddpg_s*  RDDPG η=2, DR 없음          (적대자만)
#     boxfree_dru_s*    RDDPG η=2 + uniformDR       (본안)
#   ★TD3 도 같은 68차원 센서 환경에서 학습한다.  한쪽만 센서를 켜면
#     관측이 52 vs 68 로 달라져 아예 다른 과제가 되고 비교가 무의미해진다.
#
# ══ 실행 방식 — CPU 15프로세스 × 1스레드 ══════════════════════════════════
#   측정: 이 작업은 커널 실행 오버헤드에 묶여 있어(배치 32배 → 시간 1.13배)
#   CPU 가 GPU 보다 빠르다(5.32 vs 7.03 ms/스텝).  그리고 프로세스당 1스레드가
#   압도적으로 효율적이다(16런×1스레드 1.38 런/h vs 4런×4스레드 0.80 런/h).
#   기존 GPU 4런 병렬(0.60 런/h) 대비 2.3배.  코드는 한 줄도 안 바꿨다 —
#   CUDA_VISIBLE_DEVICES=-1 로만 전환한다 ('' 는 금지: is_available()=True
#   인데 device_count()=0 이라 실행 중 터진다).
#
# ══ 관측할 것 ═════════════════════════════════════════════════════════════
#   ‖μ‖ 열 (신규).  velocity 모드에서 옛 ‖μ‖ 는 실제로 ‖μ̇‖ 였고 rate 에서
#   포화해 정보가 없었다.  이제 ‖μ̇‖ 와 ‖μ‖ 를 분리해 찍는다.
#     ‖μ‖ > 20 m       → rate 한계가 깨졌다 (버그)
#     ‖μ‖ 가 10 m 근처 유지 → 적대자가 η²‖μ‖² 손해를 학습하지 못했다
#     ‖μ‖ 가 1 m 안쪽   → 자기 제한 확인 (기대 거동)
cd "$(cd "$(dirname "$0")" && pwd)"

export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

log(){ echo "[boxfree] $1  $(date +'%m-%d %H:%M:%S')"; }
PY=python
if ! $PY -c "import torch" >/dev/null 2>&1; then
  for C in "/c/Users/user/anaconda3/etc/profile.d/conda.sh" \
           "$HOME/miniconda3/etc/profile.d/conda.sh" \
           "$HOME/anaconda3/etc/profile.d/conda.sh"; do
    [ -f "$C" ] && . "$C" && conda activate uav && break
  done
fi
$PY -c "import torch" || { echo "[boxfree] torch 없음"; exit 1; }
log "python = $($PY -c 'import sys;print(sys.executable)')"

# ── 관문 1: 회귀 (환경 코드가 안 바뀌었는가) ────────────────────────────────
log "회귀 검사 (kf 경로 + rhofree 경로) …"
$PY tools/regression.py > logs_boxfree_regression.out 2>&1 || {
  echo "[boxfree] ☠ 회귀 실패 — logs_boxfree_regression.out 확인"; exit 1; }
grep -E "^(OK|DIFF|★|☠)" logs_boxfree_regression.out
# ── 관문 2: 인자 표류 (두 정의가 어긋나지 않는가) ───────────────────────────
log "인자 표류 검사 …"
$PY tools/argdrift.py > logs_boxfree_argdrift.out 2>&1 || {
  echo "[boxfree] ☠ 인자 표류 — logs_boxfree_argdrift.out 확인"; exit 1; }
grep -E "표류|키워드" logs_boxfree_argdrift.out
log "두 관문 통과"

TASK="--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
SENS="--sensor_noise_p 1.0 --spoof_velocity random --estimator rhofree \
--kf_q_mudot 1e-4 --q_nu_ddot 1e-4 --imu_bias_sd 0.002 \
--no_estimator_box --no_mu_clip --eps_yaw_rate 0.051"
COMMON="--zeta 28000 --episode_len 20 --max_steps 2000000 --max_episodes 300000 \
--save_freq 100000 --warmup_steps 25000 --twin_reduce none --actor_delay 0 \
--mu_max_xy 1.0 --mu_max_z 0.3 $TASK $SENS"
RD="--critic true --adv_action_mode velocity --eta 2 --gamma 0.99 \
--critic_loss mse --lr_adv 1e-4"

log "3팔 × 5시드 = 15런 동시 (CPU 15프로세스 × 1스레드), 11시간 예상"
for S in 1 2 3 4 5; do
  nohup $PY -u train_phase2.py $COMMON $RD --dr_corner_prob 0.3 --dr_uniform \
    --seed $S --run_name boxfree_dru_s$S   > logs_boxfree_dru_s$S.out   2>&1 &
  nohup $PY -u train_phase2.py $COMMON $RD \
    --seed $S --run_name boxfree_rddpg_s$S > logs_boxfree_rddpg_s$S.out 2>&1 &
  nohup $PY -u train_phase2_td3.py $COMMON --spoof none \
    --seed $S --run_name boxfree_td3_s$S   > logs_boxfree_td3_s$S.out   2>&1 &
done
log "15런 기동 완료 — 대기"
wait
log "★학습 완료★"
