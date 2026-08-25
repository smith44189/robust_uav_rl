#!/bin/bash
# v_true_8s (RDDPG velocity) vs s1_td31q (plain TD3 단일Q) — 500ep 정식 평가
# 두 정책 모두 박스 [±1.0,±1.0,±0.3], ζ=10000, 6000 에피소드 학습으로 조건 일치.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=5
log(){ echo "[v8] $1 $(date +'%m-%d %H:%M')"; }

# 1) TD3 쪽 체크포인트는 이미 선택돼 있음(s1_td31q/selected.pt), RDDPG도 완료.
log "BR 학습 시작"
# ★BR의 adv_action_mode는 피해자가 학습된 모드와 일치시켜야 한다.
nohup python -u train_best_response.py --victim logs/v_true_8s/checkpoints/selected.pt \
  --zeta 10000 --run_name br_v_true_8s --seed 0 --max_episodes 1500 \
  --adv_action_mode velocity > logs_br_v_true_8s.out 2>&1 &
nohup python -u train_best_response.py --victim logs/s1_td31q/checkpoints/selected.pt \
  --zeta 10000 --run_name br_s1_td31q_v --seed 0 --max_episodes 1500 \
  --adv_action_mode velocity > logs_br_s1_td31q_v.out 2>&1 &
wait
log "BR 학습 완료"

for m in "v_true_8s br_v_true_8s" "s1_td31q br_s1_td31q_v"; do
  set -- $m
  python -u eval/select_br.py --victim logs/$1/checkpoints/selected.pt \
    --br_dir logs/$2/checkpoints --zeta 10000 --episodes 40 --link > selbr_$2.out 2>&1
done
log "최강 BR 선택 완료"

python -u eval/evaluation_matrix.py --zeta 10000 --episodes 500 --drift_rate 1.0 --seed 0 \
  --policy RDDPG_vel=logs/v_true_8s/checkpoints/selected.pt \
  --policy plainTD3=logs/s1_td31q/checkpoints/selected.pt \
  --br RDDPG_vel=logs/br_v_true_8s/checkpoints/br_selected.pt \
  --br plainTD3=logs/br_s1_td31q_v/checkpoints/br_selected.pt \
  --out eval_results/velocity_vs_td3.csv > eval_v8.out 2>&1
log "500ep 평가 완료"
