#!/bin/bash
# 6000ep 학습 완료 → 스윕 → BR 학습·선택 → 500ep 매트릭스 (기만 상자별로 따로)
#
# 상자를 두 크기로 나눠 "외란이 작을수록 RDDPG가 유리해지는가"를 본다.
#   q05_*  : [±0.5,  ±0.5,  ±0.15 ]  최대 ‖μ‖ 0.723
#   q025_* : [±0.25, ±0.25, ±0.075]  최대 ‖μ‖ 0.362
# ★모든 단계에서 상자를 피해자 학습 때와 일치시켜야 한다 — 공격자에게만 넓은
#   상자를 주면 worst-case가 과대평가되고, 좁게 주면 과소평가된다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
log(){ echo "[full] $1 $(date +'%m-%d %H:%M')"; }

while ps -eo cmd | grep -q "[p]ython -u train_phase2"; do sleep 120; done
log "학습 완료"

# 1) 체크포인트 선택 (선택 seed 7 ≠ 최종 평가 seed 0)
python -u eval/select_checkpoint.py --run logs/q05_true logs/q05_td3 \
  --zeta 10000 --episodes 20 --seed 7 --link --mu_max_xy 0.5 --mu_max_z 0.15 \
  > sel_q05.out 2>&1
python -u eval/select_checkpoint.py --run logs/q025_true logs/q025_td3 \
  --zeta 10000 --episodes 20 --seed 7 --link --mu_max_xy 0.25 --mu_max_z 0.075 \
  > sel_q025.out 2>&1
sed -n '/모델별 최선/,$p' sel_q05.out
sed -n '/모델별 최선/,$p' sel_q025.out
log "스윕 완료"

# 2) BR 공격자 4개 — 네 피해자에게 동일 예산(1500ep)
for m in q05_true q05_td3; do
  nohup python -u train_best_response.py --victim logs/$m/checkpoints/selected.pt \
    --zeta 10000 --run_name br_$m --seed 0 --max_episodes 1500 \
    --mu_max_xy 0.5 --mu_max_z 0.15 > logs_br_$m.out 2>&1 &
done
for m in q025_true q025_td3; do
  nohup python -u train_best_response.py --victim logs/$m/checkpoints/selected.pt \
    --zeta 10000 --run_name br_$m --seed 0 --max_episodes 1500 \
    --mu_max_xy 0.25 --mu_max_z 0.075 > logs_br_$m.out 2>&1 &
done
wait
log "BR 학습 완료"

# 3) 최강 BR 선택 (학습 중 5ep 평가는 잡음이 커서 40ep로 재평가)
for m in q05_true q05_td3; do
  python -u eval/select_br.py --victim logs/$m/checkpoints/selected.pt \
    --br_dir logs/br_$m/checkpoints --zeta 10000 --episodes 40 --link \
    --mu_max_xy 0.5 --mu_max_z 0.15 > selbr_$m.out 2>&1
done
for m in q025_true q025_td3; do
  python -u eval/select_br.py --victim logs/$m/checkpoints/selected.pt \
    --br_dir logs/br_$m/checkpoints --zeta 10000 --episodes 40 --link \
    --mu_max_xy 0.25 --mu_max_z 0.075 > selbr_$m.out 2>&1
done
log "BR 선택 완료"

# 4) 500ep 매트릭스 (논문 Section 6.1과 같은 평가 횟수)
#    공격 5종: clean / random / drift_covert(0.1) / drift(1.0) / worst-case(BR)
python -u eval/evaluation_matrix.py --zeta 10000 --episodes 500 --drift_rate 1.0 --seed 0 \
  --mu_max_xy 0.5 --mu_max_z 0.15 \
  --policy RDDPG_b=logs/q05_true/checkpoints/selected.pt \
  --policy plainTD3=logs/q05_td3/checkpoints/selected.pt \
  --br RDDPG_b=logs/br_q05_true/checkpoints/br_selected.pt \
  --br plainTD3=logs/br_q05_td3/checkpoints/br_selected.pt \
  --out eval_results/box05.csv > eval_box05.out 2>&1
log "상자 0.723 평가 완료"

python -u eval/evaluation_matrix.py --zeta 10000 --episodes 500 --drift_rate 1.0 --seed 0 \
  --mu_max_xy 0.25 --mu_max_z 0.075 \
  --policy RDDPG_b=logs/q025_true/checkpoints/selected.pt \
  --policy plainTD3=logs/q025_td3/checkpoints/selected.pt \
  --br RDDPG_b=logs/br_q025_true/checkpoints/br_selected.pt \
  --br plainTD3=logs/br_q025_td3/checkpoints/br_selected.pt \
  --out eval_results/box025.csv > eval_box025.out 2>&1
log "상자 0.362 평가 완료 — 전체 종료"
