#!/bin/bash
# RDDPG+DR seed 4~8 — s3의 성공이 우연인지 재현 가능한지 성공률로 판정.
# TD3+DR은 추가하지 않는다 (s1~s3에서 DR이 TD3에 아무 효과가 없음을 확인).
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
log(){ echo "[dr2] $1 $(date +'%m-%d %H:%M')"; }
RC="--critic true --adv_action_mode velocity --eta 2 --zeta 1000 --twin_reduce none \
--critic_loss mse --lr_adv 1e-4 --episode_len 20 --max_steps 2000000 \
--max_episodes 300000 --save_freq 50000 --warmup_steps 25000 --actor_delay 0 \
--dr_corner_prob 0.3"
log "RDDPG+DR seed 4~8 학습 시작"
for S in 4 5 6 7 8; do
  nohup python -u train_phase2.py $RC --seed $S --run_name dr_rddpg_s$S \
    > logs_dr_rddpg_s$S.out 2>&1 &
done
wait
log "학습 완료 — 스윕"
python -u eval/select_checkpoint.py \
  --run logs/dr_rddpg_s4 logs/dr_rddpg_s5 logs/dr_rddpg_s6 logs/dr_rddpg_s7 logs/dr_rddpg_s8 \
  --zeta 1000 --episode_len 20 --episodes 30 --seed 7 --link \
  --min_alt_ratio 0.5 > sel_dr2.out 2>&1
sed -n '/모델별 최선/,$p' sel_dr2.out
log "스윕 완료"
python -u eval/evaluation_matrix.py --zeta 1000 --episode_len 20 \
  --episodes 500 --corner_episodes 40 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 \
  --policy RDDPG_DR_s4=logs/dr_rddpg_s4/checkpoints/selected.pt \
  --policy RDDPG_DR_s5=logs/dr_rddpg_s5/checkpoints/selected.pt \
  --policy RDDPG_DR_s6=logs/dr_rddpg_s6/checkpoints/selected.pt \
  --policy RDDPG_DR_s7=logs/dr_rddpg_s7/checkpoints/selected.pt \
  --policy RDDPG_DR_s8=logs/dr_rddpg_s8/checkpoints/selected.pt \
  --out eval_results/dr2.csv > eval_dr2.out 2>&1
log "매트릭스 완료 — 전체 종료"
