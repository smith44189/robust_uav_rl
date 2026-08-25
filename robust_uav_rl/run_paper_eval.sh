#!/bin/bash
# p_true(RDDPG-b) / p_td3(plain TD3) 학습 완료 → 스윕 → BR → 500ep 논문형식 평가
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=6
BOX="--mu_max_xy 0.5 --mu_max_z 0.15"

while ps -eo cmd | grep -q "[p]ython -u train_phase2"; do sleep 60; done
echo "[eval] 학습 완료 $(date +%H:%M)"

# 1) 체크포인트 선택 (후보 4~5개뿐이라 빠름)
python -u eval/select_checkpoint.py --run logs/p_true logs/p_td3 \
  --zeta 10000 --episodes 20 --seed 7 --link > sel_paper.out 2>&1
sed -n '/★ 모델별 최선/,$p' sel_paper.out
echo "[eval] 스윕 완료 $(date +%H:%M)"

# 2) BR 공격자 (worst-case 열용)
for m in p_true p_td3; do
  nohup python -u train_best_response.py --victim logs/$m/checkpoints/selected.pt \
    --zeta 10000 --run_name br_$m --seed 0 --max_episodes 1000 > logs_br_$m.out 2>&1 &
done
wait
for m in p_true p_td3; do
  python -u eval/select_br.py --victim logs/$m/checkpoints/selected.pt \
    --br_dir logs/br_$m/checkpoints --zeta 10000 --episodes 40 --link > selbr_$m.out 2>&1
done
echo "[eval] BR 완료 $(date +%H:%M)"

# 3) 500 에피소드 평가 (논문 Section 6.1과 동일한 횟수)
python -u eval/evaluation_matrix.py --zeta 10000 --episodes 500 --drift_rate 1.0 --seed 0 $BOX \
  --policy RDDPG_b=logs/p_true/checkpoints/selected.pt \
  --policy plainTD3=logs/p_td3/checkpoints/selected.pt \
  --br RDDPG_b=logs/br_p_true/checkpoints/br_selected.pt \
  --br plainTD3=logs/br_p_td3/checkpoints/br_selected.pt \
  --out eval_results/paper_style.csv
echo "[eval] 완료 $(date +%H:%M)"
