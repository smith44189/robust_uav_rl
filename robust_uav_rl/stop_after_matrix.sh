#!/bin/bash
cd /home/user/Minsuk/robust_uav_rl
# 매트릭스 CSV가 생기고 매트릭스 프로세스가 사라지면 뒤 단계를 끊는다.
while true; do
  if [ -f eval_results/scratch.csv ] && ! pgrep -f "^python -u eval/evaluation_matrix" > /dev/null; then
    pkill -f "^/bin/bash ./run_w_eval.sh"
    pkill -f "^python -u eval/mu_profile.py"
    echo "[stop] 매트릭스 완료 → μ프로파일 단계 생략 $(date +'%m-%d %H:%M')"
    break
  fi
  sleep 30
done
