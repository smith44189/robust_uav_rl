#!/bin/bash
# η=0 정책 5개의 최종 평가 매트릭스. 2026-08-26.
# 기존 eval_results/final_z1k.csv(RDDPG η=2 · TD3, 각 5 seed)와 완전히 같은
# 프로토콜을 쓴다 — 500ep, 보고 블록 9, 모서리 선택 블록 7×40ep, drift 1.0.
# 그래야 재평가 없이 한 표에 합칠 수 있다.
#
# 평가 지표는 전부 η와 무관하다: env 의 _last_c_user 는 cp+cv+cro+ctr 이고
# η²‖μ‖² 를 포함하지 않는다(jamming_drone_env.py 179행). 따라서 η=0 결과를
# 기존 표에 재조정 없이 넣을 수 있다.
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
export PYTHONUTF8=1

ARGS=""
for S in 1 2 3 4 5; do
  ARGS="$ARGS --policy eta0_s$S=logs/eta0_s$S/checkpoints/selected.pt"
done

echo "[eval] 시작 $(date +'%m-%d %H:%M')"
python -u eval/evaluation_matrix.py --zeta 1000 --episode_len 20 \
  --episodes 500 --corner_episodes 40 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 \
  $ARGS \
  --out eval_results/eta0.csv
echo "[eval] 완료 $(date +'%m-%d %H:%M')"
