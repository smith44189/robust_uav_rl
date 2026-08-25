#!/bin/bash
# run_pipeline.sh(스윕→BR→최강선택)가 끝나면 최종 매트릭스를 실행한다.
# 정책 축: (a)obs / (b)true / (c)both / DR-TD3 / plain TD3 × seed 1~5
#         + 축약 대조군 DR-TD3(단일Q) / plain TD3(단일Q) × seed 1~3
# 공격 축: clean / random / drift_covert(0.1) / drift(1.0) / worst-case(BR)
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4

# 1) 파이프라인 완료 대기 (최강 BR 선택까지)
while pgrep -f "run_pipeline.sh" > /dev/null; do sleep 120; done
echo "[final] 파이프라인 완료 $(date +'%m-%d %H:%M')"

# 2) 준비된 정책만 수집 (selected.pt + br_selected.pt 둘 다 있는 것)
args=""; ok=0; miss=""
add () {   # $1=run 이름, $2=표에 쓸 라벨
  if [ -f logs/$1/checkpoints/selected.pt ] && [ -f logs/br_$1/checkpoints/br_selected.pt ]; then
    args="$args --policy $2=logs/$1/checkpoints/selected.pt --br $2=logs/br_$1/checkpoints/br_selected.pt"
    ok=$((ok+1))
  else
    miss="$miss $1"
  fi
}
for s in 1 2 3 4 5; do
  for m in obs true both dr td3; do add "s${s}_${m}" "s${s}_${m}"; done
done
for s in 1 2 3; do
  add "s${s}_dr1q"  "s${s}_dr1q"      # DR-TD3, 단일 Q (축약 대조군)
  add "s${s}_td31q" "s${s}_td31q"     # plain TD3, 단일 Q
done
echo "[final] 정책 $ok개 준비됨"
[ -n "$miss" ] && echo "[final] 누락(제외):$miss"

# 3) 최종 매트릭스
python -u eval/evaluation_matrix.py --zeta 10000 --episodes 200 --drift_rate 1.0 --seed 0 \
  $args --out eval_results/phase2_matrix_n5.csv
echo "[final] 매트릭스 완료 $(date +'%m-%d %H:%M')"
