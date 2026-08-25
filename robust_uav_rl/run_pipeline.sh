#!/bin/bash
# 학습이 끝난 그룹부터 순차적으로 스윕→BR→최강선택을 진행한다.
# (전부 끝나기를 기다리지 않고 먼저 끝난 것부터 처리해 전체 시간을 줄인다)
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3

wait_done () {   # $1 = run 이름. final 체크포인트가 생기면 반환
  local r=$1
  while ! ls logs/$r/checkpoints/*final*.pt >/dev/null 2>&1; do sleep 60; done
}

ALL="s1_dr1q s2_dr1q s3_dr1q s1_td31q s2_td31q s3_td31q \
     s4_obs s4_true s4_both s4_dr s4_td3 s5_obs s5_true s5_both s5_dr s5_td3"

for r in $ALL; do wait_done $r; done
echo "[pipeline] 16개 학습 완료 — 스윕 시작 $(date +%H:%M)"

runs=""; for r in $ALL; do runs="$runs logs/$r"; done
python -u eval/select_checkpoint.py --run $runs --zeta 10000 --episodes 20 --seed 7 --link \
  > select_seeds3.out 2>&1
echo "[pipeline] 스윕 완료 $(date +%H:%M)"

# BR 공격자 학습 (8개씩 두 묶음으로 나눠 경합 완화)
i=0; batch=""
for r in $ALL; do
  batch="$batch $r"; i=$((i+1))
  if [ $((i % 8)) -eq 0 ]; then
    for b in $batch; do
      nohup python -u train_best_response.py --victim logs/$b/checkpoints/selected.pt \
        --zeta 10000 --run_name br_$b --seed 0 > logs_br_$b.out 2>&1 &
    done
    wait; batch=""
    echo "[pipeline] BR 묶음 완료 $(date +%H:%M)"
  fi
done
if [ -n "$batch" ]; then
  for b in $batch; do
    nohup python -u train_best_response.py --victim logs/$b/checkpoints/selected.pt \
      --zeta 10000 --run_name br_$b --seed 0 > logs_br_$b.out 2>&1 &
  done
  wait
fi
echo "[pipeline] BR 학습 완료 $(date +%H:%M)"

# 최강 BR 선택
for r in $ALL; do
  nohup python -u eval/select_br.py --victim logs/$r/checkpoints/selected.pt \
    --br_dir logs/br_$r/checkpoints --zeta 10000 --episodes 40 --link > selbr_$r.out 2>&1 &
done
wait
echo "[pipeline] 최강 BR 선택 완료 $(date +%H:%M)"
