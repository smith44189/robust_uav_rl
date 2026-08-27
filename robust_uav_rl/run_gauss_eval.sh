#!/bin/bash
# gauss_s1~5 평가 재실행 — 2026-08-27.
# 1차 시도는 select_checkpoint.py 의 load_user_policy 가 확률적 적대자를 감지하지
# 못해 shape mismatch 로 실패했다(학습 자체는 온전, 체크포인트 41개씩 정상).
# RDDPGAsym 을 생성하는 평가 파일 5개 전부에 감지를 넣고 재실행한다.
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
export PYTHONUTF8=1
log(){ echo "[geval] $1 $(date +'%m-%d %H:%M')"; }

log "체크포인트 선택 (블록 7, 이륙 필터)"
python -u eval/select_checkpoint.py \
  --run logs/gauss_s1 logs/gauss_s2 logs/gauss_s3 logs/gauss_s4 logs/gauss_s5 \
  --zeta 1000 --episode_len 20 --episodes 30 --seed 7 --link --min_alt_ratio 0.5 \
  > sel_gauss.out 2>&1
sed -n '/모델별 최선/,$p' sel_gauss.out

DIR=""; MAT=""
for S in 1 2 3 4 5; do
  P=logs/gauss_s$S/checkpoints/selected.pt
  [ -f "$P" ] && DIR="$DIR --policy gauss_s$S=$P" && MAT="$MAT --policy gauss_s$S=$P"
done
if [ -z "$MAT" ]; then log "★선택된 체크포인트 없음 — 중단"; exit 1; fi

log "방향 집중도 측정 (기준선 f_rddpg 0.710, 완전균등 0.125)"
python -u eval/mu_direction.py --episode_len 20 --zeta 1000 --episodes 40 --seed 7 \
  $DIR \
  --policy RDDPG_s1=logs/f_rddpg_s1/checkpoints/selected.pt \
  --policy RDDPG_s3=logs/f_rddpg_s3/checkpoints/selected.pt \
  > dir_gauss.out 2>&1
sed -n '/모서리 분포/,$p' dir_gauss.out

log "성능 매트릭스 (500ep, 보고 블록 9 — 기존 표와 동일 프로토콜)"
python -u eval/evaluation_matrix.py --zeta 1000 --episode_len 20 \
  --episodes 500 --corner_episodes 40 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 $MAT \
  --out eval_results/gauss.csv > eval_gauss.out 2>&1
log "완료"
