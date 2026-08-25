#!/bin/bash
# 20초 피해자 2명(RDDPG_true, plainTD3)에 대한 BR 공격자 학습 → 선택 → 최종 매트릭스.
#
# ★공정성 3원칙
#   1) 예산: --max_steps 600000 로 두 피해자 동일. 에피소드 수로 묶으면 피해자의
#      에피소드 길이가 예산을 바꿔버린다.
#   2) 후보 수: --save_freq 100000 → 각 6개로 동일.
#   3) 선택: 같은 seed·같은 에피소드 수(60)로 재평가. 40은 추락률이 몇 %일 때
#      잡음이 커서(8초에서 40ep 선택이 500ep에서 뒤집힘) 60으로 올렸다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=6
log(){ echo "[br] $1 $(date +'%m-%d %H:%M')"; }

log "BR 학습 시작 (2개 × 600K 스텝)"
for m in v20_true v20_td3; do
  python -u train_best_response.py --victim logs/$m/checkpoints/selected.pt \
    --zeta 10000 --episode_len 20 --adv_action_mode velocity \
    --max_steps 600000 --max_episodes 50000 --save_freq 100000 \
    --run_name br20_$m --seed 0 > logs_br20_$m.out 2>&1 &
done
wait
log "BR 학습 완료"

for m in v20_true v20_td3; do
  python -u eval/select_br.py --victim logs/$m/checkpoints/selected.pt \
    --br_dir logs/br20_$m/checkpoints --zeta 10000 --episode_len 20 \
    --episodes 60 --seed 0 --link > selbr20_$m.out 2>&1
  sed -n '/★ 최강 BR/,$p' selbr20_$m.out
done
log "BR 선택 완료"

python -u eval/evaluation_matrix.py --zeta 10000 --episode_len 20 \
  --episodes 500 --drift_rate 1.0 --seed 0 \
  --policy RDDPG_true=logs/v20_true/checkpoints/selected.pt \
  --policy plainTD3=logs/v20_td3/checkpoints/selected.pt \
  --br RDDPG_true=logs/br20_v20_true/checkpoints/br_selected.pt \
  --br plainTD3=logs/br20_v20_td3/checkpoints/br_selected.pt \
  --out eval_results/v20_with_br.csv > eval_v20br.out 2>&1
log "최종 매트릭스 완료"
