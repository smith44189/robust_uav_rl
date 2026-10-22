#!/usr/bin/env bash
# RARL 완료 → 건전성 검사 → 체크포인트 선택 → 20정책 최종 격자 → BR
#
# ■ 게이트: RARL 이 '발산' 이면 멈춘다 (기준: 최종 critic loss > 1e9).
#   발산은 배제 사유이지만, 5개 전부 발산하면 팔 자체가 성립 안 하므로 사람이 봐야 한다.
cd "$(cd "$(dirname "$0")" && pwd)"
export PYTHONUTF8=1
PY=/c/Users/user/anaconda3/envs/uav/python.exe
log(){ echo "[chain] $1 $(date +'%m-%d %H:%M')"; }

log "RARL 완료 대기…"
# 완료 문구가 뜨거나, 감시견이 발산 seed 를 죽여 프로세스가 다 사라지면 진행한다.
while true; do
  grep -q "\[rarl\] 완료" rarl_master.out 2>/dev/null && break
  N=$(powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*long5_rarl*' }).Count" 2>/dev/null | tr -d ' ')
  [ -z "$N" ] && N=0
  if [ "$N" -eq 0 ]; then log "RARL 프로세스 소멸 — 진행"; break; fi
  sleep 180
done
log "RARL 완료"

# ── 1) 건전성 검사 ───────────────────────────────────────────────
log "발산 검사"
OMP_NUM_THREADS=2 $PY -u - <<'PYEOF' > chain_health.out 2>&1
import csv,numpy as np,glob,os,json
bad=[];ok=[]
for d in sorted(glob.glob("logs/long5_rarl_s*")):
    f=os.path.join(d,"train_log.csv")
    if not os.path.exists(f): bad.append((os.path.basename(d),"로그없음")); continue
    cl=[float(r["mean_critic_loss"]) for r in csv.DictReader(open(f,encoding="utf-8"))
        if r.get("mean_critic_loss") not in (None,"","nan")]
    if not cl: bad.append((os.path.basename(d),"빈 로그")); continue
    last=float(np.median(cl[-30:]))
    (bad if last>1e9 else ok).append((os.path.basename(d),"%.2e"%last))
print("정상:",ok); print("발산:",bad)
json.dump({"ok":[a for a,_ in ok],"bad":[a for a,_ in bad]},open("chain_health.json","w"))
PYEOF
cat chain_health.out
NOK=$($PY -c "import json;print(len(json.load(open('chain_health.json'))['ok']))")
log "정상 seed $NOK/5"
if [ "$NOK" -eq 0 ]; then log "✘ RARL 전부 발산 — 중단. 사람이 확인할 것"; exit 1; fi

# ── 2) RARL 체크포인트 선택 (다른 팔과 완전히 같은 기준) ──────────
log "RARL 체크포인트 선택"
OMP_NUM_THREADS=8 $PY -u eval/select_checkpoint.py \
  --run logs/long5_rarl_s1 logs/long5_rarl_s2 logs/long5_rarl_s3 \
        logs/long5_rarl_s4 logs/long5_rarl_s5 \
  --zeta 28000 --episode_len 20 --episodes 25 --seed 7 --link --min_alt_ratio 0.5 \
  --target_xy_range 6 --target_z_range 1 3 --fail_radius 14 \
  --mu_max_xy 1.0 --mu_max_z 0.3 > sel_rarl.out 2>&1
sed -n '/모델별 최선/,$p' sel_rarl.out | grep -vE "^=|주의"

log "TD3 seed 2~5 체크포인트 선택"
OMP_NUM_THREADS=8 $PY -u eval/select_checkpoint.py \
  --run logs/long5_td3_s2 logs/long5_td3_s3 logs/long5_td3_s4 logs/long5_td3_s5 \
  --zeta 28000 --episode_len 20 --episodes 25 --seed 7 --link --min_alt_ratio 0.5 \
  --target_xy_range 6 --target_z_range 1 3 --fail_radius 14 \
  --mu_max_xy 1.0 --mu_max_z 0.3 > sel_td3s.out 2>&1
sed -n '/모델별 최선/,$p' sel_td3s.out | grep -vE "^=|주의"

# ── 3) 20정책 최종 격자 (★피해자 측 비교★) ───────────────────────
log "최종 격자 — 4팔 × 5 seed, 5프로세스 분할"
G="--episodes 15 --rates 0.05 0.105 0.15 0.2 0.3 1.0 --seed 9"
L=logs
export OMP_NUM_THREADS=4
$PY -u eval/attack_grid.py $G \
  --policy "TD3 s1=$L/long5_td3/checkpoints/selected.pt" \
  --policy "TD3 s2=$L/long5_td3_s2/checkpoints/selected.pt" \
  --policy "TD3 s3=$L/long5_td3_s3/checkpoints/selected.pt" \
  --policy "TD3 s4=$L/long5_td3_s4/checkpoints/selected.pt" \
  --policy "TD3 s5=$L/long5_td3_s5/checkpoints/selected.pt" > gf_td3.out 2>&1 &
$PY -u eval/attack_grid.py $G \
  --policy "RARL s1=$L/long5_rarl_s1/checkpoints/selected.pt" \
  --policy "RARL s2=$L/long5_rarl_s2/checkpoints/selected.pt" \
  --policy "RARL s3=$L/long5_rarl_s3/checkpoints/selected.pt" \
  --policy "RARL s4=$L/long5_rarl_s4/checkpoints/selected.pt" \
  --policy "RARL s5=$L/long5_rarl_s5/checkpoints/selected.pt" > gf_rarl.out 2>&1 &
$PY -u eval/attack_grid.py $G \
  --policy "RDDPG s1=$L/long5_box_rddpg/checkpoints/selected.pt" \
  --policy "RDDPG s3=$L/long5_box_rddpg_s3/checkpoints/selected.pt" \
  --policy "RDDPG s5=$L/long5_box_rddpg_s5/checkpoints/selected.pt" > gf_rddpg.out 2>&1 &
$PY -u eval/attack_grid.py $G \
  --policy "균등DR s1=$L/long5_druni_s1/checkpoints/selected.pt" \
  --policy "균등DR s2=$L/long5_druni_s2/checkpoints/selected.pt" \
  --policy "균등DR s3=$L/long5_druni_s3/checkpoints/selected.pt" > gf_dr_a.out 2>&1 &
$PY -u eval/attack_grid.py $G \
  --policy "균등DR s4=$L/long5_druni_s4/checkpoints/selected.pt" \
  --policy "균등DR s5=$L/long5_druni_s5/checkpoints/selected.pt" > gf_dr_b.out 2>&1 &
wait
log "격자 완료"

# ── 4) BR — 피해자마다 전용 공격자, ★같은 예산★ ──────────────────
#   공정성 규칙(Phase 2 평가설계 §89): 모든 비교 정책에 같은 BR 예산.
#   objective=track (순수 추종 손상 = 실제 위협). 팔당 대표 2 seed.
log "BR 학습 — 8 피해자 × 600k 스텝, 4개씩 2회차"
BRC="--objective track --zeta 28000 --episode_len 20 --max_steps 600000 \
--max_episodes 300000 --save_freq 100000 --warmup_steps 25000 --adv_action_mode velocity \
--eta 2 --mu_max_xy 1.0 --mu_max_z 0.3 \
--target_xy_range 6 --target_z_range 1 3 --fail_radius 14"
export OMP_NUM_THREADS=5
run_br(){ $PY -u train_best_response.py --victim "logs/$1/checkpoints/selected.pt" \
    $BRC --seed 0 --run_name "brf_$2" > "logs_brf_$2.out" 2>&1 & }
for pair in "long5_td3:td3_s1" "long5_rarl_s1:rarl_s1" "long5_box_rddpg:rddpg_s1" "long5_druni_s4:dr_s4"; do
  run_br "${pair%%:*}" "${pair#*:}"
done
wait
log "BR 1회차 완료"
for pair in "long5_td3_s2:td3_s2" "long5_rarl_s2:rarl_s2" "long5_box_rddpg_s5:rddpg_s5" "long5_druni_s5:dr_s5"; do
  run_br "${pair%%:*}" "${pair#*:}"
done
wait
log "BR 2회차 완료 — 다음: eval/select_br.py 로 최강 공격자 선택 후 피해자 측 비교"
