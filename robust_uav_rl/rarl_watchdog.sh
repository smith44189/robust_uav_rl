#!/usr/bin/env bash
# RARL 감시견 — 발산한 seed 를 골라 중단한다.
#
# ■ 왜 중단하나
#   발산하면 그 뒤 체크포인트는 쓸 수 없다. 그런데 2M 까지 계속 돌면 코어를
#   붙들고 있어 다음 단계(격자·BR)가 밀린다. 발산 이전 체크포인트는 남으므로
#   중단해도 select_checkpoint 가 쓸 것은 그대로다.
#
# ■ 판정 기준 — 정상 런은 1e5~1e6 범위다 (box_rddpg 1.2e5~8.8e5 실측).
#   critic loss 중앙값 > 1e9 가 **연속 2회** 관측되면 발산으로 본다.
#   1회로 판정하지 않는 이유: 단발 튐이 실제로 있다(druni_s3 최대 4.3e7).
cd "$(cd "$(dirname "$0")" && pwd)"
export PYTHONUTF8=1
PY=/c/Users/user/anaconda3/envs/uav/python.exe
LOG=rarl_watch.log
declare -A STRIKE
for S in 1 2 3 4 5; do STRIKE[$S]=0; done
echo "[watch] 시작 $(date +'%m-%d %H:%M')" >> $LOG

while true; do
  ALIVE=$(powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*long5_rarl*' }).Count" 2>/dev/null | tr -d '\r ')
  [ -z "$ALIVE" ] && ALIVE=0
  if [ "$ALIVE" -eq 0 ]; then echo "[watch] RARL 프로세스 없음 — 감시 종료 $(date +'%H:%M')" >> $LOG; break; fi

  STAT=$($PY - <<'PYEOF' 2>/dev/null
import csv,numpy as np,glob,os
for d in sorted(glob.glob("logs/long5_rarl_s*")):
    s=os.path.basename(d)[-1]; f=os.path.join(d,"train_log.csv")
    if not os.path.exists(f): print(s,"nan",0); continue
    cl=[float(r["mean_critic_loss"]) for r in csv.DictReader(open(f,encoding="utf-8"))
        if r.get("mean_critic_loss") not in (None,"","nan")]
    st=[float(r["n_steps"]) for r in csv.DictReader(open(f,encoding="utf-8"))]
    if not cl: print(s,"nan",0); continue
    print(s,"%.3e"%float(np.median(cl[-30:])),int(sum(st)))
PYEOF
)
  echo "[watch] $(date +'%H:%M')  $(echo "$STAT" | tr '\n' ' ')" >> $LOG
  while read -r S CL ST; do
    [ -z "$S" ] && continue
    BIG=$($PY -c "import sys;print(1 if (sys.argv[1]!='nan' and float(sys.argv[1])>1e9) else 0)" "$CL")
    if [ "$BIG" = "1" ]; then
      STRIKE[$S]=$(( ${STRIKE[$S]} + 1 ))
      echo "[watch]   s$S 발산 의심 (${STRIKE[$S]}/2)  critic=$CL  step=$ST" >> $LOG
      if [ ${STRIKE[$S]} -ge 2 ]; then
        echo "[watch]   ★s$S 중단 — critic=$CL, step=$ST 까지의 체크포인트는 보존" >> $LOG
        powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*long5_rarl_s$S*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" >/dev/null 2>&1
        STRIKE[$S]=0
      fi
    else
      STRIKE[$S]=0
    fi
  done <<< "$STAT"
  sleep 600
done
