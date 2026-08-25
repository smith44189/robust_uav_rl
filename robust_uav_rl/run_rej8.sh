#!/bin/bash
# 8 seed 전체의 거부율 — "몇 개가 기제를 배우는가"가 이 방법의 신뢰성이다.
# ★스윕(selected.pt) 완료를 기다리지 않고 final 체크포인트로 먼저 잰다.
#   거부율은 체크포인트 선택 기준(추락률)과 독립적인 능력이므로, final로도
#   "배웠는가"는 판정된다. 최종 표는 스윕 후 selected.pt로 다시 낸다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3
log(){ echo "[rej8] $1 $(date +'%m-%d %H:%M')"; }
P=""
for i in 1 2 3; do
  P="$P --policy s$i=logs/dr_rddpg_s$i/checkpoints/selected.pt"
done
for i in 4 5 6 7 8; do
  P="$P --policy s${i}f=logs/dr_rddpg_s$i/checkpoints/rddpg_asym_final.pt"
done
P="$P --policy TD3=logs/f_td3_s3/checkpoints/selected.pt"
# 램프 0.5 m/s = s3의 최적 구간. 여기서 거부하지 못하면 기제 미학습이다.
log "거부율 측정 (램프 0.5 m/s, 방향 (1,1,-1), 40ep)"
python -u eval/mu_sweep.py --zeta 1000 --episode_len 20 --episodes 40 \
  --corner 1 1 -1 --scales 0.0 0.5 1.0 --ramp_rate 0.5 $P > rej8_r05.out 2>&1
log "거부율 측정 (램프 1.0 m/s)"
python -u eval/mu_sweep.py --zeta 1000 --episode_len 20 --episodes 40 \
  --corner 1 1 -1 --scales 0.0 0.5 1.0 --ramp_rate 1.0 $P > rej8_r10.out 2>&1
log "요약"
python - <<'PY'
import re, os
D={}
for f,tag in (("rej8_r05.out","0.5"),("rej8_r10.out","1.0")):
    if not os.path.exists(f): continue
    for blk in open(f).read().split("=== ")[1:]:
        nm=blk.split(" (")[0].strip()
        m=re.search(r"^\s+1\.00\s+\S+\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)%",
                    blk, re.M)
        if m: D.setdefault(nm,{})[tag]=tuple(float(m.group(i)) for i in (2,3,1,5,7))
print(f"\n{'='*84}")
print(f"  {'정책':<8}" + "".join(f"{'거부율@'+t:>12}{'상한':>8}" for t in ("0.5","1.0"))
      + f"{'총비용@1.0':>12}{'추락%':>8}   판정")
print(f"{'='*84}")
for nm in sorted(D, key=lambda x:(x=='TD3', x)):
    d=D[nm]
    r05 = d.get("0.5"); r10 = d.get("1.0")
    best = max([x[0] for x in (r05,r10) if x] or [0])
    cap  = max([x[1] for x in (r05,r10) if x] or [1])
    v = "학습 ✅" if best >= 0.45 else ("오학습 ❌" if best < 0.15 else "부분 ⚠️")
    row=f"  {nm:<8}"
    for t in ("0.5","1.0"):
        row += (f"{d[t][0]:>12.3f}{d[t][1]:>8.3f}" if t in d else f"{'—':>12}{'—':>8}")
    row += f"{r10[3] if r10 else float('nan'):>12.0f}{r10[4] if r10 else float('nan'):>7.1f}%"
    print(row + f"   {v}  (활용 {best/cap*100:.0f}%)")
PY
