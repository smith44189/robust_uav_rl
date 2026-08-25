#!/bin/bash
# 램프 속도 스윕 — 두 가지를 한 실험으로 답한다.
#   (1) instant의 92.5% 추락이 "정보 부재" 탓인가 "충격" 탓인가
#       → 3.0 m/s는 충격이 더 큰데 추락이 없으면 충격 가설 기각
#   (2) 공격자의 최적 램프 속도는 얼마인가 (느리면 은밀하지만 손상도 작다)
# 그리고 세 seed를 함께 재서 "성공/실패가 이 기제 학습으로 갈리는가"를 본다.
#   s3 성공 / s1 추종비용 좋지만 추락 41.6% / s2 실패
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3
log(){ echo "[ramp] $1 $(date +'%m-%d %H:%M')"; }
P="--policy RDDPG_DR_s3=logs/dr_rddpg_s3/checkpoints/selected.pt \
--policy RDDPG_DR_s2=logs/dr_rddpg_s2/checkpoints/selected.pt \
--policy RDDPG_DR_s1=logs/dr_rddpg_s1/checkpoints/selected.pt \
--policy TD3_s3=logs/f_td3_s3/checkpoints/selected.pt"
C="--corner 1 1 -1 --scales 0.0 0.5 1.0 --episodes 40 --zeta 1000 --episode_len 20"
for R in 0.1 0.3 0.5 1.0 3.0; do
  log "램프 $R m/s"
  python -u eval/mu_sweep.py $C --ramp_rate $R $P > ramp_$R.out 2>&1
done
log "instant (불연속)"
python -u eval/mu_sweep.py $C --instant $P > ramp_instant.out 2>&1
log "완료 — 요약"
python - <<'PY'
import re, glob, os
rows={}
for f in ["ramp_0.1.out","ramp_0.3.out","ramp_0.5.out","ramp_1.0.out",
          "ramp_3.0.out","ramp_instant.out"]:
    if not os.path.exists(f): continue
    rate=f.replace("ramp_","").replace(".out","")
    txt=open(f).read()
    # "=== 이름 (kind)  방향 ..." 블록별로 파싱
    for blk in txt.split("=== ")[1:]:
        name=blk.split(" (")[0].strip()
        m=re.search(r"자유 적합 기울기 ([-\d.]+), 절편 ([+\-\d.]+)", blk)
        # 배율 1.00 행의 추락률
        c=re.search(r"^\s+1\.00\s+\S+\s+(\S+)\s+\S+\s+(\S+)\s+(\S+)%", blk, re.M)
        if m and c:
            rows.setdefault(name,{})[rate]=(float(m.group(1)), float(m.group(2)),
                                            float(c.group(1)), float(c.group(3)))
order=["0.1","0.3","0.5","1.0","3.0","instant"]
print(f"\n{'='*96}")
print("기울기 (낮을수록 거부 강함) / bias@최대μ / 추락%@최대μ")
print(f"{'='*96}")
for name,d in rows.items():
    print(f"\n[{name}]")
    print(f"  {'램프[m/s]':<12}" + "".join(f"{r:>12}" for r in order))
    for lbl,idx in (("기울기",0),("bias",2),("추락%",3)):
        print(f"  {lbl:<12}" + "".join(
            f"{d[r][idx]:>12.3f}" if r in d else f"{'—':>12}" for r in order))
PY
