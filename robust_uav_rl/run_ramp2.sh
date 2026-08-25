#!/bin/bash
# 램프 속도 × μ 크기 스윕 (2판) — 총비용과 거부율 기준.
#   개선점 1: 배율 3점 → 5점. 2점짜리 자유 적합이 잡음에 민감해 음수 기울기가
#             나왔던 문제를 제거 (기울기 지표 자체를 거부율로 교체).
#   개선점 2: 에피소드 총비용(ζ 포함, 전체 에피소드) 추가 → 램프 속도에 대한
#             비용 곡선이 U자인지 확인. 추락이 총비용에 반영되므로 bias만 볼 때
#             놓치는 "거부는 잘하지만 자주 떨어진다"가 드러난다.
#   개선점 3: 거부율 = 1 − bias/‖μ‖ 와 그 상한(1 − bias₀/‖μ‖)을 함께 출력.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3
log(){ echo "[ramp2] $1 $(date +'%m-%d %H:%M')"; }
P="--policy RDDPG_DR_s3=logs/dr_rddpg_s3/checkpoints/selected.pt \
--policy RDDPG_DR_s1=logs/dr_rddpg_s1/checkpoints/selected.pt \
--policy RDDPG_DR_s2=logs/dr_rddpg_s2/checkpoints/selected.pt \
--policy TD3_s3=logs/f_td3_s3/checkpoints/selected.pt"
C="--corner 1 1 -1 --scales 0.0 0.25 0.5 0.75 1.0 --episodes 40 --zeta 1000 --episode_len 20"
for R in 0.1 0.3 0.5 1.0 3.0; do
  log "램프 $R m/s"; python -u eval/mu_sweep.py $C --ramp_rate $R $P > r2_$R.out 2>&1
done
log "instant"; python -u eval/mu_sweep.py $C --instant $P > r2_instant.out 2>&1
log "요약"
python - <<'PY'
import re, os
D={}
for f,rate in [(f"r2_{r}.out", r) for r in ("0.1","0.3","0.5","1.0","3.0")]+[("r2_instant.out","inst")]:
    if not os.path.exists(f): continue
    for blk in open(f).read().split("=== ")[1:]:
        name=blk.split(" (")[0].strip()
        m=re.search(r"^\s+1\.00\s+\S+\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)%",
                    blk, re.M)
        if m:
            D.setdefault(name,{})[rate]=dict(
                bias=float(m.group(1)), rej=float(m.group(2)), cap=float(m.group(3)),
                trk=float(m.group(4)), ep=float(m.group(5)), std=float(m.group(6)),
                crash=float(m.group(7)))
order=["0.1","0.3","0.5","1.0","3.0","inst"]
print(f"\n{'='*88}\n최대 μ(‖μ‖=1.446)에서의 램프 속도 의존성\n{'='*88}")
for name,d in D.items():
    print(f"\n[{name}]")
    print(f"  {'램프[m/s]':<12}"+"".join(f"{r:>11}" for r in order))
    for lbl,k,fmt in (("거부율","rej","{:>11.3f}"),("(상한)","cap","{:>11.3f}"),
                      ("bias[m]","bias","{:>11.3f}"),("★총비용","ep","{:>11.0f}"),
                      ("총비용std","std","{:>11.0f}"),("추락%","crash","{:>11.1f}")):
        print(f"  {lbl:<12}"+"".join(
            fmt.format(d[r][k]) if r in d else f"{'—':>11}" for r in order))
PY
